/**
 * @file libresparse.h
 * @brief C99 / C++11 ABI for libresparse — portable GPU dense and sparse linear algebra.
 *
 * Supported GPU backends (selected at runtime via ::ls_backend_t):
 *   - CUDA (`LS_BACKEND_CUDA`, f32 + f64)
 *   - AMD HIP / ROCm (`LS_BACKEND_HIP`, f32 + f64)
 *   - Apple Metal (`LS_BACKEND_METAL` via wgpu-msl, `LS_BACKEND_METAL_NATIVE` via objc2-metal, f32)
 *   - Vulkan / WGPU-SPIRV (`LS_BACKEND_WGPU_SPIRV`, f32 + f64 where supported)
 *   - WebGPU / WGSL (`LS_BACKEND_WGPU`, f32)
 *
 * Conventions:
 *   - All functions returning ::ls_status_t return `LS_OK` (`0`) on success and a negative
 *     error code on failure. Call ::ls_last_error_message() on the same thread for a
 *     detailed diagnostic string.
 *   - Dense matrices (`ls_dense_t`, `ls_batched_t`) are stored in column-major order on GPU
 *     (BLAS/LAPACK convention); both column-major and row-major host upload/download helpers
 *     are provided.
 *   - Sparse matrices (`ls_csr_t`) use 0-based 32-bit CSR indices (`int32_t`). Symmetric
 *     matrices may be uploaded directly from a single stored triangle via
 *     ::ls_csr_from_symmetric_triangle_f64() / ::ls_csr_from_symmetric_triangle_f32()
 *     (e.g., Ceres Solver normal equations), and numeric values may be updated in-place
 *     without re-running symbolic analysis.
 *   - All `ls_*_destroy()` functions accept `NULL` as a safe no-op.
 *   - Panics never unwind across the C ABI boundary (`LS_ERR_PANIC` is returned instead).
 */

#ifndef LIBRESPARSE_H
#define LIBRESPARSE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(LIBRESPARSE_STATIC)
    #define LS_API
  #elif defined(LIBRESPARSE_BUILDING)
    #define LS_API __declspec(dllexport)
  #else
    #define LS_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define LS_API __attribute__((visibility("default")))
#else
  #define LS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status Codes & Thread-Local Diagnostics
 * ============================================================================ */

/**
 * Signed 32-bit return status code for libresparse C ABI functions.
 *
 * Zero (`LS_OK`) indicates success; negative values denote structured failure
 * modes. Detailed human-readable diagnostics are recorded in thread-local
 * storage and retrieved via ::ls_last_error_message().
 */
typedef int32_t ls_status_t;

/** Operation completed successfully. */
#define LS_OK                           ((ls_status_t)0)
/** A required pointer argument was `NULL`. */
#define LS_ERR_NULL_POINTER             ((ls_status_t)-1)
/** An argument value or enum constant was invalid or out of range. */
#define LS_ERR_INVALID_ARG              ((ls_status_t)-2)
/** Input or output vector/matrix dimensions are incompatible. */
#define LS_ERR_DIMENSION_MISMATCH       ((ls_status_t)-3)
/** The requested GPU backend is not compiled in or no compatible device was found. */
#define LS_ERR_BACKEND_UNAVAILABLE      ((ls_status_t)-4)
/** Handles created on different GPU backends were mixed in a single call. */
#define LS_ERR_BACKEND_MISMATCH         ((ls_status_t)-5)
/** Operands have incompatible floating-point dtypes (`f32` vs `f64`). */
#define LS_ERR_DTYPE_MISMATCH           ((ls_status_t)-6)
/** The active GPU backend does not support the requested precision (e.g., `f64` on WebGPU/WGSL). */
#define LS_ERR_UNSUPPORTED_PRECISION    ((ls_status_t)-7)
/** Solve or query was invoked on a factorization handle before numeric factorization. */
#define LS_ERR_NOT_FACTORIZED           ((ls_status_t)-8)
/** Cholesky factorization encountered a non-positive pivot (matrix is not SPD/HPD). */
#define LS_ERR_NOT_POSITIVE_DEFINITE    ((ls_status_t)-9)
/** A zero or numerically singular pivot was encountered during factorization or triangular solve. */
#define LS_ERR_SINGULAR_MATRIX          ((ls_status_t)-10)
/** An iterative solver or matrix-function iteration reached its iteration limit without converging. */
#define LS_ERR_NON_CONVERGENCE          ((ls_status_t)-11)
/** A Krylov or nonlinear solver suffered numerical breakdown (e.g., division by zero, NaN/Inf). */
#define LS_ERR_NUMERICAL_BREAKDOWN      ((ls_status_t)-12)
/** A CSR/CSC/BSR/COO sparsity structure failed validation (unsorted pointers, out-of-bounds indices, etc.). */
#define LS_ERR_INVALID_CSR              ((ls_status_t)-13)
/** A matrix violated an algorithmic precondition (e.g., non-square, non-symmetric, invalid shape). */
#define LS_ERR_INVALID_MATRIX           ((ls_status_t)-14)
/** An underlying GPU runtime, memory allocation, or kernel launch error occurred. */
#define LS_ERR_DEVICE_ERROR             ((ls_status_t)-15)
/** A user-supplied callback returned a non-zero error status. */
#define LS_ERR_CALLBACK_FAILED          ((ls_status_t)-16)
/** An internal panic was caught at the FFI boundary (panics never unwind into C/C++). */
#define LS_ERR_PANIC                    ((ls_status_t)-99)

/**
 * Return the NUL-terminated semantic version string of the linked libresparse library
 * (e.g., `"0.1.0"`).
 *
 * @return Static NUL-terminated ASCII version string; never `NULL`.
 */
LS_API const char* ls_version(void);

/**
 * Return the major component of the linked libresparse semantic version.
 *
 * @return Major version number.
 */
LS_API uint32_t    ls_version_major(void);

/**
 * Return the minor component of the linked libresparse semantic version.
 *
 * @return Minor version number.
 */
LS_API uint32_t    ls_version_minor(void);

/**
 * Return the patch component of the linked libresparse semantic version.
 *
 * @return Patch version number.
 */
LS_API uint32_t    ls_version_patch(void);

/**
 * Return a NUL-terminated UTF-8 string describing the most recent error on the
 * calling thread, or `""` if the last call succeeded. Pointer remains valid
 * until the next libresparse call on the same thread.
 *
 * @return Thread-local error message string; never `NULL`.
 */
LS_API const char* ls_last_error_message(void);

/**
 * Clear the thread-local error message buffer on the calling thread.
 */
LS_API void        ls_clear_last_error(void);

/**
 * Map a numeric ::ls_status_t code to its symbolic constant name (e.g., `"LS_OK"`).
 *
 * @param status Status code to format.
 * @return Static NUL-terminated ASCII name, or `"LS_ERR_UNKNOWN"` for unrecognized codes.
 */
LS_API const char* ls_status_name(ls_status_t status);

/* ============================================================================
 * Fixed-Width Descriptor Enums
 * ============================================================================ */

/**
 * GPU execution backend selector passed to ::ls_context_create().
 */
typedef int32_t ls_backend_t;
/** Automatically pick the best available compiled GPU backend (CUDA -> HIP -> Metal -> WGPU-SPIRV -> WGPU). */
#define LS_BACKEND_AUTO          ((ls_backend_t)0)
/** NVIDIA CUDA backend (supports both `f32` and `f64`). */
#define LS_BACKEND_CUDA          ((ls_backend_t)1)
/** Portable WebGPU / WGSL backend (supports `f32`). */
#define LS_BACKEND_WGPU          ((ls_backend_t)2)
/** Vulkan / WGPU SPIR-V backend (supports `f32` and native `f64` where hardware provides `shaderFloat64`). */
#define LS_BACKEND_WGPU_SPIRV    ((ls_backend_t)3)
/** AMD HIP / ROCm backend (supports both `f32` and `f64`). */
#define LS_BACKEND_HIP           ((ls_backend_t)4)
/** Apple Metal MSL backend via wgpu (supports `f32` and Apple Silicon simdgroup_matrix). */
#define LS_BACKEND_METAL         ((ls_backend_t)5)
/** Native Apple Metal backend via objc2-metal (macOS/iOS only; supports `f32`). */
#define LS_BACKEND_METAL_NATIVE  ((ls_backend_t)6)

/**
 * Floating-point element precision selector for vectors, matrices, tensors, and solvers.
 */
typedef int32_t ls_dtype_t;
/** IEEE 754 single-precision (`float`, 32-bit). */
#define LS_DTYPE_F32           ((ls_dtype_t)0)
/** IEEE 754 double-precision (`double`, 64-bit). */
#define LS_DTYPE_F64           ((ls_dtype_t)1)

/**
 * Real matrix transposition operation `op(A)`.
 */
typedef int32_t ls_transpose_t;
/** Non-transposed operator: `op(A) = A`. */
#define LS_NO_TRANS            ((ls_transpose_t)0)
/** Transposed operator: `op(A) = Aᵀ`. */
#define LS_TRANS               ((ls_transpose_t)1)

/**
 * Triangle selector for symmetric, Hermitian, or triangular matrices.
 */
typedef int32_t ls_uplo_t;
/** Lower triangular part (`i ≥ j`). */
#define LS_LOWER               ((ls_uplo_t)0)
/** Upper triangular part (`i ≤ j`). */
#define LS_UPPER               ((ls_uplo_t)1)

/**
 * Diagonal assumption for triangular matrix solves (`TRSV`, `TRSM`, `SpTRSV`, `SpSM`).
 */
typedef int32_t ls_diag_t;
/** Use explicit diagonal entries stored in the matrix. */
#define LS_NON_UNIT            ((ls_diag_t)0)
/** Assume unit diagonal (`1`) and ignore stored diagonal entries. */
#define LS_UNIT                ((ls_diag_t)1)

/**
 * Multiplication side selector for left vs. right triangular or orthogonal operations.
 */
typedef int32_t ls_side_t;
/** Apply operator on the left: `op(A) X` or `op(A)⁻¹ B`. */
#define LS_LEFT                ((ls_side_t)0)
/** Apply operator on the right: `X op(A)` or `B op(A)⁻¹`. */
#define LS_RIGHT               ((ls_side_t)1)

/**
 * Fill-reducing permutation ordering for sparse direct factorizations and incomplete factorizations.
 */
typedef int32_t ls_ordering_t;
/** Approximate Minimum Degree (AMD; Amestoy, Davis & Duff 1996) — default for symmetric problems. */
#define LS_ORDERING_AMD                ((ls_ordering_t)0)
/** Identity (natural) ordering; no permutation applied. */
#define LS_ORDERING_NATURAL            ((ls_ordering_t)1)
/** Multilevel Nested Dissection (ND) — preferred for large 2D/3D PDE meshes and multi-GPU solves. */
#define LS_ORDERING_NESTED_DISSECTION  ((ls_ordering_t)2)
/** Column Approximate Minimum Degree (COLAMD; Davis et al. 2004) — ideal for non-symmetric LU and QR. */
#define LS_ORDERING_COLAMD             ((ls_ordering_t)3)
/** Reverse Cuthill-McKee (RCM; George & Liu 1981) — minimizes matrix bandwidth for ILU/IC and banded solves. */
#define LS_ORDERING_RCM                ((ls_ordering_t)4)

/**
 * Computation mode for dense symmetric/Hermitian eigensolvers (`SYEVD`, `SYGVD`, `HEEVD`, `HEGVD`).
 */
typedef int32_t ls_eig_job_t;
/** Compute eigenvalues only. */
#define LS_EIG_VALUES_ONLY         ((ls_eig_job_t)0)
/** Compute both eigenvalues and orthonormal/unitary eigenvectors. */
#define LS_EIG_VALUES_AND_VECTORS  ((ls_eig_job_t)1)

/**
 * Problem formulation selector for generalized symmetric/Hermitian-definite eigensolvers (`SYGVD`, `HEGVD`).
 */
typedef int32_t ls_gen_eig_type_t;
/** Standard pencil: `A x = λ B x` (with `B` SPD/HPD). */
#define LS_GEN_EIG_AX_LAMBDA_BX    ((ls_gen_eig_type_t)1)
/** Product pencil: `A B x = λ x` (with `B` SPD/HPD). */
#define LS_GEN_EIG_ABX_LAMBDA_X    ((ls_gen_eig_type_t)2)
/** Product pencil: `B A x = λ x` (with `B` SPD/HPD). */
#define LS_GEN_EIG_BAX_LAMBDA_X    ((ls_gen_eig_type_t)3)

/**
 * Computation mode for thin Singular Value Decomposition (`GESVD`, `ZGESVD`, batched `GESVD`).
 */
typedef int32_t ls_svd_job_t;
/** Compute singular values `s` only. */
#define LS_SVD_VALUES_ONLY         ((ls_svd_job_t)0)
/** Compute singular values `s` together with thin singular vectors `U` (`m × k`) and `Vᵀ` / `Vᴴ` (`k × n`), where `k = min(m, n)`. */
#define LS_SVD_THIN_VECTORS        ((ls_svd_job_t)1)

/* ============================================================================
 * Opaque Handle Forward Declarations
 * ============================================================================ */

/**
 * Opaque GPU execution context owning the device handle, command queue/stream, and internal
 * kernel cache. Shared across all data containers and solvers created on the same backend.
 * Free with ::ls_context_destroy().
 */
typedef struct ls_context           ls_context_t;

/**
 * Opaque 1D dense real vector stored in GPU device memory (`f32` or `f64`).
 * Free with ::ls_vec_destroy().
 */
typedef struct ls_vec               ls_vec_t;

/**
 * Opaque 2D dense real matrix stored in column-major (BLAS/LAPACK) order in GPU device memory.
 * Free with ::ls_dense_destroy().
 */
typedef struct ls_dense             ls_dense_t;

/**
 * Opaque Compressed Sparse Row (CSR) real matrix in GPU memory using 0-based 32-bit `int32_t`
 * row pointers and column indices. Supports zero-allocation numeric value updates while keeping
 * its sparsity pattern ID intact. Free with ::ls_csr_destroy().
 */
typedef struct ls_csr               ls_csr_t;

/**
 * Opaque strided-batched collection of `batch_count` equal-sized dense real matrices stored
 * contiguously in column-major order per slice on GPU for high-throughput batched BLAS,
 * Cholesky, LU, QR, EVD, and SVD. Free with ::ls_batched_destroy().
 */
typedef struct ls_batched           ls_batched_t;

/**
 * Opaque pivot-index array produced by ::ls_getrf_strided_batched() and consumed by
 * ::ls_getrs_strided_batched() / ::ls_getrs_vec_strided_batched().
 * Free with ::ls_batched_lu_pivots_destroy().
 */
typedef struct ls_batched_lu_pivots ls_batched_lu_pivots_t;

/**
 * Opaque reusable dense LU factorization (`P A = L U`) with partial pivoting on GPU for
 * solving multiple right-hand sides or repeated refactorizations of general square dense systems.
 * Free with ::ls_dense_lu_destroy().
 */
typedef struct ls_dense_lu          ls_dense_lu_t;

/**
 * Opaque GPU supernodal sparse Cholesky solver (`P A Pᵀ = L Lᵀ`) for symmetric positive
 * definite (SPD) systems (e.g., FEM elliptic PDEs, normal equations, Gaussian processes).
 * Separates one-time symbolic analysis from repeated numeric factorizations and triangular solves.
 * Free with ::ls_sparse_cholesky_destroy().
 */
typedef struct ls_sparse_cholesky   ls_sparse_cholesky_t;

/**
 * Opaque GPU supernodal sparse Bunch-Kaufman `L D Lᵀ` solver (`P A Pᵀ = L D Lᵀ` with 1×1 and
 * 2×2 pivots) for symmetric indefinite systems (KKT saddle-point systems, interior-point methods,
 * acoustic Helmholtz). Reports exact matrix inertia. Free with ::ls_sparse_ldlt_destroy().
 */
typedef struct ls_sparse_ldlt       ls_sparse_ldlt_t;

/**
 * Opaque GPU supernodal sparse LU solver (`P A Q = L U`) with static/partial pivoting and
 * optional MC64 maximum-weight matching for general non-symmetric sparse systems (CFD, circuit
 * simulation, coupled multiphysics). Free with ::ls_sparse_lu_destroy().
 */
typedef struct ls_sparse_lu         ls_sparse_lu_t;

/**
 * Opaque GPU multifrontal sparse Householder QR solver (`A Q_c = Q R`) for overdetermined
 * sparse linear least-squares problems (`min_x ‖A x − b‖₂`) and rank-revealing factorizations.
 * Free with ::ls_sparse_qr_destroy().
 */
typedef struct ls_sparse_qr         ls_sparse_qr_t;

/**
 * Opaque real preconditioner handle (`z ← M⁻¹ r`) usable with all real Krylov iterative solvers
 * and eigensolvers (Identity, Jacobi, Block-Jacobi, IC(0)/ILU(0), IC(k)/ILU(k), ILUT, ParILU(0),
 * ParIC(0), AMG, SPAI, AINV, Additive Schwarz, Nyström, or custom callback).
 * Free with ::ls_precond_destroy().
 */
typedef struct ls_precond           ls_precond_t;

/**
 * Opaque pair storing a sparse CSR matrix `A` alongside its explicit CSR transpose `Aᵀ` (plus
 * scatter map for fast in-place value updates), enabling high-bandwidth `A x` and `Aᵀ y` products
 * in ::ls_cgnr_solve() for sparse least-squares and Levenberg-Marquardt solves.
 * Free with ::ls_csr_transpose_pair_destroy().
 */
typedef struct ls_csr_transpose_pair ls_csr_transpose_pair_t;

/* ============================================================================
 * POD Configuration & Report Structs
 * ============================================================================ */

/**
 * Convergence and iteration controls for standard Krylov solvers (PCG, CGNR, BiCGSTAB, MINRES).
 * Initialize with ::ls_iterative_config_default() before overriding individual fields.
 */
typedef struct ls_iterative_config {
    /** Maximum number of Krylov iterations before terminating with `LS_ERR_NON_CONVERGENCE`. */
    size_t max_iters;
    /** Relative residual stopping tolerance (`‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)`). */
    double rtol;
    /** Absolute residual stopping tolerance (`‖r‖₂ ≤ atol`). */
    double atol;
    /** Interval (in iterations) between explicit residual norm checks (`1` checks every iteration). */
    size_t check_interval;
} ls_iterative_config_t;

/**
 * Return default configuration parameters for ::ls_iterative_config_t.
 *
 * @return Default iterative solver configuration.
 */
LS_API ls_iterative_config_t ls_iterative_config_default(void);

/**
 * Configuration parameters for restarted GMRES and Flexible GMRES (FGMRES).
 * Initialize with ::ls_gmres_config_default() before overriding individual fields.
 */
typedef struct ls_gmres_config {
    /** Maximum total Arnoldi iterations across all restart cycles. */
    size_t max_iters;
    /** Restart subspace dimension `m` (Krylov basis vectors retained per cycle). */
    size_t restart;
    /** Relative residual stopping tolerance (`‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)`). */
    double rtol;
    /** Absolute residual stopping tolerance. */
    double atol;
    /** Non-zero to perform classical/modified Gram-Schmidt reorthogonalization (DGKS) for numerical stability. */
    int    reorthogonalize;
} ls_gmres_config_t;

/**
 * Return default configuration parameters for ::ls_gmres_config_t.
 *
 * @return Default GMRES / FGMRES configuration.
 */
LS_API ls_gmres_config_t ls_gmres_config_default(void);

/**
 * Convergence diagnostics returned by Krylov iterative solvers.
 */
typedef struct ls_solve_report {
    /** Number of Krylov iterations performed. */
    size_t iterations;
    /** Final Euclidean residual norm `‖b − A x‖₂`. */
    double residual_norm;
    /** Final relative residual norm `‖b − A x‖₂ / ‖b‖₂`. */
    double relative_residual;
    /** Non-zero (`1`) if stopping tolerances were satisfied; `0` otherwise. */
    int    converged;
} ls_solve_report_t;

/**
 * Configuration parameters for mixed-precision iterative refinement (`f32` factorization
 * refined to `f64` accuracy). Initialize with ::ls_refinement_config_default().
 */
typedef struct ls_refinement_config {
    /** Maximum number of iterative refinement steps. */
    size_t max_iters;
    /** Relative residual convergence tolerance in working (`f64`) precision. */
    double rtol;
    /** Absolute residual convergence tolerance in working (`f64`) precision. */
    double atol;
} ls_refinement_config_t;

/**
 * Return default configuration parameters for ::ls_refinement_config_t.
 *
 * @return Default mixed-precision iterative refinement configuration.
 */
LS_API ls_refinement_config_t ls_refinement_config_default(void);

/**
 * Convergence diagnostics returned by mixed-precision iterative refinement routines.
 */
typedef struct ls_refinement_report {
    /** Number of refinement iterations executed. */
    size_t iterations;
    /** Final residual norm `‖b − A x‖₂` in working precision. */
    double residual_norm;
    /** Final relative residual norm `‖b − A x‖₂ / ‖b‖₂`. */
    double relative_residual;
    /** Non-zero (`1`) if convergence criteria were met; `0` otherwise. */
    int    converged;
} ls_refinement_report_t;

/**
 * Pivoting and regularization controls for sparse symmetric indefinite `L D Lᵀ` factorization.
 * Initialize with ::ls_ldlt_config_default().
 */
typedef struct ls_ldlt_config {
    /** Bunch-Kaufman threshold pivoting parameter `u ∈ (0, 1]` controlling stability vs. fill-in (default `0.01`). */
    double pivot_threshold;
    /** Static diagonal regularization `ε ≥ 0` added to near-zero pivots to prevent breakdown (`0.0` disables). */
    double static_reg;
} ls_ldlt_config_t;

/**
 * Return default configuration parameters for ::ls_ldlt_config_t.
 *
 * @return Default sparse `L D Lᵀ` configuration.
 */
LS_API ls_ldlt_config_t ls_ldlt_config_default(void);

/**
 * Exact Sylvester inertia `(n₊, n₋, n₀)` of a symmetric matrix `A = L D Lᵀ`, giving the
 * counts of positive, negative, and zero eigenvalues (computed directly from the 1×1 and 2×2
 * diagonal blocks of `D`).
 */
typedef struct ls_inertia {
    /** Number of strictly positive eigenvalues. */
    size_t positive;
    /** Number of strictly negative eigenvalues. */
    size_t negative;
    /** Number of zero (singular) eigenvalues. */
    size_t zero;
} ls_inertia_t;

/**
 * Configuration parameters for sparse non-symmetric LU factorization (`P A Q = L U`).
 * Initialize with ::ls_sparse_lu_config_default().
 */
typedef struct ls_sparse_lu_config {
    /** Fill-reducing column permutation strategy (e.g., `LS_ORDERING_COLAMD` or `LS_ORDERING_AMD`). */
    ls_ordering_t ordering;
    /** Non-zero to enable MC64 maximum-weight bipartite matching (Duff & Koster 2001) to place large entries on the diagonal before pivoting. */
    int           use_matching;
    /** Static pivot perturbation threshold `ε ≥ 0` for replacing tiny pivots (`0.0` uses default/no perturbation). */
    double        pivot_perturbation;
} ls_sparse_lu_config_t;

/**
 * Return default configuration parameters for ::ls_sparse_lu_config_t.
 *
 * @return Default sparse LU configuration.
 */
LS_API ls_sparse_lu_config_t ls_sparse_lu_config_default(void);

/**
 * Callback signature for custom matrix-free linear operators (`y ← A x`), preconditioners
 * (`z ← M⁻¹ r`), nonlinear residuals (`r ← F(x)`), and fixed-point maps (`g ← G(x)`).
 *
 * The `ctx`, `x`, and `y` handles are borrowed for the duration of the callback;
 * do NOT call ::ls_context_destroy() or ::ls_vec_destroy() on them, and do NOT retain
 * pointers to them after returning.
 *
 * @param ctx       Borrowed GPU execution context.
 * @param x         Borrowed input GPU vector.
 * @param y         Borrowed output GPU vector to overwrite with the operator result.
 * @param user_data Opaque caller-supplied context pointer passed through unchanged.
 * @return `LS_OK` (`0`) on success, or any negative ::ls_status_t to abort the enclosing solver with `LS_ERR_CALLBACK_FAILED`.
 */
typedef ls_status_t (*ls_apply_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
);

/* ============================================================================
 * GPU Execution Context (`ls_context_*`)
 * ============================================================================ */

/**
 * Query whether a given GPU backend was compiled into this binary.
 *
 * @param backend Backend identifier (`LS_BACKEND_AUTO`, `LS_BACKEND_CUDA`, `LS_BACKEND_WGPU`, `LS_BACKEND_WGPU_SPIRV`).
 * @return `1` if the backend is compiled in and selectable, `0` otherwise.
 */
LS_API int          ls_backend_is_available(ls_backend_t backend);

/**
 * Create a new GPU execution context on the specified backend and device index.
 *
 * @param backend      GPU backend selector (use `LS_BACKEND_AUTO` to auto-select).
 * @param device_index Zero-based GPU adapter/device ordinal.
 * @param out_ctx      Receives the newly created ::ls_context_t handle; free with ::ls_context_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_BACKEND_UNAVAILABLE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t  ls_context_create(ls_backend_t backend, size_t device_index, ls_context_t** out_ctx);

/**
 * Destroy a GPU execution context and release its device resources.
 * Passing `NULL` is a safe no-op. All GPU objects created from `ctx` should be destroyed first.
 *
 * @param ctx Context handle to destroy (may be `NULL`).
 */
LS_API void         ls_context_destroy(ls_context_t* ctx);

/**
 * Query the concrete GPU backend associated with a live context.
 *
 * @param ctx Context handle.
 * @return Active ::ls_backend_t value (`LS_BACKEND_CUDA`, `LS_BACKEND_WGPU`, or `LS_BACKEND_WGPU_SPIRV`).
 */
LS_API ls_backend_t ls_context_backend(const ls_context_t* ctx);

/**
 * Query whether the context's GPU backend and device support native IEEE 754 `f64` compute.
 *
 * @param ctx Context handle.
 * @return `1` if `LS_DTYPE_F64` operations are supported, `0` if only `LS_DTYPE_F32` is available.
 */
LS_API int          ls_context_supports_f64(const ls_context_t* ctx);

/**
 * Block the calling host thread until all previously submitted GPU kernels on `ctx` complete.
 *
 * @param ctx GPU execution context.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t  ls_context_sync(const ls_context_t* ctx);

/**
 * Flush queued GPU command buffers to the driver without blocking for completion.
 *
 * @param ctx GPU execution context.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t  ls_context_flush(const ls_context_t* ctx);

/**
 * Trigger reclamation of cached/pooled GPU staging and scratch buffers on `ctx`.
 *
 * @param ctx GPU execution context.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t  ls_context_memory_cleanup(const ls_context_t* ctx);

/* ============================================================================
 * GPU Vector (`ls_vec_*`)
 * ============================================================================ */

/**
 * Allocate a zero-initialized GPU vector of length `len` with element type `dtype`.
 *
 * @param ctx     GPU execution context.
 * @param dtype   Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param len     Number of elements.
 * @param out_vec Receives the newly allocated ::ls_vec_t handle; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_vec_t** out_vec);

/**
 * Create a double-precision (`LS_DTYPE_F64`) GPU vector initialized from host memory.
 *
 * @param ctx     GPU execution context (must support `f64`).
 * @param data    Host buffer of `len` `double` values (may be `NULL` only when `len == 0`).
 * @param len     Number of elements.
 * @param out_vec Receives the newly allocated ::ls_vec_t handle; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_from_f64(const ls_context_t* ctx, const double* data, size_t len, ls_vec_t** out_vec);

/**
 * Create a single-precision (`LS_DTYPE_F32`) GPU vector initialized from host memory.
 *
 * @param ctx     GPU execution context.
 * @param data    Host buffer of `len` `float` values (may be `NULL` only when `len == 0`).
 * @param len     Number of elements.
 * @param out_vec Receives the newly allocated ::ls_vec_t handle; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_from_f32(const ls_context_t* ctx, const float* data, size_t len, ls_vec_t** out_vec);

/**
 * Overwrite an existing `f64` GPU vector in-place from a host `double` buffer.
 *
 * @param ctx  GPU execution context.
 * @param vec  Destination `LS_DTYPE_F64` GPU vector (mutated in-place).
 * @param data Host buffer of `len` `double` values.
 * @param len  Number of elements (must match ::ls_vec_len(vec)).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_write_f64(const ls_context_t* ctx, ls_vec_t* vec, const double* data, size_t len);

/**
 * Overwrite an existing `f32` GPU vector in-place from a host `float` buffer.
 *
 * @param ctx  GPU execution context.
 * @param vec  Destination `LS_DTYPE_F32` GPU vector (mutated in-place).
 * @param data Host buffer of `len` `float` values.
 * @param len  Number of elements (must match ::ls_vec_len(vec)).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_write_f32(const ls_context_t* ctx, ls_vec_t* vec, const float* data, size_t len);

/**
 * Download an `f64` GPU vector into caller-allocated host memory.
 *
 * @param ctx      GPU execution context.
 * @param vec      Source `LS_DTYPE_F64` GPU vector.
 * @param out_data Destination host buffer of length `len`.
 * @param len      Number of elements (must match ::ls_vec_len(vec)).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_to_f64(const ls_context_t* ctx, const ls_vec_t* vec, double* out_data, size_t len);

/**
 * Download an `f32` GPU vector into caller-allocated host memory.
 *
 * @param ctx      GPU execution context.
 * @param vec      Source `LS_DTYPE_F32` GPU vector.
 * @param out_data Destination host buffer of length `len`.
 * @param len      Number of elements (must match ::ls_vec_len(vec)).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_to_f32(const ls_context_t* ctx, const ls_vec_t* vec, float* out_data, size_t len);

/**
 * Perform a device-to-device copy `dst ← src` between two GPU vectors of identical length and dtype.
 *
 * @param ctx GPU execution context.
 * @param src Source GPU vector.
 * @param dst Destination GPU vector (mutated in-place).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_copy(const ls_context_t* ctx, const ls_vec_t* src, ls_vec_t* dst);

/**
 * Allocate a new GPU vector containing element-wise precision cast of `src` to `dst_dtype` (`f32 ↔ f64`).
 *
 * @param ctx       GPU execution context.
 * @param src       Source GPU vector.
 * @param dst_dtype Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_vec   Receives the newly allocated ::ls_vec_t handle; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_cast(const ls_context_t* ctx, const ls_vec_t* src, ls_dtype_t dst_dtype, ls_vec_t** out_vec);

/**
 * Return the number of elements in a GPU vector (`0` if `vec == NULL`).
 *
 * @param vec GPU vector handle.
 * @return Vector length.
 */
LS_API size_t      ls_vec_len(const ls_vec_t* vec);

/**
 * Return the floating-point element precision of a GPU vector.
 *
 * @param vec GPU vector handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_vec_dtype(const ls_vec_t* vec);

/**
 * Destroy a GPU vector and free its device memory. Passing `NULL` is a safe no-op.
 *
 * @param vec GPU vector handle (may be `NULL`).
 */
LS_API void        ls_vec_destroy(ls_vec_t* vec);

/* ============================================================================
 * Dense Matrix (`ls_dense_*`, column-major on GPU)
 * ============================================================================ */

/**
 * Allocate a zero-initialized `nrows × ncols` column-major dense matrix on GPU.
 *
 * @param ctx     GPU execution context.
 * @param dtype   Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param nrows   Number of rows `m`.
 * @param ncols   Number of columns `n`.
 * @param out_mat Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` double-precision dense matrix from column-major host memory (`A(i, j) = data[i + j * nrows]`).
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param data    Column-major host array of length `nrows * ncols`.
 * @param out_mat Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_from_col_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` single-precision dense matrix from column-major host memory (`A(i, j) = data[i + j * nrows]`).
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param data    Column-major host array of length `nrows * ncols`.
 * @param out_mat Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_from_col_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` double-precision dense matrix from row-major (C-order) host memory (`A(i, j) = data[i * ncols + j]`),
 * transposing to column-major layout on upload.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param data    Row-major host array of length `nrows * ncols`.
 * @param out_mat Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_from_row_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` single-precision dense matrix from row-major (C-order) host memory (`A(i, j) = data[i * ncols + j]`),
 * transposing to column-major layout on upload.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param data    Row-major host array of length `nrows * ncols`.
 * @param out_mat Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_from_row_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);

/**
 * Overwrite an existing `f64` GPU dense matrix from column-major host data without reallocation.
 *
 * @param ctx  GPU execution context.
 * @param mat  Destination `LS_DTYPE_F64` dense matrix (mutated in-place).
 * @param data Column-major host array of `len` elements.
 * @param len  Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_write_col_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);

/**
 * Overwrite an existing `f32` GPU dense matrix from column-major host data without reallocation.
 *
 * @param ctx  GPU execution context.
 * @param mat  Destination `LS_DTYPE_F32` dense matrix (mutated in-place).
 * @param data Column-major host array of `len` elements.
 * @param len  Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_write_col_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);

/**
 * Overwrite an existing `f64` GPU dense matrix from row-major host data without reallocation.
 *
 * @param ctx  GPU execution context.
 * @param mat  Destination `LS_DTYPE_F64` dense matrix (mutated in-place).
 * @param data Row-major host array of `len` elements.
 * @param len  Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_write_row_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);

/**
 * Overwrite an existing `f32` GPU dense matrix from row-major host data without reallocation.
 *
 * @param ctx  GPU execution context.
 * @param mat  Destination `LS_DTYPE_F32` dense matrix (mutated in-place).
 * @param data Row-major host array of `len` elements.
 * @param len  Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_write_row_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);

/**
 * Download an `f64` GPU dense matrix into caller-allocated column-major host memory.
 *
 * @param ctx      GPU execution context.
 * @param mat      Source `LS_DTYPE_F64` dense matrix.
 * @param out_data Destination column-major host buffer of length `len`.
 * @param len      Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_to_col_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);

/**
 * Download an `f32` GPU dense matrix into caller-allocated column-major host memory.
 *
 * @param ctx      GPU execution context.
 * @param mat      Source `LS_DTYPE_F32` dense matrix.
 * @param out_data Destination column-major host buffer of length `len`.
 * @param len      Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_to_col_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);

/**
 * Download an `f64` GPU dense matrix into caller-allocated row-major (C-order) host memory.
 *
 * @param ctx      GPU execution context.
 * @param mat      Source `LS_DTYPE_F64` dense matrix.
 * @param out_data Destination row-major host buffer of length `len`.
 * @param len      Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_to_row_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);

/**
 * Download an `f32` GPU dense matrix into caller-allocated row-major (C-order) host memory.
 *
 * @param ctx      GPU execution context.
 * @param mat      Source `LS_DTYPE_F32` dense matrix.
 * @param out_data Destination row-major host buffer of length `len`.
 * @param len      Number of elements (must equal `nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_to_row_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);

/**
 * Perform a device-to-device copy `dst ← src` between two dense matrices of identical shape and dtype.
 *
 * @param ctx GPU execution context.
 * @param src Source dense matrix.
 * @param dst Destination dense matrix (mutated in-place).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_copy(const ls_context_t* ctx, const ls_dense_t* src, ls_dense_t* dst);

/**
 * Allocate a new GPU dense matrix containing the element-wise precision cast of `src` to `dst_dtype`.
 *
 * @param ctx       GPU execution context.
 * @param src       Source dense matrix.
 * @param dst_dtype Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_mat   Receives the newly allocated ::ls_dense_t handle; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_cast(const ls_context_t* ctx, const ls_dense_t* src, ls_dtype_t dst_dtype, ls_dense_t** out_mat);

/**
 * Shift the main diagonal of a dense matrix in-place: `A(i, i) ← A(i, i) + λ · diag_vec[i]`
 * (or `A(i, i) ← A(i, i) + λ` when `diag_vec == NULL`). Useful for Levenberg-Marquardt
 * damping (`Jᵀ J + λ D`) and Tikhonov regularization.
 *
 * @param ctx      GPU execution context.
 * @param mat      Dense matrix updated in-place.
 * @param lambda   Scalar multiplier `λ`.
 * @param diag_vec Optional per-diagonal-entry scaling vector of length `min(nrows, ncols)` (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_add_diagonal(const ls_context_t* ctx, ls_dense_t* mat, double lambda, const ls_vec_t* diag_vec);

/**
 * Return the number of rows of a dense GPU matrix (`0` if `mat == NULL`).
 *
 * @param mat Dense matrix handle.
 * @return Row count.
 */
LS_API size_t      ls_dense_nrows(const ls_dense_t* mat);

/**
 * Return the number of columns of a dense GPU matrix (`0` if `mat == NULL`).
 *
 * @param mat Dense matrix handle.
 * @return Column count.
 */
LS_API size_t      ls_dense_ncols(const ls_dense_t* mat);

/**
 * Return the floating-point element precision of a dense GPU matrix.
 *
 * @param mat Dense matrix handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_dense_dtype(const ls_dense_t* mat);

/**
 * Destroy a dense GPU matrix and free its device memory. Passing `NULL` is a safe no-op.
 *
 * @param mat Dense matrix handle (may be `NULL`).
 */
LS_API void        ls_dense_destroy(ls_dense_t* mat);

/* ============================================================================
 * Sparse CSR Matrix (`ls_csr_*`, 0-based `int32_t` indices)
 * ============================================================================ */

/**
 * Upload a double-precision (`f64`) 0-based Compressed Sparse Row (CSR) matrix from host arrays.
 * Validates row pointer monotonicity and column index bounds.
 *
 * @param ctx     GPU execution context (must support `f64`).
 * @param nrows   Number of rows `m`.
 * @param ncols   Number of columns `n`.
 * @param row_ptr Host array of `nrows + 1` row offsets (`row_ptr[0] == 0`, `row_ptr[nrows] == nnz`).
 * @param col_ind Host array of `nnz` 0-based column indices in `[0, ncols)`.
 * @param values  Host array of `nnz` `double` non-zero values.
 * @param nnz     Number of stored non-zeros.
 * @param out_csr Receives the newly allocated ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_host_f64(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const double*       values,
    size_t              nnz,
    ls_csr_t**          out_csr
);

/**
 * Upload a single-precision (`f32`) 0-based Compressed Sparse Row (CSR) matrix from host arrays.
 * Validates row pointer monotonicity and column index bounds.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows `m`.
 * @param ncols   Number of columns `n`.
 * @param row_ptr Host array of `nrows + 1` row offsets (`row_ptr[0] == 0`, `row_ptr[nrows] == nnz`).
 * @param col_ind Host array of `nnz` 0-based column indices in `[0, ncols)`.
 * @param values  Host array of `nnz` `float` non-zero values.
 * @param nnz     Number of stored non-zeros.
 * @param out_csr Receives the newly allocated ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_host_f32(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const float*        values,
    size_t              nnz,
    ls_csr_t**          out_csr
);

/**
 * Construct a full symmetric `n × n` `f64` CSR matrix on GPU from a single stored triangle
 * (`LS_LOWER` or `LS_UPPER`), mirroring off-diagonal entries on the host before uploading.
 * Ideal for normal-equation / Hessian inputs stored in half-triangle format (e.g., Ceres Solver, FEM).
 *
 * @param ctx     GPU execution context (must support `f64`).
 * @param n       Matrix dimension (`nrows == ncols == n`).
 * @param uplo    Which triangle is provided (`LS_LOWER` or `LS_UPPER`).
 * @param row_ptr Host CSR row offsets of length `n + 1` for the stored triangle.
 * @param col_ind Host column indices of length `nnz` for the stored triangle.
 * @param values  Host `double` values of length `nnz`.
 * @param nnz     Number of stored entries in the triangle.
 * @param out_csr Receives the newly allocated full symmetric ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_symmetric_triangle_f64(
    const ls_context_t* ctx,
    size_t              n,
    ls_uplo_t           uplo,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const double*       values,
    size_t              nnz,
    ls_csr_t**          out_csr
);

/**
 * Construct a full symmetric `n × n` `f32` CSR matrix on GPU from a single stored triangle
 * (`LS_LOWER` or `LS_UPPER`), mirroring off-diagonal entries on the host before uploading.
 *
 * @param ctx     GPU execution context.
 * @param n       Matrix dimension (`nrows == ncols == n`).
 * @param uplo    Which triangle is provided (`LS_LOWER` or `LS_UPPER`).
 * @param row_ptr Host CSR row offsets of length `n + 1` for the stored triangle.
 * @param col_ind Host column indices of length `nnz` for the stored triangle.
 * @param values  Host `float` values of length `nnz`.
 * @param nnz     Number of stored entries in the triangle.
 * @param out_csr Receives the newly allocated full symmetric ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_symmetric_triangle_f32(
    const ls_context_t* ctx,
    size_t              n,
    ls_uplo_t           uplo,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const float*        values,
    size_t              nnz,
    ls_csr_t**          out_csr
);

/**
 * Assemble a sorted `f64` CSR matrix on GPU from host COO triplets `(rows[k], cols[k], values[k])`.
 * Duplicate `(row, col)` entries are summed automatically (standard FEM assembly semantics).
 *
 * @param ctx          GPU execution context (must support `f64`).
 * @param nrows        Number of rows.
 * @param ncols        Number of columns.
 * @param rows         Host array of `num_triplets` 0-based row indices.
 * @param cols         Host array of `num_triplets` 0-based column indices.
 * @param values       Host array of `num_triplets` `double` values.
 * @param num_triplets Number of input COO triplets.
 * @param out_csr      Receives the newly allocated ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_coo_f64(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      rows,
    const int32_t*      cols,
    const double*       values,
    size_t              num_triplets,
    ls_csr_t**          out_csr
);

/**
 * Assemble a sorted `f32` CSR matrix on GPU from host COO triplets `(rows[k], cols[k], values[k])`.
 * Duplicate `(row, col)` entries are summed automatically.
 *
 * @param ctx          GPU execution context.
 * @param nrows        Number of rows.
 * @param ncols        Number of columns.
 * @param rows         Host array of `num_triplets` 0-based row indices.
 * @param cols         Host array of `num_triplets` 0-based column indices.
 * @param values       Host array of `num_triplets` `float` values.
 * @param num_triplets Number of input COO triplets.
 * @param out_csr      Receives the newly allocated ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_from_coo_f32(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      rows,
    const int32_t*      cols,
    const float*        values,
    size_t              num_triplets,
    ls_csr_t**          out_csr
);

/**
 * Update numeric `f64` values of a GPU CSR matrix in-place from host memory without
 * reallocating buffers or invalidating its sparsity pattern ID (enables zero-reanalysis
 * numeric refactorization in sparse direct solvers).
 *
 * @param ctx    GPU execution context.
 * @param csr    Target `LS_DTYPE_F64` CSR matrix (mutated in-place).
 * @param values Host array of `nnz` new `double` values matching the existing CSR index order.
 * @param nnz    Must match ::ls_csr_nnz(csr).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_update_values_f64(const ls_context_t* ctx, ls_csr_t* csr, const double* values, size_t nnz);

/**
 * Update numeric `f32` values of a GPU CSR matrix in-place from host memory while preserving
 * its sparsity pattern ID (zero-allocation).
 *
 * @param ctx    GPU execution context.
 * @param csr    Target `LS_DTYPE_F32` CSR matrix (mutated in-place).
 * @param values Host array of `nnz` new `float` values matching the existing CSR index order.
 * @param nnz    Must match ::ls_csr_nnz(csr).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_update_values_f32(const ls_context_t* ctx, ls_csr_t* csr, const float* values, size_t nnz);

/**
 * Update numeric values of a GPU CSR matrix in-place from a device-resident ::ls_vec_t
 * (zero host round-trip, preserves sparsity pattern ID).
 *
 * @param ctx    GPU execution context.
 * @param csr    Target CSR matrix (mutated in-place).
 * @param values Device vector of length `nnz` with matching dtype.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_update_values_device(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* values);

/**
 * Download an `f64` GPU CSR matrix into caller-allocated host buffers.
 *
 * @param ctx         GPU execution context.
 * @param csr         Source `LS_DTYPE_F64` CSR matrix.
 * @param out_row_ptr Host buffer of length `nrows + 1` (receives 0-based row offsets).
 * @param out_col_ind Host buffer of length `nnz` (receives 0-based column indices).
 * @param out_values  Host buffer of length `nnz` (receives `double` non-zero values).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_host_f64(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, double* out_values);

/**
 * Download an `f32` GPU CSR matrix into caller-allocated host buffers.
 *
 * @param ctx         GPU execution context.
 * @param csr         Source `LS_DTYPE_F32` CSR matrix.
 * @param out_row_ptr Host buffer of length `nrows + 1` (receives 0-based row offsets).
 * @param out_col_ind Host buffer of length `nnz` (receives 0-based column indices).
 * @param out_values  Host buffer of length `nnz` (receives `float` non-zero values).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_host_f32(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, float* out_values);

/**
 * Sort column indices (and co-permute values) into ascending order within every row of `csr` in-place.
 *
 * @param ctx GPU execution context.
 * @param csr CSR matrix sorted in-place.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_sort_indices(const ls_context_t* ctx, ls_csr_t* csr);

/**
 * Allocate a new GPU CSR matrix with the same sparsity structure as `src` and values cast to `dst_dtype`.
 *
 * @param ctx       GPU execution context.
 * @param src       Source CSR matrix.
 * @param dst_dtype Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_csr   Receives the newly allocated ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_cast(const ls_context_t* ctx, const ls_csr_t* src, ls_dtype_t dst_dtype, ls_csr_t** out_csr);

/**
 * Extract the main diagonal `d[i] = A(i, i)` (`0` for structurally absent diagonal entries)
 * of a CSR matrix into a new GPU vector of length `min(nrows, ncols)`.
 *
 * @param ctx      GPU execution context.
 * @param csr      Source CSR matrix.
 * @param out_diag Receives the newly allocated diagonal ::ls_vec_t handle; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_extract_diagonal(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t** out_diag);

/**
 * Shift existing diagonal entries of a CSR matrix in-place: `A(i, i) ← A(i, i) + λ · diag_vec[i]`
 * (or `A(i, i) ← A(i, i) + λ` when `diag_vec == NULL`). Preserves the CSR sparsity pattern.
 *
 * @param ctx      GPU execution context.
 * @param csr      CSR matrix mutated in-place (must already contain structural diagonal entries).
 * @param lambda   Scalar shift multiplier `λ`.
 * @param diag_vec Optional per-row scaling vector of length `min(nrows, ncols)` (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_add_diagonal(const ls_context_t* ctx, ls_csr_t* csr, double lambda, const ls_vec_t* diag_vec);

/**
 * Right-scale columns of a CSR matrix in-place: `A(:, j) ← A(:, j) · scales[j]`.
 *
 * @param ctx    GPU execution context.
 * @param csr    CSR matrix mutated in-place.
 * @param scales GPU vector of length `ncols` containing column scale factors.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_scale_cols(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* scales);

/**
 * Compute the squared Euclidean norm `out_norms_sq[i] = Σ_j A(i, j)²` of each row of `csr`.
 *
 * @param ctx          GPU execution context.
 * @param csr          Source CSR matrix.
 * @param out_norms_sq Pre-allocated GPU vector of length `nrows` overwritten with row squared norms.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_row_norms_sq(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t* out_norms_sq);

/**
 * Return the number of rows of a CSR matrix (`0` if `csr == NULL`).
 *
 * @param csr CSR matrix handle.
 * @return Row count.
 */
LS_API size_t      ls_csr_nrows(const ls_csr_t* csr);

/**
 * Return the number of columns of a CSR matrix (`0` if `csr == NULL`).
 *
 * @param csr CSR matrix handle.
 * @return Column count.
 */
LS_API size_t      ls_csr_ncols(const ls_csr_t* csr);

/**
 * Return the number of stored non-zero entries in a CSR matrix (`0` if `csr == NULL`).
 *
 * @param csr CSR matrix handle.
 * @return Stored non-zero count (`nnz`).
 */
LS_API size_t      ls_csr_nnz(const ls_csr_t* csr);

/**
 * Return the floating-point element precision of a CSR matrix.
 *
 * @param csr CSR matrix handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_csr_dtype(const ls_csr_t* csr);

/**
 * Destroy a GPU CSR matrix and free its device buffers. Passing `NULL` is a safe no-op.
 *
 * @param csr CSR matrix handle (may be `NULL`).
 */
LS_API void        ls_csr_destroy(ls_csr_t* csr);

/* ============================================================================
 * Strided-Batched Dense Matrix (`ls_batched_*`, column-major per slice)
 * ============================================================================ */

/**
 * Allocate a zero-initialized strided batch of `batch_count` dense `nrows × ncols` matrices
 * stored contiguously on GPU (column-major within each slice, stride `nrows * ncols`).
 *
 * @param ctx         GPU execution context.
 * @param dtype       Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param batch_count Number of matrices in the batch.
 * @param nrows       Rows per matrix slice.
 * @param ncols       Columns per matrix slice.
 * @param out_batched Receives the newly allocated ::ls_batched_t handle; free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t batch_count, size_t nrows, size_t ncols, ls_batched_t** out_batched);

/**
 * Upload a strided batch of `batch_count` double-precision `nrows × ncols` matrices from host memory,
 * laid out slice-by-slice in column-major order (`batch_count * nrows * ncols` total `double`s).
 *
 * @param ctx         GPU execution context (must support `f64`).
 * @param batch_count Number of matrices in the batch.
 * @param nrows       Rows per matrix slice.
 * @param ncols       Columns per matrix slice.
 * @param data        Host array of length `batch_count * nrows * ncols`.
 * @param out_batched Receives the newly allocated ::ls_batched_t handle; free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_from_col_major_f64(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const double* data, ls_batched_t** out_batched);

/**
 * Upload a strided batch of `batch_count` single-precision `nrows × ncols` matrices from host memory,
 * laid out slice-by-slice in column-major order (`batch_count * nrows * ncols` total `float`s).
 *
 * @param ctx         GPU execution context.
 * @param batch_count Number of matrices in the batch.
 * @param nrows       Rows per matrix slice.
 * @param ncols       Columns per matrix slice.
 * @param data        Host array of length `batch_count * nrows * ncols`.
 * @param out_batched Receives the newly allocated ::ls_batched_t handle; free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_from_col_major_f32(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const float* data, ls_batched_t** out_batched);

/**
 * Download an `f64` strided-batched GPU matrix into caller-allocated column-major-per-slice host memory.
 *
 * @param ctx      GPU execution context.
 * @param batched  Source `LS_DTYPE_F64` strided-batched matrix.
 * @param out_data Destination host array of length `len`.
 * @param len      Total element count (must equal `batch_count * nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_to_col_major_f64(const ls_context_t* ctx, const ls_batched_t* batched, double* out_data, size_t len);

/**
 * Download an `f32` strided-batched GPU matrix into caller-allocated column-major-per-slice host memory.
 *
 * @param ctx      GPU execution context.
 * @param batched  Source `LS_DTYPE_F32` strided-batched matrix.
 * @param out_data Destination host array of length `len`.
 * @param len      Total element count (must equal `batch_count * nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_to_col_major_f32(const ls_context_t* ctx, const ls_batched_t* batched, float* out_data, size_t len);

/**
 * Return the number of matrix slices in a strided-batched matrix (`0` if `batched == NULL`).
 *
 * @param batched Strided-batched matrix handle.
 * @return Batch count.
 */
LS_API size_t      ls_batched_batch_count(const ls_batched_t* batched);

/**
 * Return the number of rows per slice in a strided-batched matrix (`0` if `batched == NULL`).
 *
 * @param batched Strided-batched matrix handle.
 * @return Rows per slice.
 */
LS_API size_t      ls_batched_nrows(const ls_batched_t* batched);

/**
 * Return the number of columns per slice in a strided-batched matrix (`0` if `batched == NULL`).
 *
 * @param batched Strided-batched matrix handle.
 * @return Columns per slice.
 */
LS_API size_t      ls_batched_ncols(const ls_batched_t* batched);

/**
 * Return the floating-point element precision of a strided-batched matrix.
 *
 * @param batched Strided-batched matrix handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_batched_dtype(const ls_batched_t* batched);

/**
 * Destroy a strided-batched GPU matrix and free its device memory. Passing `NULL` is a safe no-op.
 *
 * @param batched Strided-batched matrix handle (may be `NULL`).
 */
LS_API void        ls_batched_destroy(ls_batched_t* batched);

/* ============================================================================
 * BLAS Level 1 / 2 / 3 & Sparse Algebra
 * ============================================================================ */

/**
 * Scale a GPU vector in-place: `x ← α x` (BLAS Level 1 `SCAL`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α` (cast to `x`'s dtype).
 * @param x     GPU vector scaled in-place.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_scal(const ls_context_t* ctx, double alpha, ls_vec_t* x);

/**
 * Compute fused scaled vector addition in-place: `y ← α x + y` (BLAS Level 1 `AXPY`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param x     Source GPU vector.
 * @param y     Destination GPU vector updated in-place (same length and dtype as `x`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_axpy(const ls_context_t* ctx, double alpha, const ls_vec_t* x, ls_vec_t* y);

/**
 * Compute generalized linear combination in-place: `y ← α x + β y` (`AXPBY`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α` for `x`.
 * @param x     Source GPU vector.
 * @param beta  Scalar multiplier `β` for `y`.
 * @param y     Destination GPU vector updated in-place (same length and dtype as `x`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_axpby(const ls_context_t* ctx, double alpha, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Compute the real inner product `xᵀ y = Σ_i x_i y_i` on GPU (BLAS Level 1 `DOT`).
 *
 * @param ctx     GPU execution context.
 * @param x       First GPU vector.
 * @param y       Second GPU vector (same length and dtype as `x`).
 * @param out_val Receives the scalar inner product promoted to `double`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dot(const ls_context_t* ctx, const ls_vec_t* x, const ls_vec_t* y, double* out_val);

/**
 * Compute the Euclidean 2-norm `‖x‖₂ = √(Σ_i x_i²)` on GPU (BLAS Level 1 `NRM2`).
 *
 * @param ctx     GPU execution context.
 * @param x       Input GPU vector.
 * @param out_val Receives `‖x‖₂` promoted to `double`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nrm2(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);

/**
 * Compute the infinity (max-absolute) norm `‖x‖_∞ = max_i |x_i|` on GPU.
 *
 * @param ctx     GPU execution context.
 * @param x       Input GPU vector.
 * @param out_val Receives `‖x‖_∞` promoted to `double` (`0.0` for empty vectors).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_inf_norm(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);

/**
 * Find the 0-based index and magnitude of the element with maximum absolute value in `x`:
 * `k = argmax_i |x_i|` (BLAS Level 1 `IAMAX`, 0-based).
 *
 * @param ctx         GPU execution context.
 * @param x           Input GPU vector (must be non-empty).
 * @param out_index   Receives the 0-based index `k` of the maximum-magnitude element.
 * @param out_abs_val Receives `|x_k|` promoted to `double` (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_iamax(const ls_context_t* ctx, const ls_vec_t* x, size_t* out_index, double* out_abs_val);

/**
 * Dense general matrix-vector multiplication: `y ← α op(A) x + β y` (BLAS Level 2 `GEMV`),
 * where `op(A) = A` (`LS_NO_TRANS`) or `Aᵀ` (`LS_TRANS`).
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation applied to `a`.
 * @param alpha Scalar multiplier `α`.
 * @param a     Dense `m × n` GPU matrix.
 * @param x     Input vector (length `n` if `LS_NO_TRANS`, `m` if `LS_TRANS`).
 * @param beta  Scalar multiplier `β` applied to `y`.
 * @param y     Output vector updated in-place (length `m` if `LS_NO_TRANS`, `n` if `LS_TRANS`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gemv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_dense_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Dense triangular vector solve in-place: `x ← op(A)⁻¹ x` (BLAS Level 2 `TRSV`).
 *
 * @param ctx   GPU execution context.
 * @param uplo  Triangle of `a` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param trans Transpose operation applied to `a` (`LS_NO_TRANS` or `LS_TRANS`).
 * @param diag  Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
 * @param a     Square `n × n` triangular dense matrix.
 * @param x     Right-hand side vector of length `n` on entry, overwritten with the solution on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_trsv(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, const ls_dense_t* a, ls_vec_t* x);

/**
 * Dense general matrix-matrix multiplication: `C ← α op(A) op(B) + β C` (BLAS Level 3 `GEMM`;
 * Dongarra et al. 1990). Uses shared-memory tiled GPU kernels.
 *
 * @param ctx     GPU execution context.
 * @param trans_a Transpose operation for `a`.
 * @param trans_b Transpose operation for `b`.
 * @param alpha   Scalar multiplier `α`.
 * @param a       Left dense matrix (`op(A)` is `m × k`).
 * @param b       Right dense matrix (`op(B)` is `k × n`).
 * @param beta    Scalar multiplier `β`.
 * @param c       Destination `m × n` dense matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gemm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/**
 * Symmetric rank-k update: `C ← α A Aᵀ + β C` (`LS_NO_TRANS`) or `C ← α Aᵀ A + β C` (`LS_TRANS`),
 * updating only the specified triangle `uplo` of symmetric matrix `C` (BLAS Level 3 `SYRK`).
 *
 * @param ctx   GPU execution context.
 * @param uplo  Triangle of `c` to update (`LS_LOWER` or `LS_UPPER`).
 * @param trans `LS_NO_TRANS` for `A Aᵀ` (`A` is `n × k`), `LS_TRANS` for `Aᵀ A` (`A` is `k × n`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input dense factor matrix.
 * @param beta  Scalar multiplier `β`.
 * @param c     Symmetric `n × n` dense matrix updated in-place in triangle `uplo`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_syrk(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_dense_t* a, double beta, ls_dense_t* c);

/**
 * Dense triangular matrix solve with multiple right-hand sides in-place (BLAS Level 3 `TRSM`):
 * solves `op(A) X = α B` (`LS_LEFT`) or `X op(A) = α B` (`LS_RIGHT`), overwriting `B` with `X`.
 *
 * @param ctx   GPU execution context.
 * @param side  Whether triangular matrix `a` multiplies on `LS_LEFT` or `LS_RIGHT`.
 * @param uplo  Triangle of `a` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param trans Transpose operation applied to `a`.
 * @param diag  Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
 * @param alpha Scalar multiplier `α` applied to `b`.
 * @param a     Square triangular dense matrix.
 * @param b     Right-hand side dense matrix on entry, overwritten with solution `X` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_trsm(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_dense_t* a, ls_dense_t* b);

/**
 * Sparse CSR matrix-vector multiplication: `y ← α op(A) x + β y` (`SpMV`).
 * Uses load-balanced GPU CSR kernels (merge-path / adaptive warp-per-row).
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation applied to `a` (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Sparse `m × n` CSR matrix.
 * @param x     Input vector (length `n` if `LS_NO_TRANS`, `m` if `LS_TRANS`).
 * @param beta  Scalar multiplier `β`.
 * @param y     Output vector updated in-place (length `m` if `LS_NO_TRANS`, `n` if `LS_TRANS`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Sparse-dense matrix multiplication: `C ← α op(A) B + β C` (`SpMM`).
 *
 * @param ctx     GPU execution context.
 * @param trans_a Transpose operation applied to sparse matrix `a`.
 * @param alpha   Scalar multiplier `α`.
 * @param a       Sparse CSR matrix (`op(A)` is `m × k`).
 * @param b       Dense `k × n` GPU matrix.
 * @param beta    Scalar multiplier `β`.
 * @param c       Destination dense `m × n` GPU matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_spmm(const ls_context_t* ctx, ls_transpose_t trans_a, double alpha, const ls_csr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/**
 * Compute the explicit sparse CSR transpose `Aᵀ` of a GPU CSR matrix `A`.
 *
 * @param ctx    GPU execution context.
 * @param a      Input `m × n` CSR matrix.
 * @param out_at Receives newly allocated `n × m` transposed ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_transpose(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_at);

/**
 * Sparse matrix linear combination: `C ← α A + β B` (`SpGEAM`), merging sorted CSR sparsity
 * patterns of `A` and `B`.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param a     First `m × n` CSR matrix.
 * @param beta  Scalar multiplier `β`.
 * @param b     Second `m × n` CSR matrix (same shape and dtype as `a`).
 * @param out_c Receives newly allocated `m × n` ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_geam(const ls_context_t* ctx, double alpha, const ls_csr_t* a, double beta, const ls_csr_t* b, ls_csr_t** out_c);

/**
 * Sparse matrix-matrix product `C ← A B` (`SpGEMM`, Gustavson row-by-row symbolic + numeric
 * algorithm; Davis 2006). Used in algebraic multigrid Galerkin coarse operators `R A P` and
 * normal-equation assembly.
 *
 * @param ctx   GPU execution context.
 * @param a     Left `m × k` CSR matrix.
 * @param b     Right `k × n` CSR matrix (matching dtype).
 * @param out_c Receives newly allocated `m × n` ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_spgemm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, ls_csr_t** out_c);

/**
 * Compute the sparse Gram (normal-equations) matrix `G ← Aᵀ A` in CSR format directly from `A`.
 *
 * @param ctx     GPU execution context.
 * @param a       Input `m × n` CSR matrix (e.g., sparse Jacobian).
 * @param out_ata Receives newly allocated symmetric `n × n` ::ls_csr_t handle; free with ::ls_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_gram(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_ata);

/* ============================================================================
 * Dense Direct Solvers, Eigensolvers & SVD
 * ============================================================================ */

/**
 * Blocked GPU Cholesky factorization in-place (LAPACK `POTRF`; Golub & Van Loan 2013):
 * computes `A = L Lᵀ` (`LS_LOWER`) or `A = Uᵀ U` (`LS_UPPER`) for a symmetric positive
 * definite (SPD) dense matrix `A`, overwriting the referenced triangle with the factor.
 *
 * @param ctx  GPU execution context.
 * @param uplo Triangle of `a` containing the symmetric matrix and receiving the factor (`LS_LOWER` or `LS_UPPER`).
 * @param a    Square `n × n` SPD dense matrix, overwritten in-place.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* a);

/**
 * Solve a symmetric positive definite system `A X = B` with multiple right-hand sides in-place
 * using a Cholesky factor previously computed by ::ls_potrf() (LAPACK `POTRS`).
 *
 * @param ctx    GPU execution context.
 * @param uplo   Triangle in which the Cholesky factor is stored (`LS_LOWER` or `LS_UPPER`).
 * @param factor Factorized `n × n` dense matrix from ::ls_potrf().
 * @param b      Dense `n × nrhs` right-hand side matrix on entry, overwritten with solution `X` on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_dense_t* b);

/**
 * Solve a symmetric positive definite system `A x = b` for a single right-hand side vector in-place
 * using a Cholesky factor previously computed by ::ls_potrf().
 *
 * @param ctx    GPU execution context.
 * @param uplo   Triangle in which the Cholesky factor is stored (`LS_LOWER` or `LS_UPPER`).
 * @param factor Factorized `n × n` dense matrix from ::ls_potrf().
 * @param x      Right-hand side vector of length `n` on entry, overwritten with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_vec_t* x);

/**
 * Blocked Householder QR factorization in-place (LAPACK `GEQRF`; Golub & Van Loan 2013):
 * computes `A = Q R` for an `m × n` dense matrix (`m ≥ n`), storing `R` in the upper triangle
 * of `a`, Householder reflector vectors below the diagonal, and scalar factors `τ` in `out_tau`.
 *
 * @param ctx     GPU execution context.
 * @param a       Dense `m × n` matrix overwritten in-place with `R` and Householder reflectors.
 * @param out_tau Receives newly allocated ::ls_vec_t of length `min(m, n)` containing Householder scalars `τ`; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_geqrf(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t** out_tau);

/**
 * Multiply a dense matrix `C` on the left by the implicit orthogonal factor `Q` or `Qᵀ` produced
 * by ::ls_geqrf() in-place: `C ← op(Q) C` (LAPACK `ORMQR`).
 *
 * @param ctx   GPU execution context.
 * @param trans `LS_NO_TRANS` to apply `Q`, or `LS_TRANS` to apply `Qᵀ`.
 * @param qr    Factorized `m × k` matrix from ::ls_geqrf().
 * @param tau   Householder scalar vector from ::ls_geqrf().
 * @param c     Dense `m × nrhs` matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_ormqr(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_dense_t* c);

/**
 * Multiply a vector `x` by the implicit orthogonal factor `Q` or `Qᵀ` produced by ::ls_geqrf()
 * in-place: `x ← op(Q) x`.
 *
 * @param ctx   GPU execution context.
 * @param trans `LS_NO_TRANS` to apply `Q`, or `LS_TRANS` to apply `Qᵀ`.
 * @param qr    Factorized matrix from ::ls_geqrf().
 * @param tau   Householder scalar vector from ::ls_geqrf().
 * @param x     Vector of length `m` updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_ormqr_vec(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_vec_t* x);

/**
 * Solve a full-column-rank linear least-squares problem `min_x ‖A x − b‖₂` (`m ≥ n`) via
 * Householder QR factorization without modifying `a` or `b`.
 *
 * @param ctx   GPU execution context.
 * @param a     Dense `m × n` design matrix (`m ≥ n`).
 * @param b     Right-hand side vector of length `m`.
 * @param out_x Receives newly allocated solution ::ls_vec_t of length `n`; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_qr_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t** out_x);

/**
 * Solve a multi-RHS linear least-squares problem `min_X ‖A X − B‖_F` (`m ≥ n`) via Householder
 * QR factorization without modifying `a` or `b`.
 *
 * @param ctx   GPU execution context.
 * @param a     Dense `m × n` design matrix (`m ≥ n`).
 * @param b     Dense `m × nrhs` right-hand side matrix.
 * @param out_x Receives newly allocated `n × nrhs` solution ::ls_dense_t; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_qr_solve_mat(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_x);

/**
 * One-shot dense general linear solve `A x = b` via blocked LU factorization with partial
 * pivoting (`P A = L U`; LAPACK `GESV`). Overwrites `a` with the LU factors and `x` with the solution.
 *
 * @param ctx GPU execution context.
 * @param a   Square `n × n` dense matrix (overwritten in-place with LU factors).
 * @param x   Right-hand side vector of length `n` on entry, overwritten with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lu_solve(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t* x);

/**
 * One-shot dense general multi-RHS linear solve `A X = B` via blocked LU factorization with
 * partial pivoting (`P A = L U`). Overwrites `a` with the LU factors and `b` with `X`.
 *
 * @param ctx GPU execution context.
 * @param a   Square `n × n` dense matrix (overwritten in-place with LU factors).
 * @param b   Dense `n × nrhs` right-hand side matrix on entry, overwritten with solution `X` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lu_solve_mat(const ls_context_t* ctx, ls_dense_t* a, ls_dense_t* b);

/**
 * Allocate an empty reusable ::ls_dense_lu_t handle for dense partial-pivoting LU factorizations.
 *
 * @param ctx    GPU execution context.
 * @param dtype  Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_lu Receives newly allocated ::ls_dense_lu_t handle; free with ::ls_dense_lu_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_lu_create(const ls_context_t* ctx, ls_dtype_t dtype, ls_dense_lu_t** out_lu);

/**
 * Compute blocked LU factorization `P A = L U` with partial pivoting into reusable handle `lu`,
 * leaving input matrix `a` unmodified.
 *
 * @param ctx GPU execution context.
 * @param lu  Reusable ::ls_dense_lu_t handle.
 * @param a   Square `n × n` dense matrix with matching dtype.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_lu_factorize(const ls_context_t* ctx, ls_dense_lu_t* lu, const ls_dense_t* a);

/**
 * Solve `op(A) x = b` using a factorized ::ls_dense_lu_t handle (LAPACK `GETRS`).
 *
 * @param ctx   GPU execution context.
 * @param lu    Factorized ::ls_dense_lu_t handle.
 * @param trans `LS_NO_TRANS` to solve `A x = b`, or `LS_TRANS` to solve `Aᵀ x = b`.
 * @param b     Right-hand side vector of length `n`.
 * @param x     Pre-allocated output vector of length `n` receiving the solution.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_lu_solve(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);

/**
 * Solve multi-RHS system `op(A) X = B` using a factorized ::ls_dense_lu_t handle.
 *
 * @param ctx   GPU execution context.
 * @param lu    Factorized ::ls_dense_lu_t handle.
 * @param trans `LS_NO_TRANS` to solve `A X = B`, or `LS_TRANS` to solve `Aᵀ X = B`.
 * @param b     Dense `n × nrhs` right-hand side matrix.
 * @param x     Pre-allocated dense `n × nrhs` matrix receiving the solution `X`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_lu_solve_mat(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);

/**
 * Return the matrix dimension `n` of the last factorization stored in `lu` (`0` if unfactorized or `NULL`).
 *
 * @param lu Dense LU handle.
 * @return Dimension `n`.
 */
LS_API size_t      ls_dense_lu_dim(const ls_dense_lu_t* lu);

/**
 * Query whether `lu` holds a valid numeric factorization.
 *
 * @param lu Dense LU handle.
 * @return `1` if factorized, `0` otherwise.
 */
LS_API int         ls_dense_lu_is_factorized(const ls_dense_lu_t* lu);

/**
 * Destroy a ::ls_dense_lu_t handle and release its GPU factor buffers. Passing `NULL` is a safe no-op.
 *
 * @param lu Dense LU handle (may be `NULL`).
 */
LS_API void        ls_dense_lu_destroy(ls_dense_lu_t* lu);

/**
 * Symmetric dense eigensolver `A V = V diag(λ)` (LAPACK `SYEVD`, Householder tridiagonalization +
 * divide-and-conquer; Cuppen 1981, Golub & Van Loan 2013). Eigenvalues are returned in ascending order.
 *
 * @param ctx              GPU execution context.
 * @param job              `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
 * @param uplo             Triangle of symmetric `a` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param a                Square `n × n` symmetric dense matrix (unmodified).
 * @param out_eigenvalues  Receives newly allocated ::ls_vec_t of `n` ascending real eigenvalues; free with ::ls_vec_destroy().
 * @param out_eigenvectors Receives newly allocated `n × n` orthonormal eigenvector matrix `V` (columns are eigenvectors); may be `NULL` when `job == LS_EIG_VALUES_ONLY`; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_syevd(
    const ls_context_t* ctx,
    ls_eig_job_t        job,
    ls_uplo_t           uplo,
    const ls_dense_t*   a,
    ls_vec_t**          out_eigenvalues,
    ls_dense_t**        out_eigenvectors
);

/**
 * Generalized symmetric-definite eigensolver (LAPACK `SYGVD`), reducing the pencil via Cholesky
 * factorization of SPD matrix `B` to standard symmetric form and solving via `SYEVD`.
 * Supports `A x = λ B x` (`LS_GEN_EIG_AX_LAMBDA_BX`), `A B x = λ x` (`LS_GEN_EIG_ABX_LAMBDA_X`),
 * and `B A x = λ x` (`LS_GEN_EIG_BAX_LAMBDA_X`).
 *
 * @param ctx              GPU execution context.
 * @param itype            Generalized eigenproblem type (::ls_gen_eig_type_t).
 * @param job              `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
 * @param uplo             Triangle of `a` and `b` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param a                Square `n × n` symmetric dense matrix.
 * @param b                Square `n × n` symmetric positive definite (SPD) dense matrix.
 * @param out_eigenvalues  Receives newly allocated ::ls_vec_t of `n` ascending real eigenvalues; free with ::ls_vec_destroy().
 * @param out_eigenvectors Receives newly allocated `n × n` generalized eigenvector matrix; may be `NULL` when `job == LS_EIG_VALUES_ONLY`; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sygvd(
    const ls_context_t* ctx,
    ls_gen_eig_type_t   itype,
    ls_eig_job_t        job,
    ls_uplo_t           uplo,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    ls_vec_t**          out_eigenvalues,
    ls_dense_t**        out_eigenvectors
);

/**
 * Thin Singular Value Decomposition `A = U diag(s) Vᵀ` (LAPACK `GESVD`; Golub & Van Loan 2013)
 * of a general `m × n` dense matrix, with `k = min(m, n)` non-negative singular values sorted
 * in descending order (`s_0 ≥ s_1 ≥ … ≥ s_{k-1} ≥ 0`).
 *
 * @param ctx    GPU execution context.
 * @param job    `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
 * @param a      Input `m × n` dense matrix (unmodified).
 * @param out_s  Receives newly allocated ::ls_vec_t of `k = min(m, n)` singular values; free with ::ls_vec_destroy().
 * @param out_u  Receives newly allocated `m × k` left singular vectors `U` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with ::ls_dense_destroy().
 * @param out_vt Receives newly allocated `k × n` transposed right singular vectors `Vᵀ` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gesvd(
    const ls_context_t* ctx,
    ls_svd_job_t        job,
    const ls_dense_t*   a,
    ls_vec_t**          out_s,
    ls_dense_t**        out_u,
    ls_dense_t**        out_vt
);

/* ============================================================================
 * Strided-Batched Dense BLAS & Solvers
 * ============================================================================ */

/**
 * Strided-batched dense matrix multiplication: for each slice `i ∈ [0, batch_count)`,
 * `C_i ← α op(A_i) op(B_i) + β C_i`.
 *
 * @param ctx     GPU execution context.
 * @param trans_a Transpose operation applied to each `A_i`.
 * @param trans_b Transpose operation applied to each `B_i`.
 * @param alpha   Scalar multiplier `α`.
 * @param a       Batched left matrices (`op(A_i)` is `m × k`).
 * @param b       Batched right matrices (`op(B_i)` is `k × n`).
 * @param beta    Scalar multiplier `β`.
 * @param c       Batched destination `m × n` matrices updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gemm_strided_batched(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_batched_t* a, const ls_batched_t* b, double beta, ls_batched_t* c);

/**
 * Strided-batched symmetric rank-k update: for each slice `i`, computes
 * `C_i ← α A_i A_iᵀ + β C_i` (`LS_NO_TRANS`) or `C_i ← α A_iᵀ A_i + β C_i` (`LS_TRANS`).
 *
 * @param ctx   GPU execution context.
 * @param uplo  Triangle of each `C_i` updated (`LS_LOWER` or `LS_UPPER`).
 * @param trans Transpose operation applied to each `A_i`.
 * @param alpha Scalar multiplier `α`.
 * @param a     Batched input matrices.
 * @param beta  Scalar multiplier `β`.
 * @param c     Batched symmetric destination matrices updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_syrk_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_batched_t* a, double beta, ls_batched_t* c);

/**
 * Strided-batched triangular matrix solve in-place: solves `op(A_i) X_i = α B_i` (`LS_LEFT`)
 * or `X_i op(A_i) = α B_i` (`LS_RIGHT`) across all slices simultaneously.
 *
 * @param ctx   GPU execution context.
 * @param side  `LS_LEFT` or `LS_RIGHT`.
 * @param uplo  Triangle of each `A_i` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param trans Transpose operation applied to each `A_i`.
 * @param diag  Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Batched square triangular matrices.
 * @param b     Batched right-hand sides on entry, overwritten with solutions `X_i` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_trsm_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_batched_t* a, ls_batched_t* b);

/**
 * Strided-batched lower Cholesky factorization in-place: computes `A_i = L_i L_iᵀ` for every
 * SPD slice `i ∈ [0, batch_count)` in parallel on GPU.
 *
 * @param ctx GPU execution context.
 * @param a   Batched square `n × n` SPD matrices overwritten in-place with lower Cholesky factors `L_i`.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a);

/**
 * Strided-batched Cholesky multi-RHS solve in-place: solves `L_i L_iᵀ X_i = B_i` across all slices.
 *
 * @param ctx GPU execution context.
 * @param l   Batched lower Cholesky factors from ::ls_potrf_strided_batched().
 * @param b   Batched `n × nrhs` right-hand sides on entry, overwritten with solutions `X_i` on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrs_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, ls_batched_t* b);

/**
 * Strided-batched Cholesky vector solve on flat stacked vectors (ideal for block-Jacobi
 * preconditioning): solves `L_i L_iᵀ z_i = r_i` for `i = 0, …, batch_count - 1` where `r` and `z`
 * hold `batch_count * n` contiguous elements.
 *
 * @param ctx GPU execution context.
 * @param l   Batched `n × n` lower Cholesky factors.
 * @param r   Stacked input vector of length `batch_count * n`.
 * @param z   Pre-allocated stacked output vector of length `batch_count * n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_potrs_vec_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, const ls_vec_t* r, ls_vec_t* z);

/**
 * Strided-batched LU factorization with partial pivoting in-place: computes `P_i A_i = L_i U_i`
 * across all slices on GPU.
 *
 * @param ctx        GPU execution context.
 * @param a          Batched square `n × n` matrices overwritten in-place with packed LU factors.
 * @param out_pivots Receives newly allocated ::ls_batched_lu_pivots_t handle; free with ::ls_batched_lu_pivots_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_getrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_batched_lu_pivots_t** out_pivots);

/**
 * Strided-batched LU multi-RHS solve in-place: solves `op(A_i) X_i = B_i` using LU factors and
 * pivots from ::ls_getrf_strided_batched().
 *
 * @param ctx    GPU execution context.
 * @param trans  `LS_NO_TRANS` or `LS_TRANS`.
 * @param lu     Batched LU factors from ::ls_getrf_strided_batched().
 * @param pivots Batched pivot indices from ::ls_getrf_strided_batched().
 * @param b      Batched `n × nrhs` right-hand sides on entry, overwritten with solutions on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_getrs_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, ls_batched_t* b);

/**
 * Strided-batched LU vector solve on flat stacked vectors of length `batch_count * n`:
 * solves `op(A_i) z_i = r_i` for every slice `i`.
 *
 * @param ctx    GPU execution context.
 * @param trans  `LS_NO_TRANS` or `LS_TRANS`.
 * @param lu     Batched `n × n` LU factors.
 * @param pivots Batched pivot indices from ::ls_getrf_strided_batched().
 * @param r      Stacked input vector of length `batch_count * n`.
 * @param z      Pre-allocated stacked output vector of length `batch_count * n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_getrs_vec_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, const ls_vec_t* r, ls_vec_t* z);

/**
 * Destroy a batched LU pivot array handle. Passing `NULL` is a safe no-op.
 *
 * @param pivots Batched pivot handle (may be `NULL`).
 */
LS_API void        ls_batched_lu_pivots_destroy(ls_batched_lu_pivots_t* pivots);

/**
 * Strided-batched Householder QR factorization in-place: computes `A_i = Q_i R_i` for every
 * `m × n` slice `i ∈ [0, batch_count)`.
 *
 * @param ctx     GPU execution context.
 * @param a       Batched `m × n` matrices overwritten in-place with `R_i` and Householder reflectors.
 * @param out_tau Receives newly allocated packed ::ls_vec_t of length `batch_count * min(m, n)` holding Householder scalars; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_geqrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_vec_t** out_tau);

/**
 * Strided-batched orthogonal multiplication by implicit Householder `Q_i` factors in-place:
 * `C_i ← op(Q_i) C_i` (`LS_LEFT`) or `C_i ← C_i op(Q_i)` (`LS_RIGHT`).
 *
 * @param ctx   GPU execution context.
 * @param side  `LS_LEFT` or `LS_RIGHT`.
 * @param trans `LS_NO_TRANS` (`Q_i`) or `LS_TRANS` (`Q_iᵀ`).
 * @param qr    Batched QR factors from ::ls_geqrf_strided_batched().
 * @param tau   Packed Householder scalars from ::ls_geqrf_strided_batched().
 * @param c     Batched dense matrices updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_ormqr_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_transpose_t trans, const ls_batched_t* qr, const ls_vec_t* tau, ls_batched_t* c);

/**
 * Strided-batched linear least-squares solve `min_{X_i} ‖A_i X_i − B_i‖_F` across all slices
 * via batched Householder QR. `a` and `b` may be overwritten with intermediate workspace data.
 *
 * @param ctx   GPU execution context.
 * @param a     Batched `m × n` matrices (`m ≥ n`, mutated in-place).
 * @param b     Batched `m × nrhs` right-hand side matrices (mutated in-place).
 * @param out_x Receives newly allocated batched `n × nrhs` solution ::ls_batched_t; free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_qr_solve_strided_batched(const ls_context_t* ctx, ls_batched_t* a, const ls_batched_t* b, ls_batched_t** out_x);

/* ============================================================================
 * Sparse Direct Solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`)
 * ============================================================================ */

/**
 * Perform symbolic analysis (fill-reducing ordering, elimination tree, supernode amalgamation,
 * and symbolic factor structure) for supernodal GPU sparse Cholesky (`P A Pᵀ = L Lᵀ`;
 * Liu 1990, Davis 2006) from host CSR index arrays.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Numeric working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension (`n × n` symmetric positive definite matrix).
 * @param row_ptr    Host CSR row offsets of length `n + 1`.
 * @param col_ind    Host CSR column indices of length `row_ptr[n]`.
 * @param ordering   Fill-reducing permutation strategy (e.g., `LS_ORDERING_AMD` or `LS_ORDERING_NESTED_DISSECTION`).
 * @param out_solver Receives newly allocated ::ls_sparse_cholesky_t handle; free with ::ls_sparse_cholesky_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_analyze(
    const ls_context_t*    ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_ind,
    ls_ordering_t          ordering,
    ls_sparse_cholesky_t** out_solver
);

/**
 * Perform symbolic analysis for supernodal GPU sparse Cholesky directly from a GPU CSR matrix.
 * `solver_dtype` may differ from `a`'s dtype (e.g., pass `LS_DTYPE_F32` with an `f64` matrix `a`
 * to prepare for ::ls_mixed_precision_sparse_cholesky_solve()).
 *
 * @param ctx          GPU execution context.
 * @param solver_dtype Working precision of the Cholesky factor (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param a            Square `n × n` GPU CSR matrix defining the sparsity pattern.
 * @param ordering     Fill-reducing permutation strategy (::ls_ordering_t).
 * @param out_solver   Receives newly allocated ::ls_sparse_cholesky_t handle; free with ::ls_sparse_cholesky_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_analyze_csr(
    const ls_context_t*    ctx,
    ls_dtype_t             solver_dtype,
    const ls_csr_t*        a,
    ls_ordering_t          ordering,
    ls_sparse_cholesky_t** out_solver
);

/**
 * Compute numeric supernodal sparse Cholesky factorization `P A Pᵀ = L Lᵀ` on GPU.
 * May be called repeatedly with updated numeric values sharing the analyzed sparsity pattern.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_sparse_cholesky_t handle.
 * @param a      Symmetric positive definite `n × n` CSR matrix matching the analyzed pattern and solver dtype.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_factorize(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a);

/**
 * Solve `A x = b` via permuted forward and backward supernodal triangular solves
 * (`Pᵀ L⁻ᵀ L⁻¹ P b`) using a factorized ::ls_sparse_cholesky_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_cholesky_t handle.
 * @param b      Right-hand side GPU vector of length `n`.
 * @param x      Pre-allocated solution GPU vector of length `n` overwritten with `x`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_solve(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Solve multi-RHS SPD system `A X = B` using a factorized ::ls_sparse_cholesky_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_cholesky_t handle.
 * @param b      Dense `n × nrhs` right-hand side matrix.
 * @param x      Pre-allocated dense `n × nrhs` solution matrix overwritten with `X`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_solve_mat(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_dense_t* b, ls_dense_t* x);

/**
 * Return the matrix dimension `n` of a ::ls_sparse_cholesky_t handle (`0` if `solver == NULL`).
 *
 * @param solver Sparse Cholesky handle.
 * @return Matrix dimension `n`.
 */
LS_API size_t      ls_sparse_cholesky_dim(const ls_sparse_cholesky_t* solver);

/**
 * Return the working element dtype of a ::ls_sparse_cholesky_t handle.
 *
 * @param solver Sparse Cholesky handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_sparse_cholesky_dtype(const ls_sparse_cholesky_t* solver);

/**
 * Query whether a ::ls_sparse_cholesky_t handle holds a valid numeric factorization.
 *
 * @param solver Sparse Cholesky handle.
 * @return `1` if factorized, `0` otherwise.
 */
LS_API int         ls_sparse_cholesky_is_factorized(const ls_sparse_cholesky_t* solver);

/**
 * Return the number of stored non-zeros in the symbolic/numeric Cholesky factor `L`.
 *
 * @param solver Sparse Cholesky handle.
 * @return Non-zero count of `L` (`0` if `solver == NULL`).
 */
LS_API size_t      ls_sparse_cholesky_nnz_l(const ls_sparse_cholesky_t* solver);

/**
 * Destroy a ::ls_sparse_cholesky_t handle and release its GPU buffers. Passing `NULL` is a safe no-op.
 *
 * @param solver Sparse Cholesky handle (may be `NULL`).
 */
LS_API void        ls_sparse_cholesky_destroy(ls_sparse_cholesky_t* solver);

/**
 * Perform symbolic analysis for supernodal GPU sparse symmetric indefinite `L D Lᵀ` factorization
 * (`P A Pᵀ = L D Lᵀ` with Bunch-Kaufman 1×1 and 2×2 pivoting; Duff & Reid 1983, Hogg et al. 2016)
 * from host CSR index arrays.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension (`n × n` symmetric matrix).
 * @param row_ptr    Host CSR row offsets of length `n + 1`.
 * @param col_ind    Host CSR column indices.
 * @param ordering   Fill-reducing permutation strategy (::ls_ordering_t).
 * @param config     Optional pivoting/regularization config; pass `NULL` to use ::ls_ldlt_config_default().
 * @param out_solver Receives newly allocated ::ls_sparse_ldlt_t handle; free with ::ls_sparse_ldlt_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_analyze(
    const ls_context_t*     ctx,
    ls_dtype_t              dtype,
    size_t                  n,
    const int32_t*          row_ptr,
    const int32_t*          col_ind,
    ls_ordering_t           ordering,
    const ls_ldlt_config_t* config,
    ls_sparse_ldlt_t**      out_solver
);

/**
 * Perform symbolic analysis for supernodal GPU sparse symmetric indefinite `L D Lᵀ` directly
 * from a GPU CSR matrix.
 *
 * @param ctx          GPU execution context.
 * @param solver_dtype Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param a            Square `n × n` GPU CSR matrix defining the sparsity pattern.
 * @param ordering     Fill-reducing permutation strategy (::ls_ordering_t).
 * @param config       Optional pivoting/regularization config; pass `NULL` for ::ls_ldlt_config_default().
 * @param out_solver   Receives newly allocated ::ls_sparse_ldlt_t handle; free with ::ls_sparse_ldlt_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_analyze_csr(
    const ls_context_t*     ctx,
    ls_dtype_t              solver_dtype,
    const ls_csr_t*         a,
    ls_ordering_t           ordering,
    const ls_ldlt_config_t* config,
    ls_sparse_ldlt_t**      out_solver
);

/**
 * Compute numeric sparse symmetric indefinite factorization `P A Pᵀ = L D Lᵀ` with 1×1 and
 * 2×2 Bunch-Kaufman pivots and exact Sylvester inertia.
 *
 * @param ctx         GPU execution context.
 * @param solver      Analyzed ::ls_sparse_ldlt_t handle.
 * @param a           Symmetric `n × n` CSR matrix matching the analyzed pattern and solver dtype.
 * @param out_inertia Optional pointer receiving exact eigenvalue counts `(n₊, n₋, n₀)`; may be `NULL`.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_factorize(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, ls_inertia_t* out_inertia);

/**
 * Solve symmetric indefinite system `A x = b` (`Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P b`) using a factorized ::ls_sparse_ldlt_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_ldlt_t handle.
 * @param b      Right-hand side GPU vector of length `n`.
 * @param x      Pre-allocated solution GPU vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_solve(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Solve multi-RHS symmetric indefinite system `A X = B` using a factorized ::ls_sparse_ldlt_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_ldlt_t handle.
 * @param b      Dense `n × nrhs` right-hand side matrix.
 * @param x      Pre-allocated dense `n × nrhs` solution matrix.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_solve_mat(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_dense_t* b, ls_dense_t* x);

/**
 * Retrieve the Sylvester inertia `(n₊, n₋, n₀)` computed during the most recent ::ls_sparse_ldlt_factorize().
 *
 * @param solver      Factorized ::ls_sparse_ldlt_t handle.
 * @param out_inertia Receives the exact inertia counts.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_ldlt_inertia(const ls_sparse_ldlt_t* solver, ls_inertia_t* out_inertia);

/**
 * Return the matrix dimension `n` of a ::ls_sparse_ldlt_t handle (`0` if `solver == NULL`).
 *
 * @param solver Sparse `L D Lᵀ` handle.
 * @return Matrix dimension `n`.
 */
LS_API size_t      ls_sparse_ldlt_dim(const ls_sparse_ldlt_t* solver);

/**
 * Return the working element dtype of a ::ls_sparse_ldlt_t handle.
 *
 * @param solver Sparse `L D Lᵀ` handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_sparse_ldlt_dtype(const ls_sparse_ldlt_t* solver);

/**
 * Query whether a ::ls_sparse_ldlt_t handle holds a valid numeric factorization.
 *
 * @param solver Sparse `L D Lᵀ` handle.
 * @return `1` if factorized, `0` otherwise.
 */
LS_API int         ls_sparse_ldlt_is_factorized(const ls_sparse_ldlt_t* solver);

/**
 * Destroy a ::ls_sparse_ldlt_t handle and release its GPU buffers. Passing `NULL` is a safe no-op.
 *
 * @param solver Sparse `L D Lᵀ` handle (may be `NULL`).
 */
LS_API void        ls_sparse_ldlt_destroy(ls_sparse_ldlt_t* solver);

/**
 * Perform symbolic analysis for general non-symmetric GPU sparse LU factorization
 * (`P A Q = L U`; Li & Demmel 2003, Davis 2006) from host CSR index arrays.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension (`n × n`).
 * @param row_ptr    Host CSR row offsets of length `n + 1`.
 * @param col_ind    Host CSR column indices.
 * @param config     Optional LU ordering/matching config; pass `NULL` to use ::ls_sparse_lu_config_default().
 * @param out_solver Receives newly allocated ::ls_sparse_lu_t handle; free with ::ls_sparse_lu_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_analyze(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       n,
    const int32_t*               row_ptr,
    const int32_t*               col_ind,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);

/**
 * Perform symbolic analysis for general non-symmetric GPU sparse LU directly from a GPU CSR matrix.
 * Inherits the working precision (`f32` or `f64`) from `a`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square `n × n` GPU CSR matrix defining the sparsity pattern.
 * @param config     Optional LU ordering/matching config; pass `NULL` for ::ls_sparse_lu_config_default().
 * @param out_solver Receives newly allocated ::ls_sparse_lu_t handle; free with ::ls_sparse_lu_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_analyze_csr(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);

/**
 * Compute numeric sparse LU factorization `P A Q = L U` on GPU, reusing the symbolic structure
 * stored in `solver`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_sparse_lu_t handle.
 * @param a      General square `n × n` CSR matrix matching the analyzed pattern and dtype.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_factorize(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a);

/**
 * Solve `op(A) x = b` (`A x = b` or `Aᵀ x = b`) using a factorized ::ls_sparse_lu_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_lu_t handle.
 * @param trans  `LS_NO_TRANS` for `A x = b` or `LS_TRANS` for `Aᵀ x = b`.
 * @param b      Right-hand side GPU vector of length `n`.
 * @param x      Pre-allocated solution GPU vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_solve(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);

/**
 * Solve multi-RHS general system `op(A) X = B` using a factorized ::ls_sparse_lu_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_lu_t handle.
 * @param trans  `LS_NO_TRANS` for `A X = B` or `LS_TRANS` for `Aᵀ X = B`.
 * @param b      Dense `n × nrhs` right-hand side matrix.
 * @param x      Pre-allocated dense `n × nrhs` solution matrix.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_solve_mat(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);

/**
 * Return the matrix dimension `n` of a ::ls_sparse_lu_t handle (`0` if `solver == NULL`).
 *
 * @param solver Sparse LU handle.
 * @return Matrix dimension `n`.
 */
LS_API size_t      ls_sparse_lu_dim(const ls_sparse_lu_t* solver);

/**
 * Return the working element dtype of a ::ls_sparse_lu_t handle.
 *
 * @param solver Sparse LU handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_sparse_lu_dtype(const ls_sparse_lu_t* solver);

/**
 * Query whether a ::ls_sparse_lu_t handle holds a valid numeric factorization.
 *
 * @param solver Sparse LU handle.
 * @return `1` if factorized, `0` otherwise.
 */
LS_API int         ls_sparse_lu_is_factorized(const ls_sparse_lu_t* solver);

/**
 * Return the combined non-zero count `nnz(L) + nnz(U)` of the sparse LU factors.
 *
 * @param solver Sparse LU handle.
 * @return Combined factor non-zero count (`0` if `solver == NULL`).
 */
LS_API size_t      ls_sparse_lu_nnz_lu(const ls_sparse_lu_t* solver);

/**
 * Destroy a ::ls_sparse_lu_t handle and release its GPU buffers. Passing `NULL` is a safe no-op.
 *
 * @param solver Sparse LU handle (may be `NULL`).
 */
LS_API void        ls_sparse_lu_destroy(ls_sparse_lu_t* solver);

/**
 * Perform symbolic analysis (column fill-reducing ordering, column elimination tree, and
 * multifrontal Householder structure; Davis 2011) for sparse QR factorization `A P = Q R`
 * of an `nrows × ncols` (`nrows ≥ ncols`) matrix from host CSR index arrays.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param nrows      Number of rows `m` (`m ≥ n`).
 * @param ncols      Number of columns `n`.
 * @param row_ptr    Host CSR row offsets of length `nrows + 1`.
 * @param col_ind    Host CSR column indices.
 * @param ordering   Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
 * @param out_solver Receives newly allocated ::ls_sparse_qr_t handle; free with ::ls_sparse_qr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr_analyze(
    const ls_context_t* ctx,
    ls_dtype_t          dtype,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    ls_ordering_t       ordering,
    ls_sparse_qr_t**    out_solver
);

/**
 * Perform symbolic analysis for multifrontal GPU sparse QR directly from a GPU CSR matrix.
 *
 * @param ctx        GPU execution context.
 * @param a          Rectangular (`nrows ≥ ncols`) GPU CSR matrix.
 * @param ordering   Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
 * @param out_solver Receives newly allocated ::ls_sparse_qr_t handle; free with ::ls_sparse_qr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr_analyze_csr(
    const ls_context_t* ctx,
    const ls_csr_t*     a,
    ls_ordering_t       ordering,
    ls_sparse_qr_t**    out_solver
);

/**
 * Compute numeric multifrontal sparse Householder QR factorization `A P = Q R` on GPU.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_sparse_qr_t handle.
 * @param a      CSR matrix matching the analyzed dimensions, sparsity pattern, and dtype.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr_factorize(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_csr_t* a);

/**
 * Solve the sparse linear least-squares problem `min_x ‖A x − b‖₂` via `x = P R⁻¹ Qᵀ b`
 * using a factorized ::ls_sparse_qr_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_qr_t handle.
 * @param b      Right-hand side GPU vector of length `nrows`.
 * @param x      Pre-allocated solution GPU vector of length `ncols`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr_solve_ls(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Solve the multi-RHS sparse linear least-squares problem `min_X ‖A X − B‖_F` using a factorized
 * ::ls_sparse_qr_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_sparse_qr_t handle.
 * @param b      Dense `nrows × nrhs` right-hand side matrix.
 * @param x      Pre-allocated dense `ncols × nrhs` solution matrix.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr_solve_ls_mat(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_dense_t* b, ls_dense_t* x);

/**
 * Return the row count `nrows` of a ::ls_sparse_qr_t handle (`0` if `solver == NULL`).
 *
 * @param solver Sparse QR handle.
 * @return Row count.
 */
LS_API size_t      ls_sparse_qr_nrows(const ls_sparse_qr_t* solver);

/**
 * Return the column count `ncols` of a ::ls_sparse_qr_t handle (`0` if `solver == NULL`).
 *
 * @param solver Sparse QR handle.
 * @return Column count.
 */
LS_API size_t      ls_sparse_qr_ncols(const ls_sparse_qr_t* solver);

/**
 * Return the working element dtype of a ::ls_sparse_qr_t handle.
 *
 * @param solver Sparse QR handle.
 * @return ::ls_dtype_t (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 */
LS_API ls_dtype_t  ls_sparse_qr_dtype(const ls_sparse_qr_t* solver);

/**
 * Query whether a ::ls_sparse_qr_t handle holds a valid numeric factorization.
 *
 * @param solver Sparse QR handle.
 * @return `1` if factorized, `0` otherwise.
 */
LS_API int         ls_sparse_qr_is_factorized(const ls_sparse_qr_t* solver);

/**
 * Destroy a ::ls_sparse_qr_t handle and release its GPU buffers. Passing `NULL` is a safe no-op.
 *
 * @param solver Sparse QR handle (may be `NULL`).
 */
LS_API void        ls_sparse_qr_destroy(ls_sparse_qr_t* solver);

/* ============================================================================
 * Mixed-Precision Iterative Refinement (f32 Factorization + f64 Accuracy)
 * ============================================================================ */

/**
 * Solve a dense symmetric positive definite `f64` system `A x = b` to full `f64` accuracy by
 * factorizing a cast `f32` copy via Cholesky (`L Lᵀ ≈ A`) and iterating `f64` residual
 * corrections `r_k = b − A x_k`, `x_{k+1} = x_k + (L Lᵀ)⁻¹ r_k` (Carson & Higham 2018).
 *
 * @param ctx        GPU execution context (must support `f64`).
 * @param a_f64      Square `n × n` `LS_DTYPE_F64` SPD dense matrix (unmodified).
 * @param b_f64      `LS_DTYPE_F64` right-hand side vector of length `n`.
 * @param x_f64      Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
 * @param config     Optional refinement config; pass `NULL` for ::ls_refinement_config_default().
 * @param out_report Optional pointer receiving convergence diagnostics; may be `NULL`.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_dense_cholesky_solve(
    const ls_context_t*           ctx,
    const ls_dense_t*             a_f64,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);

/**
 * Cast `a_f64` to `f32`, factorize into `solver_f32` (`LS_DTYPE_F32`), and solve `A x = b`
 * to full `f64` precision via iterative refinement (Carson & Higham 2018).
 *
 * @param ctx        GPU execution context (must support `f64`).
 * @param a_f64      Square `n × n` `LS_DTYPE_F64` SPD CSR matrix.
 * @param solver_f32 Analyzed `LS_DTYPE_F32` ::ls_sparse_cholesky_t handle (factorized in-place).
 * @param b_f64      `LS_DTYPE_F64` right-hand side vector of length `n`.
 * @param x_f64      Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
 * @param config     Optional refinement config; pass `NULL` for ::ls_refinement_config_default().
 * @param out_report Optional pointer receiving convergence diagnostics; may be `NULL`.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_solve(
    const ls_context_t*           ctx,
    const ls_csr_t*               a_f64,
    ls_sparse_cholesky_t*         solver_f32,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);

/**
 * Solve and refine `A x = b` to `f64` precision reusing an already-factorized `LS_DTYPE_F32`
 * ::ls_sparse_cholesky_t handle (avoids re-factorizing `A` for multiple right-hand sides).
 *
 * @param ctx        GPU execution context (must support `f64`).
 * @param a_f64      Square `n × n` `LS_DTYPE_F64` SPD CSR matrix matching `solver_f32`.
 * @param solver_f32 Previously factorized `LS_DTYPE_F32` ::ls_sparse_cholesky_t handle.
 * @param b_f64      `LS_DTYPE_F64` right-hand side vector of length `n`.
 * @param x_f64      Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
 * @param config     Optional refinement config; pass `NULL` for ::ls_refinement_config_default().
 * @param out_report Optional pointer receiving convergence diagnostics; may be `NULL`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_refine(
    const ls_context_t*           ctx,
    const ls_csr_t*               a_f64,
    ls_sparse_cholesky_t*         solver_f32,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);

/* ============================================================================
 * Preconditioners, CSR Transpose Pair & Krylov Iterative Solvers
 * ============================================================================ */

/**
 * Create an identity (no-op) preconditioner `z ← r` for the specified element dtype.
 *
 * @param ctx         GPU execution context.
 * @param dtype       Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_precond_t** out_precond);

/**
 * Create a Jacobi (diagonal inverse) preconditioner `z_i ← r_i / A(i, i)` extracted from a
 * square CSR matrix `A` (zero diagonals safely fall back to unit scaling).
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix.
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);

/**
 * Create a Jacobi (diagonal inverse) preconditioner `z_i ← r_i / diag[i]` directly from a GPU vector.
 *
 * @param ctx         GPU execution context.
 * @param diag        Diagonal entries vector of length `n`.
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_jacobi_from_diag(const ls_context_t* ctx, const ls_vec_t* diag, ls_precond_t** out_precond);

/**
 * Create a zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ≈ L Lᵀ` preserving the
 * sparsity pattern of `A`'s lower triangle; Saad 2003) with GPU level-scheduled triangular solves.
 * Ideal for SPD systems solved with PCG.
 *
 * @param ctx         GPU execution context.
 * @param a           Square symmetric positive definite CSR matrix.
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_ic0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);

/**
 * Create a zero-fill Incomplete LU `ILU(0)` preconditioner (`A ≈ L U` preserving `A`'s
 * sparsity pattern; Saad 2003) with GPU level-scheduled triangular solves.
 * Ideal for general non-symmetric systems solved with GMRES or BiCGSTAB.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix.
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_ilu0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);

/**
 * Create a fixed-block-size Block-Jacobi preconditioner extracting `block_size × block_size`
 * diagonal blocks from `A` and inverting them via strided-batched GPU factorizations.
 * Ideal for vector-valued PDEs (elasticity, Navier-Stokes, bundle adjustment).
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix.
 * @param block_size  Diagonal block dimension `b ≥ 1`.
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_block_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_precond_t** out_precond);

/**
 * Wrap a user-supplied C callback (`z ← M⁻¹ r`) as an ::ls_precond_t handle usable with any
 * real Krylov solver or eigensolver.
 *
 * @param ctx         GPU execution context.
 * @param dtype       Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param apply_fn    Callback invoked to apply the preconditioner (`z ← M⁻¹ r`).
 * @param user_data   Opaque caller pointer forwarded to `apply_fn` (must outlive the handle).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_UNSUPPORTED_PRECISION`.
 */
LS_API ls_status_t ls_precond_from_callback(const ls_context_t* ctx, ls_dtype_t dtype, ls_apply_fn apply_fn, void* user_data, ls_precond_t** out_precond);

/**
 * Update numeric values of an existing preconditioner in-place from a CSR matrix `a` sharing
 * the same sparsity pattern (avoids redoing symbolic analysis / level scheduling).
 *
 * @param ctx     GPU execution context.
 * @param precond Preconditioner handle to refresh in-place.
 * @param a       Updated square CSR matrix.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_refactorize(const ls_context_t* ctx, ls_precond_t* precond, const ls_csr_t* a);

/**
 * Apply a preconditioner directly to a residual vector: `z ← M⁻¹ r`.
 *
 * @param ctx     GPU execution context.
 * @param precond Preconditioner handle.
 * @param r       Input residual GPU vector.
 * @param z       Pre-allocated output GPU vector overwritten with `M⁻¹ r`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_apply(const ls_context_t* ctx, const ls_precond_t* precond, const ls_vec_t* r, ls_vec_t* z);

/**
 * Destroy a real ::ls_precond_t handle and release its GPU resources. Passing `NULL` is a safe no-op.
 *
 * @param precond Preconditioner handle (may be `NULL`).
 */
LS_API void        ls_precond_destroy(ls_precond_t* precond);

/**
 * Construct an ::ls_csr_transpose_pair_t storing both `A` and its explicit CSR transpose `Aᵀ`
 * plus a GPU scatter map for zero-allocation numeric updates (consumed by ::ls_cgnr_solve()).
 *
 * @param ctx      GPU execution context.
 * @param a        Input rectangular or square CSR matrix `A`.
 * @param out_pair Receives newly allocated ::ls_csr_transpose_pair_t handle; free with ::ls_csr_transpose_pair_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_transpose_pair_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_transpose_pair_t** out_pair);

/**
 * Update numeric `f64` values of both `A` and `Aᵀ` inside a transpose pair from host memory
 * without reallocating or recomputing the transpose sparsity pattern.
 *
 * @param ctx    GPU execution context.
 * @param pair   Target `LS_DTYPE_F64` transpose pair (mutated in-place).
 * @param values Host array of `nnz` new `double` values in `A`'s CSR order.
 * @param nnz    Must match the non-zero count of `A`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_transpose_pair_update_values_f64(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const double* values, size_t nnz);

/**
 * Update numeric `f32` values of both `A` and `Aᵀ` inside a transpose pair from host memory.
 *
 * @param ctx    GPU execution context.
 * @param pair   Target `LS_DTYPE_F32` transpose pair (mutated in-place).
 * @param values Host array of `nnz` new `float` values in `A`'s CSR order.
 * @param nnz    Must match the non-zero count of `A`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_transpose_pair_update_values_f32(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const float* values, size_t nnz);

/**
 * Update numeric values of both `A` and `Aᵀ` inside a transpose pair from a device vector
 * (zero host round-trip).
 *
 * @param ctx    GPU execution context.
 * @param pair   Target transpose pair (mutated in-place).
 * @param values Device vector of length `nnz` with matching dtype.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_transpose_pair_update_values_device(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const ls_vec_t* values);

/**
 * Destroy an ::ls_csr_transpose_pair_t handle. Passing `NULL` is a safe no-op.
 *
 * @param pair Transpose pair handle (may be `NULL`).
 */
LS_API void        ls_csr_transpose_pair_destroy(ls_csr_transpose_pair_t* pair);

/**
 * Preconditioned Conjugate Gradient (`PCG`; Hestenes & Stiefel 1952, Saad 2003) for symmetric
 * positive definite (SPD) sparse systems `A x = b`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD CSR matrix `A`.
 * @param precond    Optional SPD preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with the solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_pcg_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Matrix-free Preconditioned Conjugate Gradient (`PCG`; Saad 2003) for SPD linear operators
 * supplied as a C callback `y ← A x`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim        Operator dimension `n`.
 * @param apply_fn   Callback applying SPD operator `y ← A x`.
 * @param user_data  Opaque pointer passed to `apply_fn`.
 * @param precond    Optional SPD preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `dim`.
 * @param x          Initial guess on entry, overwritten with the solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_pcg_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Preconditioned Conjugate Gradient on the Normal Equations (`CGNR`; Saad 2003) solving
 * damped linear least-squares `(Aᵀ A + diag(d)²) x = Aᵀ b` without explicitly forming `Aᵀ A`.
 *
 * @param ctx          GPU execution context.
 * @param pair         CSR transpose pair holding `A` (`m × n`) and `Aᵀ` (`n × m`).
 * @param diag_damping Optional Tikhonov / Levenberg-Marquardt damping vector `d` of length `n` (`NULL` for undamped `Aᵀ A x = Aᵀ b`).
 * @param precond      Optional SPD preconditioner of dimension `n` (`NULL` uses identity).
 * @param b            Right-hand side vector of length `m`.
 * @param x            Initial guess of length `n` on entry, overwritten with solution on exit.
 * @param config       Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report   Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cgnr_solve(
    const ls_context_t*            ctx,
    const ls_csr_transpose_pair_t* pair,
    const ls_vec_t*                diag_damping,
    const ls_precond_t*            precond,
    const ls_vec_t*                b,
    ls_vec_t*                      x,
    const ls_iterative_config_t*   config,
    ls_solve_report_t*             out_report
);

/**
 * Matrix-free `CGNR` solving `(Aᵀ A + diag(d)²) x = Aᵀ b` via user-supplied forward (`A x`)
 * and adjoint (`Aᵀ y`) callbacks.
 *
 * @param ctx          GPU execution context.
 * @param dtype        Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param nrows        Row dimension `m` of operator `A`.
 * @param ncols        Column dimension `n` of operator `A`.
 * @param apply_fn     Forward callback `y ← A x` (`ℝⁿ → ℝᵐ`).
 * @param apply_t_fn   Adjoint callback `x ← Aᵀ y` (`ℝᵐ → ℝⁿ`).
 * @param user_data    Opaque pointer passed to both callbacks.
 * @param diag_damping Optional damping vector `d` of length `ncols` (`NULL` for undamped).
 * @param precond      Optional SPD preconditioner of dimension `ncols` (`NULL` uses identity).
 * @param b            Right-hand side vector of length `nrows`.
 * @param x            Initial guess of length `ncols` on entry, overwritten with solution on exit.
 * @param config       Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report   Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cgnr_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       nrows,
    size_t                       ncols,
    ls_apply_fn                  apply_fn,
    ls_apply_fn                  apply_t_fn,
    void*                        user_data,
    const ls_vec_t*              diag_damping,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Right-preconditioned Bi-Conjugate Gradient Stabilized (`BiCGSTAB`; van der Vorst 1992) for
 * general non-symmetric sparse linear systems `A x = b` with `O(1)` memory overhead per step.
 *
 * @param ctx        GPU execution context.
 * @param a          Square non-symmetric CSR matrix `A`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bicgstab_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Matrix-free right-preconditioned `BiCGSTAB` (van der Vorst 1992) for general non-symmetric
 * linear operators supplied as a callback `y ← A x`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim        Operator dimension `n`.
 * @param apply_fn   Callback applying `y ← A x`.
 * @param user_data  Opaque pointer passed to `apply_fn`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `dim`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bicgstab_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Restarted right-preconditioned Generalized Minimal Residual (`GMRES(m)`; Saad & Schultz 1986)
 * for general non-symmetric sparse linear systems `A x = b`, minimizing `‖b − A x‖₂` over the
 * Krylov subspace at every step.
 *
 * @param ctx        GPU execution context.
 * @param a          Square CSR matrix `A`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional GMRES config (`NULL` uses ::ls_gmres_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gmres_solve(
    const ls_context_t*      ctx,
    const ls_csr_t*          a,
    const ls_precond_t*      precond,
    const ls_vec_t*          b,
    ls_vec_t*                x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*       out_report
);

/**
 * Matrix-free restarted right-preconditioned `GMRES(m)` (Saad & Schultz 1986) for general
 * non-symmetric operators supplied as a callback `y ← A x`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim        Operator dimension `n`.
 * @param apply_fn   Callback applying `y ← A x`.
 * @param user_data  Opaque pointer passed to `apply_fn`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `dim`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional GMRES config (`NULL` uses ::ls_gmres_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gmres_solve_callback(
    const ls_context_t*      ctx,
    ls_dtype_t               dtype,
    size_t                   dim,
    ls_apply_fn              apply_fn,
    void*                    user_data,
    const ls_precond_t*      precond,
    const ls_vec_t*          b,
    ls_vec_t*                x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*       out_report
);

/**
 * Preconditioned Minimal Residual (`MINRES`; Paige & Saunders 1975) for symmetric indefinite
 * sparse linear systems `A x = b` (e.g., Stokes/Navier-Stokes saddle points, KKT systems).
 * Requires a symmetric positive definite (SPD) preconditioner `M`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square symmetric (possibly indefinite) CSR matrix `A`.
 * @param precond    Optional SPD preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_minres_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/**
 * Matrix-free Preconditioned `MINRES` (Paige & Saunders 1975) for symmetric indefinite linear
 * operators supplied as a callback `y ← A x`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim        Operator dimension `n`.
 * @param apply_fn   Callback applying symmetric operator `y ← A x`.
 * @param user_data  Opaque pointer passed to `apply_fn`.
 * @param precond    Optional SPD preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `dim`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_minres_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

/* ============================================================================
 * Additional Enums, Opaque Handles & POD Structs
 * ============================================================================ */

/**
 * Algebraic Multigrid (AMG) coarsening and prolongation construction method.
 */
typedef int32_t ls_amg_method_t;
/** Smoothed Aggregation AMG (SA-AMG; Vaněk, Mandel & Brezina 1996) — default for elliptic SPD PDEs. */
#define LS_AMG_SMOOTHED_AGGREGATION ((ls_amg_method_t)0)
/** Classical Ruge-Stüben AMG (Ruge & Stüben 1987) with C/F splitting and direct interpolation. */
#define LS_AMG_CLASSICAL            ((ls_amg_method_t)1)

/**
 * Multigrid cycle schedule controlling coarse-grid recursion per preconditioner application.
 */
typedef int32_t ls_amg_cycle_t;
/** Standard V-cycle (one recursive visit per coarse level; lowest cost per application). */
#define LS_AMG_CYCLE_V              ((ls_amg_cycle_t)0)
/** W-cycle (two recursive visits per coarse level; stronger convergence on anisotropic/hard problems). */
#define LS_AMG_CYCLE_W              ((ls_amg_cycle_t)1)
/** K-cycle (Notay & Vassilevski 2008; Krylov-accelerated nonlinear coarse-level recursion; pair with FCG/FGMRES). */
#define LS_AMG_CYCLE_K              ((ls_amg_cycle_t)2)

/**
 * Spectral target region for sparse symmetric eigensolvers (`LOBPCG`, `Lanczos`).
 */
typedef int32_t ls_eigen_target_t;
/** Compute the `k` algebraically smallest eigenvalues (`λ_min`). */
#define LS_EIG_SMALLEST_ALGEBRAIC   ((ls_eigen_target_t)0)
/** Compute the `k` algebraically largest eigenvalues (`λ_max`). */
#define LS_EIG_LARGEST_ALGEBRAIC    ((ls_eigen_target_t)1)
/** Compute the `k` eigenvalues of largest absolute magnitude (`|λ|`). */
#define LS_EIG_LARGEST_MAGNITUDE    ((ls_eigen_target_t)2)
/** Compute the `k` eigenvalues of smallest absolute magnitude (`|λ|`). */
#define LS_EIG_SMALLEST_MAGNITUDE   ((ls_eigen_target_t)3)

/**
 * Spectral target region for sparse non-symmetric eigensolvers (`Arnoldi`).
 */
typedef int32_t ls_nonsym_eigen_target_t;
/** Compute the `k` eigenvalues with largest modulus `|λ|`. */
#define LS_NSEIG_LARGEST_MAGNITUDE  ((ls_nonsym_eigen_target_t)0)
/** Compute the `k` eigenvalues with smallest modulus `|λ|`. */
#define LS_NSEIG_SMALLEST_MAGNITUDE ((ls_nonsym_eigen_target_t)1)
/** Compute the `k` eigenvalues with largest real part `Re(λ)` (stability/bifurcation analysis). */
#define LS_NSEIG_LARGEST_REAL       ((ls_nonsym_eigen_target_t)2)
/** Compute the `k` eigenvalues with smallest real part `Re(λ)`. */
#define LS_NSEIG_SMALLEST_REAL      ((ls_nonsym_eigen_target_t)3)
/** Compute the `k` eigenvalues with largest imaginary magnitude `|Im(λ)|` (oscillatory modes). */
#define LS_NSEIG_LARGEST_IMAG       ((ls_nonsym_eigen_target_t)4)

/**
 * Row/column diagonal equilibration scaling algorithm (`D_r A D_c`).
 */
typedef int32_t ls_equil_method_t;
/** No equilibration (`D_r = I`, `D_c = I`). */
#define LS_EQUIL_NONE               ((ls_equil_method_t)0)
/** Ruiz infinity-norm equilibration (Ruiz 2001): drives row and column `ℓ_∞` norms to `1`. */
#define LS_EQUIL_RUIZ_INF           ((ls_equil_method_t)1)
/** Ruiz Euclidean (`ℓ₂`) equilibration: drives row and column `ℓ₂` norms to `1`. */
#define LS_EQUIL_RUIZ_L2            ((ls_equil_method_t)2)
/** Sinkhorn-Knopp `ℓ₁` equilibration (Knight 2008): drives row and column `ℓ₁` norms to `1`. */
#define LS_EQUIL_SINKHORN_L1        ((ls_equil_method_t)3)
/** MC64 maximum-product scaling & bipartite matching (Duff & Koster 2001): places unit-modulus entries on the diagonal with `|A_ij| ≤ 1`. */
#define LS_EQUIL_MC64               ((ls_equil_method_t)4)

/**
 * Computation mode for real Schur decomposition (`GEES`).
 */
typedef int32_t ls_schur_job_t;
/** Compute the quasi-upper-triangular Schur form `T` and eigenvalues only. */
#define LS_SCHUR_ONLY               ((ls_schur_job_t)0)
/** Compute both `T` and the orthogonal Schur vector matrix `Q` (`A = Q T Qᵀ`). */
#define LS_SCHUR_AND_VECTORS        ((ls_schur_job_t)1)

/**
 * Eigenvector computation selector for non-symmetric dense eigensolver (`GEEV`).
 */
typedef int32_t ls_geev_job_t;
/** Do not compute the corresponding left or right eigenvector matrix. */
#define LS_GEEV_NONE                ((ls_geev_job_t)0)
/** Compute the corresponding left (`V_L`) or right (`V_R`) eigenvector matrix. */
#define LS_GEEV_COMPUTE             ((ls_geev_job_t)1)

/**
 * Sign selector for rank-1 Cholesky update or downdate (`A ± x xᵀ`).
 */
typedef int32_t ls_update_sign_t;
/** Rank-1 update: `A' = A + x xᵀ`. */
#define LS_UPDATE_ADD               ((ls_update_sign_t)0)
/** Rank-1 downdate: `A' = A − x xᵀ` (fails with `LS_ERR_NOT_POSITIVE_DEFINITE` if non-SPD). */
#define LS_UPDATE_SUB               ((ls_update_sign_t)1)

/**
 * Complex matrix transposition / Hermitian adjoint operation `op(A)`.
 */
typedef int32_t ls_complex_op_t;
/** Non-transposed: `op(A) = A`. */
#define LS_COMPLEX_NO_TRANS         ((ls_complex_op_t)0)
/** Transpose without conjugation: `op(A) = Aᵀ`. */
#define LS_COMPLEX_TRANS            ((ls_complex_op_t)1)
/** Conjugate transpose (Hermitian adjoint): `op(A) = Aᴴ = Āᵀ`. */
#define LS_COMPLEX_CONJ_TRANS       ((ls_complex_op_t)2)

/**
 * Symmetry convention for complex sparse `L D Lᴴ` / `L D Lᵀ` factorization.
 */
typedef int32_t ls_complex_symmetry_t;
/** Hermitian indefinite (`A = Aᴴ`, factorized as `P A Pᵀ = L D Lᴴ` with real inertia). */
#define LS_COMPLEX_HERMITIAN        ((ls_complex_symmetry_t)0)
/** Complex-symmetric non-Hermitian (`A = Aᵀ`, factorized as `P A Pᵀ = L D Lᵀ`, e.g., Helmholtz/RF electromagnetics). */
#define LS_COMPLEX_SYMMETRIC        ((ls_complex_symmetry_t)1)

/**
 * Native GPU buffer handle kind exported by zero-copy interop views.
 */
typedef int32_t ls_gpu_memory_kind_t;
/** Raw CUDA device pointer (`CUdeviceptr` cast to `uint64_t`). */
#define LS_GPU_MEM_CUDA_PTR         ((ls_gpu_memory_kind_t)0)
/** WebGPU (`wgpu::Buffer`) native handle. */
#define LS_GPU_MEM_WGPU_BUFFER      ((ls_gpu_memory_kind_t)1)
/** Vulkan (`VkBuffer`) native handle. */
#define LS_GPU_MEM_VULKAN_BUFFER    ((ls_gpu_memory_kind_t)2)

/**
 * Double-precision complex scalar `z = re + i · im` passed by value across the C ABI.
 */
typedef struct ls_complex64 {
    /** Real part `Re(z)`. */
    double re;
    /** Imaginary part `Im(z)`. */
    double im;
} ls_complex64_t;

/**
 * Opaque Block Sparse Row (BSR) real matrix on GPU with uniform `b × b` dense blocks,
 * maximizing register reuse in vector PDEs (elasticity, CFD, structural FEA).
 * Free with ::ls_bsr_destroy().
 */
typedef struct ls_bsr                     ls_bsr_t;

/**
 * Opaque dense symmetric indefinite Bunch-Kaufman `L D Lᵀ` factorization (`P A Pᵀ = L D Lᵀ`)
 * on GPU with exact inertia reporting. Free with ::ls_dense_ldlt_destroy().
 */
typedef struct ls_dense_ldlt              ls_dense_ldlt_t;

/**
 * Opaque 1D dense complex vector (`c32` or `c64` backed by split or interleaved GPU storage).
 * Free with ::ls_complex_vec_destroy().
 */
typedef struct ls_complex_vec             ls_complex_vec_t;

/**
 * Opaque 2D dense column-major complex matrix (`c32` or `c64`) in GPU memory.
 * Free with ::ls_complex_dense_destroy().
 */
typedef struct ls_complex_dense           ls_complex_dense_t;

/**
 * Opaque 0-based 32-bit CSR complex sparse matrix (`c32` or `c64`) in GPU memory.
 * Free with ::ls_complex_csr_destroy().
 */
typedef struct ls_complex_csr             ls_complex_csr_t;

/**
 * Opaque GPU supernodal sparse Hermitian positive definite Cholesky solver (`P A Pᵀ = L Lᴴ`).
 * Free with ::ls_complex_sparse_cholesky_destroy().
 */
typedef struct ls_complex_sparse_cholesky ls_complex_sparse_cholesky_t;

/**
 * Opaque GPU supernodal complex sparse `L D Lᴴ` (Hermitian) or `L D Lᵀ` (complex-symmetric)
 * direct solver for wave, acoustic, and electromagnetic systems.
 * Free with ::ls_complex_sparse_ldlt_destroy().
 */
typedef struct ls_complex_sparse_ldlt     ls_complex_sparse_ldlt_t;

/**
 * Opaque GPU supernodal complex sparse LU solver (`P A Q = L U`) for general non-Hermitian
 * complex sparse linear systems. Free with ::ls_complex_sparse_lu_destroy().
 */
typedef struct ls_complex_sparse_lu       ls_complex_sparse_lu_t;

/**
 * Opaque GPU multifrontal complex sparse QR solver (`A P = Q R`) for overdetermined complex
 * least-squares systems (`min_x ‖A x − b‖₂`). Free with ::ls_complex_sparse_qr_destroy().
 */
typedef struct ls_complex_sparse_qr       ls_complex_sparse_qr_t;

/**
 * Opaque complex preconditioner handle (`z ← M⁻¹ r`) supporting Identity, Jacobi, IC(0), and
 * ILU(0) for complex Krylov solvers (`ZPCG`, `ZBiCGSTAB`, `ZMINRES`, `ZCOCG`, `ZGMRES`).
 * Free with ::ls_complex_precond_destroy().
 */
typedef struct ls_complex_precond         ls_complex_precond_t;

/**
 * Opaque 64-bit-indexed (`int64_t`) CSR real sparse matrix on GPU supporting graphs and meshes
 * exceeding `2³¹ − 1` non-zeros or rows/columns. Free with ::ls_csr64_destroy().
 */
typedef struct ls_csr64                   ls_csr64_t;

/**
 * Opaque level-schedule symbolic analysis handle for 64-bit-indexed sparse triangular solves
 * (`ls_csr64_sptrsv`). Free with ::ls_tri_analysis64_destroy().
 */
typedef struct ls_tri_analysis64          ls_tri_analysis64_t;

/**
 * Opaque 64-bit-indexed GPU supernodal sparse Cholesky solver (`P A Pᵀ = L Lᵀ`).
 * Free with ::ls_sparse_cholesky64_destroy().
 */
typedef struct ls_sparse_cholesky64       ls_sparse_cholesky64_t;

/**
 * Opaque 64-bit-indexed GPU supernodal sparse symmetric indefinite `L D Lᵀ` solver.
 * Free with ::ls_sparse_ldlt64_destroy().
 */
typedef struct ls_sparse_ldlt64           ls_sparse_ldlt64_t;

/**
 * Opaque 64-bit-indexed GPU supernodal sparse non-symmetric LU solver (`P A Q = L U`).
 * Free with ::ls_sparse_lu64_destroy().
 */
typedef struct ls_sparse_lu64             ls_sparse_lu64_t;

/**
 * Opaque 64-bit-indexed GPU multifrontal sparse QR solver (`A P = Q R`).
 * Free with ::ls_sparse_qr64_destroy().
 */
typedef struct ls_sparse_qr64             ls_sparse_qr64_t;

/**
 * Opaque lifetime guard keeping an exported raw GPU buffer handle valid for zero-copy
 * interoperability with external CUDA/Vulkan/WebGPU kernels (e.g., DLPack, PyTorch, JAX).
 * Free with ::ls_gpu_buf_view_destroy().
 */
typedef struct ls_gpu_buf_view            ls_gpu_buf_view_t;

/**
 * Opaque sparse 1D vector on GPU storing `(indices, values)` pairs for gather, scatter,
 * sparse-dense inner product (`SpVV`), `AXPBY`, and Givens rotations.
 * Free with ::ls_sparse_vec_destroy().
 */
typedef struct ls_sparse_vec              ls_sparse_vec_t;

/**
 * Opaque Compressed Sparse Column (CSC) real matrix on GPU with 0-based 32-bit indices.
 * Free with ::ls_csc_destroy().
 */
typedef struct ls_csc                     ls_csc_t;

/**
 * Opaque Coordinate (COO) triplet real sparse matrix on GPU with 0-based 32-bit indices.
 * Free with ::ls_coo_destroy().
 */
typedef struct ls_coo                     ls_coo_t;

/**
 * Opaque Compressed Sparse Column (CSC) complex sparse matrix on GPU.
 * Free with ::ls_complex_csc_destroy().
 */
typedef struct ls_complex_csc             ls_complex_csc_t;

/**
 * Opaque Block Sparse Row (BSR) complex sparse matrix on GPU with uniform `b × b` dense blocks.
 * Free with ::ls_complex_bsr_destroy().
 */
typedef struct ls_complex_bsr             ls_complex_bsr_t;

/**
 * Opaque 64-bit-indexed (`int64_t`) CSR complex sparse matrix on GPU.
 * Free with ::ls_complex_csr64_destroy().
 */
typedef struct ls_complex_csr64           ls_complex_csr64_t;

/**
 * Opaque GPU sparse Schur-complement solver partitioning `A` into interior (`I`) and interface
 * (`S`) unknowns to form `S_comp = A_SS − A_SI A_II⁻¹ A_IS` for substructuring, bundle
 * adjustment, and domain decomposition. Free with ::ls_sparse_schur_destroy().
 */
typedef struct ls_sparse_schur            ls_sparse_schur_t;

/**
 * Opaque batched sparse Cholesky solver factorizing and solving a uniform-pattern batch of
 * SPD CSR matrices simultaneously on GPU (e.g., stochastic FEM, ensemble MPC).
 * Free with ::ls_batched_sparse_cholesky_destroy().
 */
typedef struct ls_batched_sparse_cholesky ls_batched_sparse_cholesky_t;

/**
 * Opaque batched sparse symmetric indefinite `L D Lᵀ` solver for uniform-pattern batches of
 * symmetric indefinite CSR matrices. Free with ::ls_batched_sparse_ldlt_destroy().
 */
typedef struct ls_batched_sparse_ldlt     ls_batched_sparse_ldlt_t;

/**
 * Opaque batched sparse non-symmetric LU solver for uniform-pattern batches of general CSR
 * matrices. Free with ::ls_batched_sparse_lu_destroy().
 */
typedef struct ls_batched_sparse_lu       ls_batched_sparse_lu_t;

/**
 * Opaque hybrid host/device out-of-core supernodal sparse Cholesky solver capable of
 * factorizing matrices whose factors exceed GPU VRAM by staging slabs between host and device.
 * Free with ::ls_hybrid_sparse_cholesky_destroy().
 */
typedef struct ls_hybrid_sparse_cholesky  ls_hybrid_sparse_cholesky_t;

/**
 * Opaque Sliced ELLPACK (`SELL-C-σ`; Kreutzer et al. 2014) sparse matrix on GPU delivering
 * coalesced, low-padding SpMV/SpMM on irregular meshes and graphs.
 * Free with ::ls_sellcs_destroy().
 */
typedef struct ls_sellcs                  ls_sellcs_t;

/**
 * Opaque Blocked-ELL sparse matrix on GPU storing uniform `b × b` dense blocks per padded
 * ELL row for high-throughput SpMV/SpMM and Tensor Core workloads.
 * Free with ::ls_blocked_ell_destroy().
 */
typedef struct ls_blocked_ell             ls_blocked_ell_t;

/**
 * Opaque GPU Anderson Acceleration (Type-II AA; Walker & Ni 2011) handle accelerating fixed-point
 * iterations `x_{k+1} = G(x_k)` via windowed least-squares mixing with condition-number
 * safeguarding. Free with ::ls_anderson_destroy().
 */
typedef struct ls_anderson                ls_anderson_t;

/**
 * Opaque GPU OSQP-style ADMM quadratic programming solver (Stellato et al. 2020) solving
 * `min ½ xᵀ P x + qᵀ x` subject to `l ≤ A x ≤ u` with cached KKT factorization, Ruiz
 * equilibration, adaptive `ρ`, warm-starting, and active-set polishing.
 * Free with ::ls_admm_qp_destroy().
 */
typedef struct ls_admm_qp                 ls_admm_qp_t;

/**
 * Configuration parameters for Algebraic Multigrid (`AMG`) preconditioner construction
 * (Vaněk, Mandel & Brezina 1996; Ruge & Stüben 1987). Initialize with ::ls_amg_config_default().
 */
typedef struct ls_amg_config {
    /** Coarsening/prolongation method (`LS_AMG_SMOOTHED_AGGREGATION` or `LS_AMG_CLASSICAL`). */
    ls_amg_method_t method;
    /** Multigrid cycle type (`LS_AMG_CYCLE_V`, `LS_AMG_CYCLE_W`, or `LS_AMG_CYCLE_K`). */
    ls_amg_cycle_t  cycle;
    /** Number of pre-smoothing sweeps per multigrid level. */
    size_t          pre_sweeps;
    /** Number of post-smoothing sweeps per multigrid level. */
    size_t          post_sweeps;
    /** Strong-connection threshold `θ ∈ (0, 1)` used to filter weak off-diagonal couplings. */
    double          strength_threshold;
    /** Polynomial Chebyshev smoother degree (when `> 0`; `0` uses damped Jacobi smoothing). */
    size_t          chebyshev_degree;
} ls_amg_config_t;

/**
 * Configuration parameters for Flexible Conjugate Gradient (`FCG(m)`; Notay 2000), allowing
 * variable/nonlinear SPD preconditioners such as K-cycle AMG. Initialize with ::ls_fcg_config_default().
 */
typedef struct ls_fcg_config {
    /** Maximum number of FCG iterations. */
    size_t max_iters;
    /** Truncation window `m_max` of previous `A`-orthogonal search directions retained. */
    size_t truncation;
    /** Relative residual stopping tolerance. */
    double rtol;
    /** Absolute residual stopping tolerance. */
    double atol;
} ls_fcg_config_t;

/**
 * Configuration parameters for Induced Dimension Reduction (`IDR(s)`; Sonneveld & van Gijzen 2008)
 * for general non-symmetric linear systems. Initialize with ::ls_idrs_config_default().
 */
typedef struct ls_idrs_config {
    /** Maximum number of matrix-vector products / iterations. */
    size_t max_iters;
    /** Shadow subspace dimension `s ≥ 1` (typically `s = 4` or `s = 8`). */
    size_t s;
    /** Relative residual stopping tolerance. */
    double rtol;
    /** Absolute residual stopping tolerance. */
    double atol;
    /** Angle parameter `ω_angle ∈ [0, 1]` safeguarding the smoothing parameter `ω` against near-orthogonality (typically `0.7`). */
    double angle;
} ls_idrs_config_t;

/**
 * Configuration parameters for Locally Optimal Block Preconditioned Conjugate Gradient
 * (`LOBPCG`; Knyazev 2001) symmetric sparse eigensolver. Initialize with ::ls_lobpcg_config_default().
 */
typedef struct ls_lobpcg_config {
    /** Number of extreme eigenpairs `k` requested. */
    size_t            num_eigenvalues;
    /** Search block width (`≥ num_eigenvalues`; extra columns accelerate convergence for clustered spectra). */
    size_t            block_size;
    /** Spectral target (`LS_EIG_SMALLEST_ALGEBRAIC`, `LS_EIG_LARGEST_ALGEBRAIC`, etc.). */
    ls_eigen_target_t target;
    /** Relative eigenresidual convergence tolerance `‖A v − λ v‖₂ / (‖A‖ · ‖v‖₂)`. */
    double            tol;
    /** Maximum number of LOBPCG block iterations. */
    size_t            max_iter;
    /** Deterministic PRNG seed for initial trial subspace generation. */
    uint64_t          seed;
} ls_lobpcg_config_t;

/**
 * Configuration parameters for Thick-Restart Lanczos symmetric sparse eigensolver
 * (Wu & Simon 2000). Initialize with ::ls_lanczos_config_default().
 */
typedef struct ls_lanczos_config {
    /** Number of desired eigenpairs `k`. */
    size_t            num_eigenvalues;
    /** Spectral target region (::ls_eigen_target_t). */
    ls_eigen_target_t target;
    /** Krylov subspace dimension (`ncv > num_eigenvalues`; `0` chooses an automatic size). */
    size_t            ncv;
    /** Relative Ritz residual tolerance. */
    double            tol;
    /** Maximum number of thick-restart cycles. */
    size_t            max_restarts;
    /** Deterministic PRNG seed for the starting Lanczos vector. */
    uint64_t          seed;
} ls_lanczos_config_t;

/**
 * Configuration parameters for Implicitly Restarted / Krylov-Schur Arnoldi non-symmetric
 * sparse eigensolver (Stewart 2001, Lehoucq & Sorensen 1996). Initialize with ::ls_arnoldi_config_default().
 */
typedef struct ls_arnoldi_config {
    /** Number of desired complex eigenpairs `k`. */
    size_t                   num_eigenvalues;
    /** Spectral target region (::ls_nonsym_eigen_target_t). */
    ls_nonsym_eigen_target_t target;
    /** Krylov-Schur subspace dimension (`ncv > num_eigenvalues`; `0` chooses an automatic size). */
    size_t                   ncv;
    /** Relative Schur/Ritz residual tolerance. */
    double                   tol;
    /** Maximum number of Krylov-Schur restart cycles. */
    size_t                   max_restarts;
    /** Deterministic PRNG seed for the starting Arnoldi vector. */
    uint64_t                 seed;
} ls_arnoldi_config_t;

/**
 * Configuration parameters for Randomized Singular Value Decomposition (`rSVD`; Halko,
 * Martinsson & Tropp 2011). Initialize with ::ls_rsvd_config_default().
 */
typedef struct ls_rsvd_config {
    /** Target low-rank approximation rank `k`. */
    size_t   rank;
    /** Oversampling parameter `p` (sample matrix has `k + p` columns; typically `10`). */
    size_t   oversampling;
    /** Number of subspace power iterations `q` (improves accuracy for slowly decaying spectra). */
    size_t   power_iters;
    /** Deterministic PRNG seed for the random Gaussian test matrix `Ω`. */
    uint64_t seed;
} ls_rsvd_config_t;

/**
 * Configuration parameters for level-of-fill Incomplete LU `ILU(k)` and Incomplete Cholesky
 * `IC(k)` preconditioners (Saad 2003). Initialize with ::ls_iluk_config_default().
 */
typedef struct ls_iluk_config {
    /** Allowed symbolic fill level `k ≥ 0` (`0` reproduces zero-fill `ILU(0)` / `IC(0)`). */
    size_t        fill_level;
    /** Fill-reducing/bandwidth-minimizing ordering applied before factorization (e.g., `LS_ORDERING_RCM`). */
    ls_ordering_t ordering;
    /** Non-zero to compute numeric factors via asynchronous fixed-point sweeps (Chow & Patel 2015) instead of sequential level-scheduled factorization. */
    int           use_par_factor;
    /** Number of parallel fixed-point sweeps when `use_par_factor != 0`. */
    size_t        par_sweeps;
    /** Non-negative diagonal shift `σ ≥ 0` added to improve robustness on near-singular / indefinite matrices. */
    double        diag_shift;
} ls_iluk_config_t;

/**
 * Configuration parameters for dual-threshold Incomplete LU `ILUT(τ, p)` (Saad 1994).
 * Initialize with ::ls_ilut_config_default().
 */
typedef struct ls_ilut_config {
    /** Relative drop tolerance `τ`: entries smaller than `τ · ‖row_i‖` are discarded. */
    double            drop_tol;
    /** Maximum number of largest fill entries `p` kept per row in `L` and in `U`. */
    size_t            max_fill_per_row;
    /** Partial pivoting threshold `∈ [0, 1]` (non-zero enables column/row pivoting in `ILUTP`). */
    double            pivot_tol;
    /** Ordering applied prior to `ILUT` factorization. */
    ls_ordering_t     ordering;
    /** Pre-factorization equilibration scaling applied to `A` (::ls_equil_method_t). */
    ls_equil_method_t equilibration;
} ls_ilut_config_t;

/**
 * Configuration parameters for fine-grained parallel `ParILU(0)` / `ParIC(0)` preconditioners
 * (Chow & Patel 2015) with asynchronous GPU fixed-point factorization and Jacobi triangular sweeps.
 * Initialize with ::ls_par_ilu_config_default().
 */
typedef struct ls_par_ilu_config {
    /** Number of parallel fixed-point factorization sweeps on GPU. */
    size_t        sweeps;
    /** Number of damped/exact Jacobi triangular-solve sweeps per preconditioner apply (`0` uses exact level-scheduled SpTRSV). */
    size_t        jacobi_apply_sweeps;
    /** Non-negative diagonal shift `σ ≥ 0` for stability on weakly diagonally dominant systems. */
    double        diag_shift;
    /** Ordering applied prior to symbolic pattern extraction. */
    ls_ordering_t ordering;
} ls_par_ilu_config_t;

/**
 * Configuration parameters for Sparse Approximate Inverse (`SPAI`; Grote & Huckle 1997)
 * minimizing `‖A M − I‖_F` over a prescribed sparsity pattern (`M` applied via pure SpMV).
 * Initialize with ::ls_spai_config_default().
 */
typedef struct ls_spai_config {
    /** Matrix power `p ≥ 1` whose sparsity pattern (`pattern(Aᵖ)`) defines allowed non-zeros of `M`. */
    size_t power_of_a;
    /** Tikhonov regularization `λ ≥ 0` added to each local column least-squares normal system. */
    double regularization;
} ls_spai_config_t;

/**
 * Configuration parameters for Factorized Sparse Approximate Inverse (`AINV` / `SAINV`;
 * Benzi, Meyer & Tůma 1996), constructing `A⁻¹ ≈ Z D⁻¹ Wᵀ` via `A`-biconjugation.
 * Initialize with ::ls_ainv_config_default().
 */
typedef struct ls_ainv_config {
    /** Drop tolerance `τ` for pruning small entries in the inverse factors `Z` and `W`. */
    double        drop_tol;
    /** Maximum number of non-zeros retained per column of `Z` / `W`. */
    size_t        max_nnz_per_col;
    /** Non-zero to use symmetric SPD `SAINV` (`Z D⁻¹ Zᵀ`); `0` for general non-symmetric `AINV`. */
    int           symmetric;
    /** Reordering strategy applied before biconjugation. */
    ls_ordering_t ordering;
} ls_ainv_config_t;

/**
 * Configuration parameters for matrix equilibration via ::ls_equilibrate_csr().
 * Initialize with ::ls_equilibration_config_default().
 */
typedef struct ls_equilibration_config {
    /** Equilibration algorithm (`LS_EQUIL_RUIZ_INF`, `LS_EQUIL_RUIZ_L2`, `LS_EQUIL_SINKHORN_L1`, `LS_EQUIL_MC64`). */
    ls_equil_method_t method;
    /** Maximum number of iterative scaling sweeps. */
    size_t            max_iters;
    /** Convergence tolerance on deviation of row/column norms from unity. */
    double            tol;
    /** Non-zero to enforce symmetric scaling `D_r = D_c` (preserves symmetry of `D A D`). */
    int               symmetric;
} ls_equilibration_config_t;

/**
 * Configuration parameters for coupled Denman-Beavers / Newton matrix square root (`A^{1/2}`
 * and `A^{-1/2}`; Higham 2008). Initialize with ::ls_sqrtm_config_default().
 */
typedef struct ls_sqrtm_config {
    /** Maximum number of Denman-Beavers / Newton iterations. */
    size_t max_iters;
    /** Relative residual tolerance `‖X² − A‖_F / ‖A‖_F`. */
    double tol;
    /** Non-zero to enable determinantal scaling accelerating convergence on ill-conditioned spectra. */
    int    determinantal_scaling;
} ls_sqrtm_config_t;

/**
 * Configuration parameters for QDWH / Newton-Schulz polar decomposition (`A = U H`;
 * Nakatsukasa, Bai & Gygi 2010). Initialize with ::ls_polar_config_default().
 */
typedef struct ls_polar_config {
    /** Maximum number of QDWH iterations (typically converges in `≤ 6` steps even for `κ = 10¹⁶`). */
    size_t max_iters;
    /** Convergence tolerance on orthogonality `‖Uᵀ U − I‖_F` and iterate change. */
    double tol;
    /** Optional lower bound estimate on the smallest singular value `σ_min(A) / σ_max(A)` (`≤ 0.0` estimates automatically). */
    double initial_lower_bound;
} ls_polar_config_t;

/**
 * Configuration parameters for Krylov matrix exponential action `w = exp(t A) v`
 * (Sidje 1998 Expokit / Saad 1992). Initialize with ::ls_expmv_config_default().
 */
typedef struct ls_expmv_config {
    /** Arnoldi/Lanczos Krylov subspace dimension `m` per substep. */
    size_t krylov_dim;
    /** Local/global error tolerance controlling adaptive time-stepping. */
    double tol;
    /** Maximum number of adaptive time substeps permitted. */
    size_t max_substeps;
    /** Optional upper bound on `‖A‖` (`≤ 0.0` estimates automatically). */
    double norm_hint;
} ls_expmv_config_t;

/**
 * Convergence and cost diagnostics returned by ::ls_expmv_csr(), ::ls_expmv_symmetric_csr(),
 * and ::ls_zexpmv_csr().
 */
typedef struct ls_expmv_report {
    /** Number of adaptive time substeps taken to reach `t`. */
    size_t substeps;
    /** Total number of sparse matrix-vector products performed. */
    size_t matvecs;
    /** Estimated global approximation error. */
    double error_estimate;
    /** Non-zero (`1`) if `t` was reached within tolerance; `0` otherwise. */
    int    converged;
} ls_expmv_report_t;

/**
 * Raw GPU memory descriptor returned by zero-copy export functions (`ls_*_export_gpu_buf`).
 */
typedef struct ls_gpu_buffer_desc {
    /** Backend handle type (`LS_GPU_MEM_CUDA_PTR`, `LS_GPU_MEM_WGPU_BUFFER`, or `LS_GPU_MEM_VULKAN_BUFFER`). */
    ls_gpu_memory_kind_t kind;
    /** Zero-based GPU device ordinal owning the memory. */
    int32_t              device_id;
    /** Raw backend buffer handle or `CUdeviceptr` cast to `uint64_t`. */
    uint64_t             handle;
    /** Byte offset from the base of `handle` to the first element. */
    uint64_t             offset_bytes;
    /** Extent of the exported buffer slice in bytes. */
    uint64_t             size_bytes;
} ls_gpu_buffer_desc_t;

/**
 * Algorithm selector for Continuous-Time Algebraic Riccati Equation (`CARE`) solver ::ls_care().
 */
typedef int32_t ls_care_method_t;
/** Automatically pick between Hamiltonian Schur and matrix sign-function iteration based on dimension. */
#define LS_CARE_AUTO          ((ls_care_method_t)0)
/** Ordered real Schur decomposition of the `2n × 2n` Hamiltonian pencil (Laub 1979). */
#define LS_CARE_SCHUR         ((ls_care_method_t)1)
/** Matrix sign-function iteration (Roberts 1980; Benner & Byers 2006) — GPU GEMM/LU dominant. */
#define LS_CARE_SIGN_FUNCTION ((ls_care_method_t)2)

/**
 * Configuration parameters for Continuous (`CARE`) and Discrete (`DARE`) Algebraic Riccati
 * Equation solvers (Laub 1979, Benner & Byers 2006). Initialize with ::ls_riccati_config_default().
 */
typedef struct ls_riccati_config {
    /** Algorithm used by ::ls_care() (ignored by ::ls_dare()). */
    ls_care_method_t care_method;
    /** Stopping tolerance on relative Riccati residual norm. */
    double           tol;
    /** Maximum number of sign-function / doubling iterations. */
    size_t           max_iters;
    /** Number of Kleinman-Newton polishing steps applied after the initial solve (`0` disables). */
    size_t           newton_polish_steps;
} ls_riccati_config_t;

/**
 * Convergence diagnostics returned by ::ls_care() and ::ls_dare().
 */
typedef struct ls_riccati_report {
    /** Relative residual norm of the algebraic Riccati equation at the computed solution `X`. */
    double residual_norm;
    /** Number of main iterations performed. */
    size_t iterations;
    /** Non-zero (`1`) if residual tolerance was satisfied; `0` otherwise. */
    int    converged;
} ls_riccati_report_t;

/**
 * Configuration parameters for inverse scaling-and-squaring matrix logarithm (`log(A)`) and
 * fractional matrix power (`Aᵖ`; Al-Mohy & Higham 2012, Higham 2008). Initialize with ::ls_logm_config_default().
 */
typedef struct ls_logm_config {
    /** Maximum number of repeated square-root steps taken to bring `A` close to `I`. */
    size_t max_sqrt_steps;
    /** Threshold `θ` controlling when `‖A^{1/2ˢ} − I‖` is small enough for Padé approximation (`≤ 0.0` uses optimal Padé threshold). */
    double theta;
    /** Convergence tolerance passed to the inner Denman-Beavers square-root iteration. */
    double sqrt_tol;
    /** Maximum iterations for each inner matrix square root. */
    size_t sqrt_max_iters;
} ls_logm_config_t;

/**
 * Configuration parameters for Extended Krylov Subspace Method (`EKSM`; Simoncini 2007)
 * low-rank sparse Lyapunov and Sylvester solvers. Initialize with ::ls_eksm_config_default().
 */
typedef struct ls_eksm_config {
    /** Relative Lyapunov/Sylvester residual tolerance. */
    double        tol;
    /** Maximum number of extended Krylov iterations (each step adds `A` and `A⁻¹` blocks). */
    size_t        max_iters;
    /** SVD truncation tolerance for compressing the low-rank solution factor `Z` (`X ≈ Z Zᵀ`). */
    double        trunc_tol;
    /** Hard cap on the number of columns (rank) retained in the compressed solution factor (`0` = uncapped). */
    size_t        max_rank;
    /** Non-zero when `A` is symmetric negative definite (uses sparse Cholesky on `-A` instead of sparse LU). */
    int           symmetric_negative_definite;
    /** Fill-reducing ordering for the sparse direct factorization of `A`. */
    ls_ordering_t ordering;
} ls_eksm_config_t;

/**
 * Configuration parameters for Low-Rank Cholesky-Factor Alternating Direction Implicit
 * (`LR-CF-ADI`; Penzl 2000, Benner et al. 2013) sparse Lyapunov solver. Initialize with ::ls_adi_config_default().
 */
typedef struct ls_adi_config {
    /** Relative Lyapunov residual tolerance. */
    double        tol;
    /** Maximum number of ADI shift iterations. */
    size_t        max_iters;
    /** Number of Wachspress / Ritz ADI shifts generated automatically when caller passes `shifts == NULL`. */
    size_t        num_auto_shifts;
    /** Column compression truncation tolerance for low-rank factor `Z`. */
    double        trunc_tol;
    /** Hard cap on columns retained in `Z` (`0` = uncapped). */
    size_t        max_rank;
    /** Non-zero when `A` is symmetric negative definite (uses sparse Cholesky on `-A + p I`). */
    int           symmetric_negative_definite;
    /** Fill-reducing ordering for the shifted sparse solves `(A + p_k I)⁻¹`. */
    ls_ordering_t ordering;
} ls_adi_config_t;

/**
 * Convergence and compression diagnostics returned by low-rank Lyapunov and Sylvester solvers
 * (`ls_lyap_low_rank_eksm`, `ls_lyap_low_rank_adi`, `ls_sylvester_low_rank_eksm`).
 */
typedef struct ls_low_rank_report {
    /** Final relative residual norm `‖A X + X Aᵀ + B Bᵀ‖_F / ‖B Bᵀ‖_F` (or Sylvester analog). */
    double residual_norm;
    /** Number of EKSM / ADI iterations executed. */
    size_t iterations;
    /** Numerical rank (column count) of the returned low-rank factor. */
    size_t rank;
    /** Non-zero (`1`) if stopping tolerance was satisfied; `0` otherwise. */
    int    converged;
} ls_low_rank_report_t;

/**
 * Return default configuration parameters for ::ls_amg_config_t.
 *
 * @return Default AMG preconditioner configuration.
 */
LS_API ls_amg_config_t           ls_amg_config_default(void);

/**
 * Return default configuration parameters for ::ls_fcg_config_t.
 *
 * @return Default Flexible CG configuration.
 */
LS_API ls_fcg_config_t           ls_fcg_config_default(void);

/**
 * Return default configuration parameters for ::ls_idrs_config_t.
 *
 * @return Default IDR(s) solver configuration.
 */
LS_API ls_idrs_config_t          ls_idrs_config_default(void);

/**
 * Return default configuration parameters for ::ls_lobpcg_config_t targeting `num_eigenvalues` eigenpairs.
 *
 * @param num_eigenvalues Number of desired eigenpairs `k`.
 * @return Default LOBPCG configuration.
 */
LS_API ls_lobpcg_config_t        ls_lobpcg_config_default(size_t num_eigenvalues);

/**
 * Return default configuration parameters for ::ls_lanczos_config_t targeting `num_eigenvalues` eigenpairs.
 *
 * @param num_eigenvalues Number of desired eigenpairs `k`.
 * @return Default Thick-Restart Lanczos configuration.
 */
LS_API ls_lanczos_config_t       ls_lanczos_config_default(size_t num_eigenvalues);

/**
 * Return default configuration parameters for ::ls_arnoldi_config_t targeting `num_eigenvalues` eigenpairs.
 *
 * @param num_eigenvalues Number of desired eigenpairs `k`.
 * @return Default Krylov-Schur Arnoldi configuration.
 */
LS_API ls_arnoldi_config_t       ls_arnoldi_config_default(size_t num_eigenvalues);

/**
 * Return default configuration parameters for ::ls_rsvd_config_t targeting rank `rank`.
 *
 * @param rank Target low-rank approximation rank `k`.
 * @return Default randomized SVD configuration.
 */
LS_API ls_rsvd_config_t          ls_rsvd_config_default(size_t rank);

/**
 * Return default configuration parameters for ::ls_iluk_config_t (`ILU(k)` / `IC(k)`).
 *
 * @return Default `ILU(k)` / `IC(k)` configuration.
 */
LS_API ls_iluk_config_t          ls_iluk_config_default(void);

/**
 * Return default configuration parameters for ::ls_ilut_config_t (`ILUT`).
 *
 * @return Default `ILUT` configuration.
 */
LS_API ls_ilut_config_t          ls_ilut_config_default(void);

/**
 * Return default configuration parameters for ::ls_par_ilu_config_t (`ParILU(0)` / `ParIC(0)`).
 *
 * @return Default parallel `ParILU(0)` / `ParIC(0)` configuration.
 */
LS_API ls_par_ilu_config_t       ls_par_ilu_config_default(void);

/**
 * Return default configuration parameters for ::ls_spai_config_t.
 *
 * @return Default SPAI preconditioner configuration.
 */
LS_API ls_spai_config_t          ls_spai_config_default(void);

/**
 * Return default configuration parameters for ::ls_ainv_config_t.
 *
 * @return Default AINV / SAINV preconditioner configuration.
 */
LS_API ls_ainv_config_t          ls_ainv_config_default(void);

/**
 * Return default configuration parameters for ::ls_equilibration_config_t.
 *
 * @return Default matrix equilibration configuration.
 */
LS_API ls_equilibration_config_t ls_equilibration_config_default(void);

/**
 * Return default configuration parameters for ::ls_sqrtm_config_t.
 *
 * @return Default matrix square-root configuration.
 */
LS_API ls_sqrtm_config_t         ls_sqrtm_config_default(void);

/**
 * Return default configuration parameters for ::ls_polar_config_t.
 *
 * @return Default QDWH polar decomposition configuration.
 */
LS_API ls_polar_config_t         ls_polar_config_default(void);

/**
 * Return default configuration parameters for ::ls_expmv_config_t.
 *
 * @return Default Krylov `expmv` configuration.
 */
LS_API ls_expmv_config_t         ls_expmv_config_default(void);

/**
 * Return default configuration parameters for ::ls_riccati_config_t.
 *
 * @return Default CARE / DARE Riccati solver configuration.
 */
LS_API ls_riccati_config_t       ls_riccati_config_default(void);

/**
 * Return default configuration parameters for ::ls_logm_config_t.
 *
 * @return Default matrix logarithm / fractional power configuration.
 */
LS_API ls_logm_config_t          ls_logm_config_default(void);

/**
 * Return default configuration parameters for ::ls_eksm_config_t.
 *
 * @return Default Extended Krylov Subspace Method configuration.
 */
LS_API ls_eksm_config_t          ls_eksm_config_default(void);

/**
 * Return default configuration parameters for ::ls_adi_config_t.
 *
 * @return Default Low-Rank CF-ADI Lyapunov solver configuration.
 */
LS_API ls_adi_config_t           ls_adi_config_default(void);

/**
 * Interior-block factorization kind used by ::ls_sparse_schur_analyze() to eliminate `A_II`.
 */
typedef int32_t ls_schur_factor_kind_t;
/** Symmetric positive definite Cholesky factorization of `A_II`. */
#define LS_SCHUR_CHOLESKY ((ls_schur_factor_kind_t)0)
/** Symmetric indefinite `L D Lᵀ` factorization of `A_II`. */
#define LS_SCHUR_LDLT     ((ls_schur_factor_kind_t)1)
/** General non-symmetric LU factorization of `A_II`. */
#define LS_SCHUR_LU       ((ls_schur_factor_kind_t)2)

/**
 * Symbolic host/device memory footprint estimate for sparse direct solvers (cuDSS parity).
 */
typedef struct ls_memory_estimate {
    /** Estimated host RAM required in bytes. */
    size_t host_bytes;
    /** Total estimated GPU device memory required in bytes (`factor_bytes + workspace_bytes`). */
    size_t device_bytes;
    /** Estimated GPU bytes required to store the numeric factors (`L`, `D`, `U`). */
    size_t factor_bytes;
    /** Estimated peak transient GPU scratch workspace in bytes during factorization/solve. */
    size_t workspace_bytes;
} ls_memory_estimate_t;

/**
 * Log-determinant result `(sign, log |det(A)|)` computed from sparse direct factors without
 * floating-point overflow or underflow, so `det(A) = sign · exp(log_abs_det)`.
 */
typedef struct ls_logdet_result {
    /** Sign of the determinant (`+1.0`, `-1.0`, or `0.0` if singular). */
    double sign;
    /** Natural logarithm `ln |det(A)|` (`-∞` if singular). */
    double log_abs_det;
} ls_logdet_result_t;

/**
 * Configuration parameters for built-in fixed-precision iterative refinement on sparse direct
 * solvers (`ls_sparse_*_solve_refined`). Initialize with ::ls_ir_config_default().
 */
typedef struct ls_ir_config {
    /** Maximum number of iterative refinement steps. */
    size_t max_steps;
    /** Target relative residual tolerance `‖b − A x‖₂ / ‖b‖₂`. */
    double rtol;
} ls_ir_config_t;

/**
 * Convergence diagnostics returned by built-in sparse direct iterative refinement routines.
 */
typedef struct ls_ir_report {
    /** Number of refinement steps executed. */
    size_t steps;
    /** Relative residual norm immediately after the initial direct solve (`step 0`). */
    double initial_rel_residual;
    /** Final relative residual norm after refinement. */
    double final_rel_residual;
    /** Non-zero (`1`) if `final_rel_residual ≤ rtol`; `0` otherwise. */
    int    converged;
} ls_ir_report_t;

/**
 * Memory budget controls for hybrid host/device out-of-core sparse Cholesky
 * (`ls_hybrid_sparse_cholesky_*`). Initialize with ::ls_hybrid_memory_config_default().
 */
typedef struct ls_hybrid_memory_config {
    /** Maximum GPU device memory budget in bytes (`0` auto-detects available VRAM). */
    size_t device_memory_limit_bytes;
    /** Non-zero to permit staging supernodal factor slabs in host RAM when factors exceed `device_memory_limit_bytes`. */
    int    enable_hybrid_mode;
} ls_hybrid_memory_config_t;

/**
 * Runtime memory and slab-staging statistics reported by ::ls_hybrid_sparse_cholesky_stats().
 */
typedef struct ls_hybrid_stats {
    /** Non-zero (`1`) if out-of-core host staging was activated; `0` if the solve fit entirely in VRAM. */
    int    used_hybrid_mode;
    /** Number of factor slabs partitioned for host/device streaming. */
    size_t num_slabs;
    /** Peak GPU device memory consumed in bytes. */
    size_t peak_device_bytes;
    /** Total factor bytes staged in host RAM. */
    size_t host_staged_bytes;
} ls_hybrid_stats_t;

/**
 * Return default configuration parameters for ::ls_ir_config_t.
 *
 * @return Default built-in iterative refinement configuration.
 */
LS_API ls_ir_config_t            ls_ir_config_default(void);

/**
 * Return default configuration parameters for ::ls_hybrid_memory_config_t.
 *
 * @return Default hybrid out-of-core memory configuration.
 */
LS_API ls_hybrid_memory_config_t ls_hybrid_memory_config_default(void);

/* ============================================================================
 * BSR, QRCP/GELSD, Advanced Preconditioners, Krylov, Eigensolvers,
 * Equilibration/RCM, Schur/GEEV, Dense LDL^T & Rank-1 Updates
 * ============================================================================ */

/**
 * Upload a single-precision (`f32`) Block Sparse Row (BSR) matrix with uniform `block_size × block_size`
 * dense blocks (stored column-major per block) from host memory.
 *
 * @param ctx            GPU execution context.
 * @param num_block_rows Number of block rows `m_b` (scalar rows = `m_b * block_size`).
 * @param num_block_cols Number of block columns `n_b` (scalar cols = `n_b * block_size`).
 * @param block_size     Square dense block dimension `b ≥ 1`.
 * @param row_ptr        Host block-row offsets of length `num_block_rows + 1`.
 * @param col_ind        Host block-column indices of length `nnzb = row_ptr[num_block_rows]`.
 * @param values         Host array of `nnzb * block_size * block_size` `float` entries.
 * @param out_bsr        Receives newly allocated ::ls_bsr_t handle; free with ::ls_bsr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bsr_create_f32(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* values, ls_bsr_t** out_bsr);

/**
 * Upload a double-precision (`f64`) Block Sparse Row (BSR) matrix with uniform `block_size × block_size`
 * dense blocks from host memory.
 *
 * @param ctx            GPU execution context (must support `f64`).
 * @param num_block_rows Number of block rows `m_b`.
 * @param num_block_cols Number of block columns `n_b`.
 * @param block_size     Square dense block dimension `b ≥ 1`.
 * @param row_ptr        Host block-row offsets of length `num_block_rows + 1`.
 * @param col_ind        Host block-column indices of length `nnzb = row_ptr[num_block_rows]`.
 * @param values         Host array of `nnzb * block_size * block_size` `double` entries.
 * @param out_bsr        Receives newly allocated ::ls_bsr_t handle; free with ::ls_bsr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bsr_create_f64(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* values, ls_bsr_t** out_bsr);

/**
 * Destroy a real ::ls_bsr_t matrix and free its GPU memory. Passing `NULL` is a safe no-op.
 *
 * @param a BSR matrix handle (may be `NULL`).
 */
LS_API void        ls_bsr_destroy(ls_bsr_t* a);

/**
 * Block Sparse Row matrix-vector multiplication: `y ← α op(A) x + β y` (`BSR SpMV`).
 *
 * @param ctx   GPU execution context.
 * @param trans `LS_NO_TRANS` or `LS_TRANS`.
 * @param alpha Scalar multiplier `α`.
 * @param a     BSR matrix.
 * @param x     Input GPU vector.
 * @param beta  Scalar multiplier `β`.
 * @param y     Output GPU vector updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bsr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Block Sparse Row matrix-dense multiplication: `C ← α op(A) B + β C` (`BSR SpMM`).
 *
 * @param ctx   GPU execution context.
 * @param trans `LS_NO_TRANS` or `LS_TRANS`.
 * @param alpha Scalar multiplier `α`.
 * @param a     BSR matrix.
 * @param b     Dense right-hand factor matrix.
 * @param beta  Scalar multiplier `β`.
 * @param c     Dense destination matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bsr_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/**
 * Blocked Householder QR factorization with column pivoting (`A P = Q R`; LAPACK `GEQP3`,
 * Quintana-Ortí, Sun & Bischof 1998; Golub & Van Loan 2013). Overwrites `a` in-place with
 * `R` and Householder reflectors and writes the 0-based column permutation to `out_jpvt`.
 *
 * @param ctx      GPU execution context.
 * @param a        Dense `m × n` matrix overwritten in-place with `R` and reflectors.
 * @param out_jpvt Caller-allocated host array of length `jpvt_len` (`≥ n`) receiving 0-based column pivots `P`.
 * @param jpvt_len Length of `out_jpvt` buffer (must be `≥ ncols`).
 * @param out_tau  Receives newly allocated ::ls_vec_t of length `min(m, n)` containing Householder scalars `τ`; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_geqp3(const ls_context_t* ctx, ls_dense_t* a, size_t* out_jpvt, size_t jpvt_len, ls_vec_t** out_tau);

/**
 * Minimum-norm linear least-squares solve `min_x ‖A x − b‖₂` for potentially rank-deficient
 * or underdetermined dense matrices via thin SVD (LAPACK `GELSD`; Golub & Van Loan 2013).
 * Singular values `s_i ≤ rcond · s_0` are treated as zero.
 *
 * @param ctx      GPU execution context.
 * @param a        Dense `m × n` matrix (unmodified).
 * @param b        Right-hand side vector of length `m`.
 * @param rcond    Relative singular-value cutoff (`< 0.0` uses machine epsilon × `max(m, n)`).
 * @param out_x    Receives newly allocated minimum-norm solution ::ls_vec_t of length `n`; free with ::ls_vec_destroy().
 * @param out_s    Optional pointer receiving newly allocated ::ls_vec_t of singular values (may be `NULL`); free with ::ls_vec_destroy().
 * @param out_rank Optional pointer receiving effective numerical rank (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gelsd(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, double rcond, ls_vec_t** out_x, ls_vec_t** out_s, size_t* out_rank);

/**
 * Solve a general non-symmetric `f64` dense system `A x = b` to full `f64` precision using
 * an `f32` LU factorization coupled with `f64` iterative refinement (Carson & Higham 2018).
 *
 * @param ctx        GPU execution context (must support `f64`).
 * @param a          Square `n × n` `LS_DTYPE_F64` dense matrix (unmodified).
 * @param b          `LS_DTYPE_F64` right-hand side vector of length `n`.
 * @param x          Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
 * @param config     Optional refinement config (`NULL` uses ::ls_refinement_config_default()).
 * @param out_report Optional convergence diagnostics (`NULL` discards report).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_dense_lu_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_refinement_config_t* config, ls_refinement_report_t* out_report);

/**
 * Build a GPU Algebraic Multigrid (`AMG`) preconditioner (Smoothed Aggregation, Vaněk et al.
 * 1996; or Classical Ruge-Stüben 1987) with V/W/K-cycles and Jacobi or Chebyshev smoothers.
 * Achieves mesh-independent `O(1)` Krylov iterations on elliptic PDEs.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional AMG configuration (`NULL` uses ::ls_amg_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_amg(const ls_context_t* ctx, const ls_csr_t* a, const ls_amg_config_t* config, ls_precond_t** out_precond);

/**
 * Build a level-of-fill Incomplete LU `ILU(k)` preconditioner (Saad 2003) with optional
 * fill-reducing ordering and parallel fixed-point factorization (Chow & Patel 2015).
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional `ILU(k)` configuration (`NULL` uses ::ls_iluk_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_iluk(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);

/**
 * Build a level-of-fill Incomplete Cholesky `IC(k)` preconditioner for SPD matrices (Saad 2003).
 *
 * @param ctx         GPU execution context.
 * @param a           Square SPD CSR matrix `A`.
 * @param config      Optional `IC(k)` configuration (`NULL` uses ::ls_iluk_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_ick(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);

/**
 * Build a dual-threshold Incomplete LU `ILUT(τ, p)` preconditioner (Saad 1994) with optional
 * partial pivoting (`ILUTP`), ordering, and Ruiz/MC64 equilibration.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional `ILUT` configuration (`NULL` uses ::ls_ilut_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_ilut(const ls_context_t* ctx, const ls_csr_t* a, const ls_ilut_config_t* config, ls_precond_t** out_precond);

/**
 * Build a fine-grained parallel `ParILU(0)` preconditioner (Chow & Patel 2015) using asynchronous
 * GPU fixed-point sweeps for setup and optional Jacobi sweeps for high-throughput applies.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional `ParILU(0)` configuration (`NULL` uses ::ls_par_ilu_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_par_ilu0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);

/**
 * Build a fine-grained parallel `ParIC(0)` Incomplete Cholesky preconditioner (Chow & Patel 2015)
 * for SPD CSR matrices.
 *
 * @param ctx         GPU execution context.
 * @param a           Square SPD CSR matrix `A`.
 * @param config      Optional `ParIC(0)` configuration (`NULL` uses ::ls_par_ilu_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_par_ic0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);

/**
 * Build a Sparse Approximate Inverse (`SPAI`; Grote & Huckle 1997) preconditioner minimizing
 * `‖A M − I‖_F` column-by-column; applies via pure parallel SpMV with zero triangular solves.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional SPAI configuration (`NULL` uses ::ls_spai_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_spai(const ls_context_t* ctx, const ls_csr_t* a, const ls_spai_config_t* config, ls_precond_t** out_precond);

/**
 * Build a Factorized Sparse Approximate Inverse (`AINV` / `SAINV`; Benzi, Meyer & Tůma 1996)
 * preconditioner `A⁻¹ ≈ Z D⁻¹ Wᵀ` (or `Z D⁻¹ Zᵀ` when symmetric); applies via pure SpMV products.
 *
 * @param ctx         GPU execution context.
 * @param a           Square CSR matrix `A`.
 * @param config      Optional AINV configuration (`NULL` uses ::ls_ainv_config_default()).
 * @param out_precond Receives newly allocated ::ls_precond_t handle; free with ::ls_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_ainv(const ls_context_t* ctx, const ls_csr_t* a, const ls_ainv_config_t* config, ls_precond_t** out_precond);

/**
 * Flexible Generalized Minimal Residual (`FGMRES(m)`; Saad 1993) for general non-symmetric
 * sparse systems `A x = b`, permitting variable or nonlinear right preconditioners `M_k⁻¹`
 * (such as K-cycle AMG or inner Krylov solves).
 *
 * @param ctx        GPU execution context.
 * @param a          Square CSR matrix `A`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional GMRES config (`NULL` uses ::ls_gmres_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_fgmres_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);

/**
 * Truncated Flexible Conjugate Gradient (`FCG(m)`; Notay 2000) for SPD sparse systems `A x = b`
 * paired with variable/nonlinear SPD preconditioners (e.g., K-cycle AMG or inexact inner solves).
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD CSR matrix `A`.
 * @param precond    Optional preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional FCG config (`NULL` uses ::ls_fcg_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_fcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_fcg_config_t* config, ls_solve_report_t* out_report);

/**
 * Right-preconditioned Induced Dimension Reduction (`IDR(s)`; Sonneveld & van Gijzen 2008)
 * short-recurrence Krylov solver for general non-symmetric sparse linear systems `A x = b`,
 * often outperforming BiCGSTAB with much less memory than GMRES.
 *
 * @param ctx        GPU execution context.
 * @param a          Square CSR matrix `A`.
 * @param precond    Optional right preconditioner (`NULL` uses identity).
 * @param b          Right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional IDR(s) config (`NULL` uses ::ls_idrs_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_idrs_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_idrs_config_t* config, ls_solve_report_t* out_report);

/**
 * Locally Optimal Block Preconditioned Conjugate Gradient (`LOBPCG`; Knyazev 2001) computing
 * `k` extreme eigenpairs `A V = V diag(λ)` of a large symmetric CSR matrix using SpMM block
 * updates and an optional preconditioner (e.g., AMG or IC(0)).
 *
 * @param ctx              GPU execution context.
 * @param a                Square symmetric CSR matrix `A`.
 * @param precond          Optional SPD preconditioner (`NULL` uses identity).
 * @param config           LOBPCG configuration (must be non-NULL; initialize via ::ls_lobpcg_config_default()).
 * @param out_eigenvalues  Caller-allocated host `double` buffer receiving computed eigenvalues.
 * @param eigenvalues_cap  Capacity of `out_eigenvalues` (must be `≥ config->num_eigenvalues`).
 * @param out_eigenvectors Optional pointer receiving newly allocated `n × k` GPU ::ls_dense_t of eigenvectors (may be `NULL`); free with ::ls_dense_destroy().
 * @param out_converged    Optional flag set to `1` if all requested eigenpairs converged, `0` otherwise (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lobpcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_lobpcg_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);

/**
 * Thick-Restart Lanczos eigensolver (Wu & Simon 2000) computing `k` extreme eigenpairs of a
 * large symmetric sparse CSR matrix `A` with full reorthogonalization.
 *
 * @param ctx              GPU execution context.
 * @param a                Square symmetric CSR matrix `A`.
 * @param config           Lanczos configuration (initialize via ::ls_lanczos_config_default()).
 * @param out_eigenvalues  Caller-allocated host `double` buffer receiving computed eigenvalues.
 * @param eigenvalues_cap  Capacity of `out_eigenvalues` (must be `≥ config->num_eigenvalues`).
 * @param out_eigenvectors Optional pointer receiving newly allocated `n × k` GPU ::ls_dense_t of eigenvectors (may be `NULL`); free with ::ls_dense_destroy().
 * @param out_converged    Optional flag set to `1` if converged, `0` otherwise (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lanczos_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_lanczos_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);

/**
 * Krylov-Schur / Implicitly Restarted Arnoldi eigensolver (Stewart 2001) computing `k` targeted
 * complex eigenvalues `λ_j = out_re[j] + i · out_im[j]` and Schur/Ritz vectors of a general
 * non-symmetric real CSR matrix `A`.
 *
 * @param ctx              GPU execution context.
 * @param a                Square non-symmetric CSR matrix `A`.
 * @param config           Arnoldi configuration (initialize via ::ls_arnoldi_config_default()).
 * @param out_re           Caller-allocated host `double` array of length `cap` receiving real parts `Re(λ)`.
 * @param out_im           Caller-allocated host `double` array of length `cap` receiving imaginary parts `Im(λ)`.
 * @param cap              Capacity of `out_re` and `out_im` (may receive `k + 1` if a conjugate pair splits at boundary).
 * @param out_count        Optional pointer receiving actual number of eigenvalues written (may be `NULL`).
 * @param out_eigenvectors Optional pointer receiving newly allocated `n × count` GPU ::ls_dense_t of real/packed Ritz vectors (may be `NULL`); free with ::ls_dense_destroy().
 * @param out_converged    Optional flag set to `1` if converged, `0` otherwise (may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_arnoldi_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_arnoldi_config_t* config, double* out_re, double* out_im, size_t cap, size_t* out_count, ls_dense_t** out_eigenvectors, int* out_converged);

/**
 * Randomized truncated SVD `A ≈ U diag(s) Vᵀ` (Halko, Martinsson & Tropp 2011) of a sparse
 * `m × n` CSR matrix using GPU SpMM range sketches and subspace power iterations.
 *
 * @param ctx    GPU execution context.
 * @param a      Sparse `m × n` CSR matrix.
 * @param config rSVD configuration specifying target rank `k`, oversampling `p`, and power iterations `q`.
 * @param out_u  Receives newly allocated `m × k` dense left singular vectors `U`; free with ::ls_dense_destroy().
 * @param out_s  Receives newly allocated ::ls_vec_t of `k` descending singular values; free with ::ls_vec_destroy().
 * @param out_vt Receives newly allocated `k × n` dense transposed right singular vectors `Vᵀ`; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_rsvd_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);

/**
 * Randomized truncated SVD `A ≈ U diag(s) Vᵀ` (Halko, Martinsson & Tropp 2011) of a dense
 * `m × n` GPU matrix using GEMM range sketches and orthogonalized power iterations.
 *
 * @param ctx    GPU execution context.
 * @param a      Dense `m × n` GPU matrix.
 * @param config rSVD configuration specifying target rank `k`, oversampling `p`, and power iterations `q`.
 * @param out_u  Receives newly allocated `m × k` dense left singular vectors `U`; free with ::ls_dense_destroy().
 * @param out_s  Receives newly allocated ::ls_vec_t of `k` descending singular values; free with ::ls_vec_destroy().
 * @param out_vt Receives newly allocated `k × n` dense transposed right singular vectors `Vᵀ`; free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_rsvd_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);

/**
 * Compute diagonal row and column equilibration vectors `d_r`, `d_c` such that
 * `diag(d_r) A diag(d_c)` is well-balanced in `ℓ_∞`, `ℓ₂`, `ℓ₁`, or MC64 norm
 * (Ruiz 2001, Duff & Koster 2001, Knight 2008).
 *
 * @param ctx           GPU execution context.
 * @param a             Input `m × n` CSR matrix (unmodified).
 * @param config        Optional equilibration config (`NULL` uses ::ls_equilibration_config_default()).
 * @param out_row_scale Receives newly allocated row scaling ::ls_vec_t of length `m`; free with ::ls_vec_destroy().
 * @param out_col_scale Receives newly allocated column scaling ::ls_vec_t of length `n`; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_equilibrate_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_equilibration_config_t* config, ls_vec_t** out_row_scale, ls_vec_t** out_col_scale);

/**
 * Compute a Reverse Cuthill-McKee (`RCM`; George & Liu 1981) bandwidth-reducing permutation
 * on the host directly from CSR sparsity arrays (`A + Aᵀ` graph).
 *
 * @param n        Matrix dimension (`n × n`).
 * @param row_ptr  Host CSR row offsets of length `n + 1`.
 * @param col_ind  Host CSR column indices.
 * @param out_perm Caller-allocated host array of length `n` receiving the 0-based permutation.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_CSR`.
 */
LS_API ls_status_t ls_rcm_order_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t* out_perm);

/**
 * Reduce a general square dense matrix `A` to upper Hessenberg form `A = Q H Qᵀ` via blocked
 * Householder similarity transformations (LAPACK `GEHRD`; Golub & Van Loan 2013).
 *
 * @param ctx     GPU execution context.
 * @param a       Square `n × n` dense matrix (unmodified).
 * @param out_h   Receives newly allocated `n × n` matrix holding upper Hessenberg `H` and packed Householder reflectors; free with ::ls_dense_destroy().
 * @param out_tau Receives newly allocated ::ls_vec_t of Householder scalar factors `τ`; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gehrd(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_h, ls_vec_t** out_tau);

/**
 * Compute the real Schur decomposition `A = Q T Qᵀ` of a general square real dense matrix
 * (LAPACK `GEES`; Francis double-shift QR algorithm, Golub & Van Loan 2013), where `T` is
 * quasi-upper-triangular (1×1 real and 2×2 complex-conjugate diagonal blocks) and `Q` is orthogonal.
 *
 * @param ctx    GPU execution context.
 * @param a      Square `n × n` real dense matrix (unmodified).
 * @param job    `LS_SCHUR_ONLY` or `LS_SCHUR_AND_VECTORS`.
 * @param out_t  Receives newly allocated `n × n` real Schur factor `T`; free with ::ls_dense_destroy().
 * @param out_q  Receives newly allocated `n × n` orthogonal Schur vectors `Q` (may be `NULL` when `job == LS_SCHUR_ONLY`); free with ::ls_dense_destroy().
 * @param out_re Receives newly allocated ::ls_vec_t of `n` eigenvalue real parts; free with ::ls_vec_destroy().
 * @param out_im Receives newly allocated ::ls_vec_t of `n` eigenvalue imaginary parts; free with ::ls_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gees(const ls_context_t* ctx, const ls_dense_t* a, ls_schur_job_t job, ls_dense_t** out_t, ls_dense_t** out_q, ls_vec_t** out_re, ls_vec_t** out_im);

/**
 * Compute all eigenvalues `λ_j = re_j + i · im_j` and optionally left/right eigenvectors of a
 * general non-symmetric real `n × n` dense matrix (LAPACK `GEEV`; Golub & Van Loan 2013).
 * Complex conjugate eigenvector pairs are packed in consecutive real/imaginary columns (LAPACK convention).
 *
 * @param ctx    GPU execution context.
 * @param a      Square `n × n` real dense matrix (unmodified).
 * @param job_vl `LS_GEEV_NONE` or `LS_GEEV_COMPUTE` for left eigenvectors (`v_Lᴴ A = λ v_Lᴴ`).
 * @param job_vr `LS_GEEV_NONE` or `LS_GEEV_COMPUTE` for right eigenvectors (`A v_R = λ v_R`).
 * @param out_re Receives newly allocated ::ls_vec_t of `n` eigenvalue real parts; free with ::ls_vec_destroy().
 * @param out_im Receives newly allocated ::ls_vec_t of `n` eigenvalue imaginary parts; free with ::ls_vec_destroy().
 * @param out_vl Receives newly allocated `n × n` left eigenvectors (may be `NULL` if `job_vl == LS_GEEV_NONE`); free with ::ls_dense_destroy().
 * @param out_vr Receives newly allocated `n × n` right eigenvectors (may be `NULL` if `job_vr == LS_GEEV_NONE`); free with ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_geev(const ls_context_t* ctx, const ls_dense_t* a, ls_geev_job_t job_vl, ls_geev_job_t job_vr, ls_vec_t** out_re, ls_vec_t** out_im, ls_dense_t** out_vl, ls_dense_t** out_vr);

/**
 * Compute dense symmetric indefinite Bunch-Kaufman factorization `P A Pᵀ = L D Lᵀ` with
 * 1×1 and 2×2 diagonal blocks (LAPACK `SYTRF`; Bunch & Kaufman 1977) on GPU.
 *
 * @param ctx        GPU execution context.
 * @param uplo       Triangle of symmetric `a` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param a          Square `n × n` symmetric dense matrix (unmodified).
 * @param out_solver Receives newly allocated factorized ::ls_dense_ldlt_t handle; free with ::ls_dense_ldlt_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_ldlt_factor(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* a, ls_dense_ldlt_t** out_solver);

/**
 * Solve a dense symmetric indefinite system `A x = b` using a factorized ::ls_dense_ldlt_t handle
 * (LAPACK `SYTRS`).
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_dense_ldlt_t handle.
 * @param b      Right-hand side vector of length `n`.
 * @param x      Pre-allocated output vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_ldlt_solve(const ls_context_t* ctx, ls_dense_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Query exact Sylvester inertia `(n₊, n₋, n₀)` of a factorized ::ls_dense_ldlt_t handle.
 *
 * @param solver      Factorized ::ls_dense_ldlt_t handle.
 * @param out_inertia Receives eigenvalue sign counts.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_dense_ldlt_inertia(const ls_dense_ldlt_t* solver, ls_inertia_t* out_inertia);

/**
 * Destroy a ::ls_dense_ldlt_t handle. Passing `NULL` is a safe no-op.
 *
 * @param solver Dense `L D Lᵀ` handle (may be `NULL`).
 */
LS_API void        ls_dense_ldlt_destroy(ls_dense_ldlt_t* solver);

/**
 * Rank-1 Cholesky factor update or downdate in-place (`O(n²)`; Gill et al. 1974): given Cholesky
 * factor `L` (`L Lᵀ = A`) or `U` (`Uᵀ U = A`), updates it to represent `A + x xᵀ` (`LS_UPDATE_ADD`)
 * or `A − x xᵀ` (`LS_UPDATE_SUB`) via Givens/hyperbolic rotations.
 *
 * @param ctx    GPU execution context.
 * @param uplo   Triangle containing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
 * @param factor Square `n × n` Cholesky factor updated in-place.
 * @param x      Update vector of length `n`.
 * @param sign   `LS_UPDATE_ADD` (`+ x xᵀ`) or `LS_UPDATE_SUB` (`− x xᵀ`).
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE` (if downdate breaks SPD), `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cholupdate(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* factor, const ls_vec_t* x, ls_update_sign_t sign);

/**
 * Rank-1 QR factorization update in-place (`O(m n)`; Daniel, Gragg, Kaufman & Stewart 1976):
 * given explicit factors `Q` (`m × m`) and upper-triangular `R` (`m × n`) with `A = Q R`,
 * updates `Q` and `R` in-place to factorize `A + u vᵀ = Q' R'`.
 *
 * @param ctx GPU execution context.
 * @param q   Orthogonal `m × m` factor updated in-place.
 * @param r   Upper-triangular `m × n` factor updated in-place.
 * @param u   Left rank-1 vector of length `m`.
 * @param v   Right rank-1 vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_qrupdate_rank1(const ls_context_t* ctx, ls_dense_t* q, ls_dense_t* r, const ls_vec_t* u, const ls_vec_t* v);

/**
 * Strided-batched symmetric eigensolver: computes `A_i Q_i = Q_i diag(w_i)` across all slices
 * `i ∈ [0, batch_count)` in parallel on GPU.
 *
 * @param ctx   GPU execution context.
 * @param uplo  Triangle of each symmetric `A_i` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param job   `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
 * @param a     Batched square `n × n` symmetric matrices (unmodified).
 * @param out_w Receives newly allocated batched `n × 1` ascending eigenvalues; free with ::ls_batched_destroy().
 * @param out_q Receives newly allocated batched `n × n` orthonormal eigenvectors (may be `NULL` when `job == LS_EIG_VALUES_ONLY`); free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_syevd_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_batched_t* a, ls_batched_t** out_w, ls_batched_t** out_q);

/**
 * Strided-batched thin Singular Value Decomposition: computes `A_i = U_i diag(s_i) V_iᵀ`
 * across all `m × n` slices in parallel on GPU (`k = min(m, n)`).
 *
 * @param ctx    GPU execution context.
 * @param job    `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
 * @param a      Batched `m × n` dense matrices (unmodified).
 * @param out_u  Receives newly allocated batched `m × k` left singular vectors (may be `NULL` when `job == LS_SVD_VALUES_ONLY`); free with ::ls_batched_destroy().
 * @param out_s  Receives newly allocated batched `k × 1` singular values; free with ::ls_batched_destroy().
 * @param out_vt Receives newly allocated batched `k × n` transposed right singular vectors (may be `NULL` when `job == LS_SVD_VALUES_ONLY`); free with ::ls_batched_destroy().
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gesvd_strided_batched(const ls_context_t* ctx, ls_svd_job_t job, const ls_batched_t* a, ls_batched_t** out_u, ls_batched_t** out_s, ls_batched_t** out_vt);

/* ============================================================================
 * Complex Arithmetic, Dense/Spectral, Sparse Direct & Krylov Solvers
 * ============================================================================ */

/**
 * Allocate a zero-initialized complex GPU vector of length `len` (`c32` for `LS_DTYPE_F32`,
 * `c64` for `LS_DTYPE_F64`).
 *
 * @param ctx     GPU execution context.
 * @param dtype   Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param len     Number of complex elements.
 * @param out_vec Receives newly allocated ::ls_complex_vec_t handle; free with ::ls_complex_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_vec_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_complex_vec_t** out_vec);

/**
 * Upload a single-precision complex (`c32`) GPU vector from separate real and imaginary host arrays.
 *
 * @param ctx     GPU execution context.
 * @param re      Host array of `len` `float` real parts.
 * @param im      Host array of `len` `float` imaginary parts.
 * @param len     Number of complex elements.
 * @param out_vec Receives newly allocated ::ls_complex_vec_t handle; free with ::ls_complex_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_vec_create_f32(const ls_context_t* ctx, const float* re, const float* im, size_t len, ls_complex_vec_t** out_vec);

/**
 * Upload a double-precision complex (`c64`) GPU vector from separate real and imaginary host arrays.
 *
 * @param ctx     GPU execution context (must support `f64`).
 * @param re      Host array of `len` `double` real parts.
 * @param im      Host array of `len` `double` imaginary parts.
 * @param len     Number of complex elements.
 * @param out_vec Receives newly allocated ::ls_complex_vec_t handle; free with ::ls_complex_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_vec_create_f64(const ls_context_t* ctx, const double* re, const double* im, size_t len, ls_complex_vec_t** out_vec);

/**
 * Download a `c32` complex GPU vector into separate caller-allocated host `float` arrays.
 *
 * @param ctx    GPU execution context.
 * @param v      Source `LS_DTYPE_F32` complex vector.
 * @param out_re Host buffer of length `len` receiving real parts.
 * @param out_im Host buffer of length `len` receiving imaginary parts.
 * @param len    Number of complex elements.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_vec_download_f32(const ls_context_t* ctx, const ls_complex_vec_t* v, float* out_re, float* out_im, size_t len);

/**
 * Download a `c64` complex GPU vector into separate caller-allocated host `double` arrays.
 *
 * @param ctx    GPU execution context.
 * @param v      Source `LS_DTYPE_F64` complex vector.
 * @param out_re Host buffer of length `len` receiving real parts.
 * @param out_im Host buffer of length `len` receiving imaginary parts.
 * @param len    Number of complex elements.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_vec_download_f64(const ls_context_t* ctx, const ls_complex_vec_t* v, double* out_re, double* out_im, size_t len);

/**
 * Destroy a ::ls_complex_vec_t handle and free its GPU memory. Passing `NULL` is a safe no-op.
 *
 * @param v Complex vector handle (may be `NULL`).
 */
LS_API void        ls_complex_vec_destroy(ls_complex_vec_t* v);

/**
 * Allocate a zero-initialized `nrows × ncols` column-major complex dense matrix on GPU.
 *
 * @param ctx     GPU execution context.
 * @param dtype   Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param out_mat Receives newly allocated ::ls_complex_dense_t handle; free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_dense_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_complex_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` `c32` complex dense matrix from separate column-major real and imaginary host arrays.
 *
 * @param ctx          GPU execution context.
 * @param nrows        Number of rows.
 * @param ncols        Number of columns.
 * @param re_col_major Column-major host `float` array of length `nrows * ncols` for real parts.
 * @param im_col_major Column-major host `float` array of length `nrows * ncols` for imaginary parts.
 * @param out_mat      Receives newly allocated ::ls_complex_dense_t handle; free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_dense_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* re_col_major, const float* im_col_major, ls_complex_dense_t** out_mat);

/**
 * Upload an `nrows × ncols` `c64` complex dense matrix from separate column-major real and imaginary host arrays.
 *
 * @param ctx          GPU execution context (must support `f64`).
 * @param nrows        Number of rows.
 * @param ncols        Number of columns.
 * @param re_col_major Column-major host `double` array of length `nrows * ncols` for real parts.
 * @param im_col_major Column-major host `double` array of length `nrows * ncols` for imaginary parts.
 * @param out_mat      Receives newly allocated ::ls_complex_dense_t handle; free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_dense_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* re_col_major, const double* im_col_major, ls_complex_dense_t** out_mat);

/**
 * Download a `c32` complex dense GPU matrix into separate column-major host `float` arrays.
 *
 * @param ctx    GPU execution context.
 * @param m      Source `LS_DTYPE_F32` complex dense matrix.
 * @param out_re Column-major host buffer of length `len` (`nrows * ncols`) for real parts.
 * @param out_im Column-major host buffer of length `len` for imaginary parts.
 * @param len    Total number of complex elements (`nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_dense_download_f32(const ls_context_t* ctx, const ls_complex_dense_t* m, float* out_re, float* out_im, size_t len);

/**
 * Download a `c64` complex dense GPU matrix into separate column-major host `double` arrays.
 *
 * @param ctx    GPU execution context.
 * @param m      Source `LS_DTYPE_F64` complex dense matrix.
 * @param out_re Column-major host buffer of length `len` (`nrows * ncols`) for real parts.
 * @param out_im Column-major host buffer of length `len` for imaginary parts.
 * @param len    Total number of complex elements (`nrows * ncols`).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_dense_download_f64(const ls_context_t* ctx, const ls_complex_dense_t* m, double* out_re, double* out_im, size_t len);

/**
 * Destroy a ::ls_complex_dense_t handle and free its GPU memory. Passing `NULL` is a safe no-op.
 *
 * @param m Complex dense matrix handle (may be `NULL`).
 */
LS_API void        ls_complex_dense_destroy(ls_complex_dense_t* m);

/**
 * Upload a `c32` complex 0-based CSR sparse matrix from host index arrays and split real/imaginary values.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param row_ptr Host row offsets of length `nrows + 1` (`nnz = row_ptr[nrows]`).
 * @param col_ind Host 0-based column indices of length `nnz`.
 * @param re      Host `float` real parts of length `nnz`.
 * @param im      Host `float` imaginary parts of length `nnz`.
 * @param out_csr Receives newly allocated ::ls_complex_csr_t handle; free with ::ls_complex_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_csr_t** out_csr);

/**
 * Upload a `c64` complex 0-based CSR sparse matrix from host index arrays and split real/imaginary values.
 *
 * @param ctx     GPU execution context (must support `f64`).
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param row_ptr Host row offsets of length `nrows + 1` (`nnz = row_ptr[nrows]`).
 * @param col_ind Host 0-based column indices of length `nnz`.
 * @param re      Host `double` real parts of length `nnz`.
 * @param im      Host `double` imaginary parts of length `nnz`.
 * @param out_csr Receives newly allocated ::ls_complex_csr_t handle; free with ::ls_complex_csr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_csr_t** out_csr);

/**
 * Update numeric `c32` values of a GPU complex CSR matrix in-place without changing its sparsity pattern.
 *
 * @param ctx GPU execution context.
 * @param a   Target `LS_DTYPE_F32` complex CSR matrix (mutated in-place).
 * @param re  Host `float` real parts of length `nnz`.
 * @param im  Host `float` imaginary parts of length `nnz`.
 * @param nnz Must match the matrix's stored non-zero count.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr_update_values_f32(const ls_context_t* ctx, ls_complex_csr_t* a, const float* re, const float* im, size_t nnz);

/**
 * Update numeric `c64` values of a GPU complex CSR matrix in-place without changing its sparsity pattern.
 *
 * @param ctx GPU execution context.
 * @param a   Target `LS_DTYPE_F64` complex CSR matrix (mutated in-place).
 * @param re  Host `double` real parts of length `nnz`.
 * @param im  Host `double` imaginary parts of length `nnz`.
 * @param nnz Must match the matrix's stored non-zero count.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr_update_values_f64(const ls_context_t* ctx, ls_complex_csr_t* a, const double* re, const double* im, size_t nnz);

/**
 * Destroy a ::ls_complex_csr_t handle and free its GPU memory. Passing `NULL` is a safe no-op.
 *
 * @param a Complex CSR matrix handle (may be `NULL`).
 */
LS_API void        ls_complex_csr_destroy(ls_complex_csr_t* a);

/**
 * Compute the Hermitian (conjugated) complex inner product `xᴴ y = Σ_i x̄_i y_i` (BLAS `ZDOTC`/`CDOTC`).
 *
 * @param ctx     GPU execution context.
 * @param x       First complex vector (conjugated).
 * @param y       Second complex vector (same length and dtype as `x`).
 * @param out_val Receives the complex scalar result in ::ls_complex64_t.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zdotc(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);

/**
 * Compute the unconjugated (bilinear) complex dot product `xᵀ y = Σ_i x_i y_i` (BLAS `ZDOTU`/`CDOTU`).
 *
 * @param ctx     GPU execution context.
 * @param x       First complex vector.
 * @param y       Second complex vector (same length and dtype as `x`).
 * @param out_val Receives the complex scalar result in ::ls_complex64_t.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zdotu(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);

/**
 * Compute the complex Euclidean 2-norm `‖x‖₂ = √(Σ_i |x_i|²)` (BLAS `DZNRM2`/`SCNRM2`).
 *
 * @param ctx     GPU execution context.
 * @param x       Input complex vector.
 * @param out_val Receives the non-negative real 2-norm promoted to `double`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_znrm2(const ls_context_t* ctx, const ls_complex_vec_t* x, double* out_val);

/**
 * Complex vector addition in-place: `y ← α x + y` (BLAS `ZAXPY`/`CAXPY`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Complex scalar multiplier `α`.
 * @param x     Source complex vector.
 * @param y     Destination complex vector updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zaxpy(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_vec_t* x, ls_complex_vec_t* y);

/**
 * Scale a complex GPU vector in-place: `x ← α x` (BLAS `ZSCAL`/`CSCAL`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Complex scalar multiplier `α`.
 * @param x     Complex vector scaled in-place.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zscal(const ls_context_t* ctx, ls_complex64_t alpha, ls_complex_vec_t* x);

/**
 * Complex dense matrix-vector product: `y ← α op(A) x + β y` (BLAS `ZGEMV`/`CGEMV`),
 * where `op(A) ∈ {A, Aᵀ, Aᴴ}`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex transpose/adjoint operation (::ls_complex_op_t).
 * @param alpha Complex scalar `α`.
 * @param a     Complex dense matrix `A`.
 * @param x     Input complex vector.
 * @param beta  Complex scalar `β`.
 * @param y     Output complex vector updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgemv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);

/**
 * Complex dense matrix-matrix product: `C ← α op(A) op(B) + β C` (BLAS `ZGEMM`/`CGEMM`).
 *
 * @param ctx   GPU execution context.
 * @param op_a  Operation applied to `a` (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
 * @param op_b  Operation applied to `b`.
 * @param alpha Complex scalar `α`.
 * @param a     Left complex dense matrix.
 * @param b     Right complex dense matrix.
 * @param beta  Complex scalar `β`.
 * @param c     Destination complex dense matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgemm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/**
 * Complex sparse CSR matrix-vector product: `y ← α op(A) x + β y` (`ZCSR SpMV`).
 *
 * @param ctx   GPU execution context.
 * @param op    Operation applied to `a` (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
 * @param alpha Complex scalar `α`.
 * @param a     Complex CSR matrix.
 * @param x     Input complex vector.
 * @param beta  Complex scalar `β`.
 * @param y     Output complex vector updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);

/**
 * Complex sparse-dense matrix multiplication: `C ← α A B + β C` (`ZCSR SpMM`).
 *
 * @param ctx   GPU execution context.
 * @param alpha Complex scalar `α`.
 * @param a     Complex `m × k` CSR matrix.
 * @param b     Complex `k × n` dense matrix.
 * @param beta  Complex scalar `β`.
 * @param c     Destination complex `m × n` dense matrix updated in-place.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_spmm(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/**
 * Complex Hermitian positive definite Cholesky factorization in-place (LAPACK `ZPOTRF`/`CPOTRF`):
 * computes `A = L Lᴴ` (`LS_LOWER`) or `A = Uᴴ U` (`LS_UPPER`).
 *
 * @param ctx  GPU execution context.
 * @param uplo Triangle referenced and overwritten (`LS_LOWER` or `LS_UPPER`).
 * @param a    Square `n × n` Hermitian positive definite dense matrix overwritten in-place.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zpotrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_complex_dense_t* a);

/**
 * Complex HPD multi-RHS solve `A X = B` in-place using a Cholesky factor from ::ls_zpotrf()
 * (LAPACK `ZPOTRS`/`CPOTRS`).
 *
 * @param ctx    GPU execution context.
 * @param uplo   Triangle storing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
 * @param factor Factorized `n × n` complex dense matrix from ::ls_zpotrf().
 * @param b      Complex `n × nrhs` right-hand side matrix on entry, overwritten with `X` on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zpotrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_dense_t* b);

/**
 * Complex HPD single-RHS vector solve `A x = b` in-place using a Cholesky factor from ::ls_zpotrf().
 *
 * @param ctx    GPU execution context.
 * @param uplo   Triangle storing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
 * @param factor Factorized `n × n` complex dense matrix from ::ls_zpotrf().
 * @param x      Complex right-hand side vector on entry, overwritten with solution on exit.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zpotrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_vec_t* x);

/**
 * Solve a general complex square dense linear system `A x = b` via LU with partial pivoting
 * without modifying `a` or `b`.
 *
 * @param ctx   GPU execution context.
 * @param a     Square `n × n` complex dense matrix (unmodified).
 * @param b     Complex right-hand side vector of length `n`.
 * @param out_x Receives newly allocated solution ::ls_complex_vec_t; free with ::ls_complex_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zlu_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);

/**
 * Solve a full-column-rank complex dense linear least-squares problem `min_x ‖A x − b‖₂`
 * (`m ≥ n`) via complex Householder QR without modifying `a` or `b`.
 *
 * @param ctx   GPU execution context.
 * @param a     Complex `m × n` (`m ≥ n`) dense matrix (unmodified).
 * @param b     Complex right-hand side vector of length `m`.
 * @param out_x Receives newly allocated solution ::ls_complex_vec_t of length `n`; free with ::ls_complex_vec_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zqr_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);

/**
 * Hermitian dense eigensolver `A Q = Q diag(w)` (LAPACK `ZHEEVD`/`CHEEVD`; Golub & Van Loan 2013),
 * returning `n` ascending real eigenvalues and optionally unitary eigenvectors `Q`.
 *
 * @param ctx   GPU execution context.
 * @param uplo  Triangle of Hermitian `a` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param job   `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
 * @param a     Square `n × n` Hermitian dense matrix (unmodified).
 * @param out_w Receives newly allocated real ::ls_vec_t of `n` ascending eigenvalues; free with ::ls_vec_destroy().
 * @param out_q Receives newly allocated `n × n` unitary eigenvectors (may be `NULL` if `job == LS_EIG_VALUES_ONLY`); free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zheevd(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, ls_vec_t** out_w, ls_complex_dense_t** out_q);

/**
 * Generalized Hermitian-definite dense eigensolver (LAPACK `ZHEGVD`/`CHEGVD`) for `A x = λ B x`,
 * `A B x = λ x`, or `B A x = λ x` where `A` is Hermitian and `B` is Hermitian positive definite.
 *
 * @param ctx   GPU execution context.
 * @param itype Generalized eigenproblem type (::ls_gen_eig_type_t).
 * @param uplo  Triangle of `a` and `b` referenced (`LS_LOWER` or `LS_UPPER`).
 * @param job   `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
 * @param a     Square `n × n` Hermitian dense matrix.
 * @param b     Square `n × n` Hermitian positive definite dense matrix.
 * @param out_w Receives newly allocated real ::ls_vec_t of `n` ascending eigenvalues; free with ::ls_vec_destroy().
 * @param out_q Receives newly allocated `n × n` generalized eigenvectors (may be `NULL` if `job == LS_EIG_VALUES_ONLY`); free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zhegvd(const ls_context_t* ctx, ls_gen_eig_type_t itype, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_vec_t** out_w, ls_complex_dense_t** out_q);

/**
 * Complex thin Singular Value Decomposition `A = U diag(s) Vᴴ` (LAPACK `ZGESVD`/`CGESVD`)
 * for a general `m × n` complex dense matrix (`k = min(m, n)`).
 *
 * @param ctx    GPU execution context.
 * @param job    `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
 * @param a      Complex `m × n` dense matrix (unmodified).
 * @param out_u  Receives newly allocated `m × k` unitary left singular vectors (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with ::ls_complex_dense_destroy().
 * @param out_s  Receives newly allocated real ::ls_vec_t of `k` descending singular values; free with ::ls_vec_destroy().
 * @param out_vh Receives newly allocated `k × n` conjugate-transposed right singular vectors `Vᴴ` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgesvd(const ls_context_t* ctx, ls_svd_job_t job, const ls_complex_dense_t* a, ls_complex_dense_t** out_u, ls_vec_t** out_s, ls_complex_dense_t** out_vh);

/**
 * Perform symbolic analysis for GPU supernodal complex sparse Hermitian positive definite
 * Cholesky factorization (`P A Pᵀ = L Lᴴ`) from a complex CSR matrix.
 *
 * @param ctx        GPU execution context.
 * @param a          Square Hermitian positive definite complex CSR matrix.
 * @param ordering   Fill-reducing permutation strategy (::ls_ordering_t).
 * @param out_solver Receives newly allocated ::ls_complex_sparse_cholesky_t handle; free with ::ls_complex_sparse_cholesky_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_cholesky_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_cholesky_t** out_solver);

/**
 * Compute numeric complex sparse HPD Cholesky factorization `P A Pᵀ = L Lᴴ` on GPU.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_complex_sparse_cholesky_t handle.
 * @param a      HPD complex CSR matrix matching the analyzed pattern and dtype.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_cholesky_factorize(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_csr_t* a);

/**
 * Solve complex HPD sparse system `A x = b` using a factorized ::ls_complex_sparse_cholesky_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_complex_sparse_cholesky_t handle.
 * @param b      Complex right-hand side vector of length `n`.
 * @param x      Pre-allocated complex solution vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_cholesky_solve(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);

/**
 * Destroy a ::ls_complex_sparse_cholesky_t handle. Passing `NULL` is a safe no-op.
 *
 * @param s Complex sparse Cholesky handle (may be `NULL`).
 */
LS_API void        ls_complex_sparse_cholesky_destroy(ls_complex_sparse_cholesky_t* s);

/**
 * Perform symbolic analysis for GPU complex sparse `L D Lᴴ` (Hermitian, `LS_COMPLEX_HERMITIAN`)
 * or `L D Lᵀ` (complex-symmetric, `LS_COMPLEX_SYMMETRIC`) factorization with Bunch-Kaufman pivoting.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex CSR matrix.
 * @param ordering   Fill-reducing permutation strategy (::ls_ordering_t).
 * @param symmetry   `LS_COMPLEX_HERMITIAN` (`A = Aᴴ`) or `LS_COMPLEX_SYMMETRIC` (`A = Aᵀ`).
 * @param config     Optional pivoting/regularization config (`NULL` uses ::ls_ldlt_config_default()).
 * @param out_solver Receives newly allocated ::ls_complex_sparse_ldlt_t handle; free with ::ls_complex_sparse_ldlt_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_ldlt_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_symmetry_t symmetry, const ls_ldlt_config_t* config, ls_complex_sparse_ldlt_t** out_solver);

/**
 * Compute numeric complex sparse `L D Lᴴ` or `L D Lᵀ` factorization on GPU.
 *
 * @param ctx         GPU execution context.
 * @param solver      Analyzed ::ls_complex_sparse_ldlt_t handle.
 * @param a           Complex CSR matrix matching the analyzed pattern and dtype.
 * @param out_inertia Optional pointer receiving real inertia counts (meaningful for Hermitian mode; may be `NULL`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_ldlt_factorize(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_csr_t* a, ls_inertia_t* out_inertia);

/**
 * Solve complex Hermitian or complex-symmetric sparse system `A x = b` using a factorized
 * ::ls_complex_sparse_ldlt_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_complex_sparse_ldlt_t handle.
 * @param b      Complex right-hand side vector of length `n`.
 * @param x      Pre-allocated complex solution vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_ldlt_solve(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);

/**
 * Destroy a ::ls_complex_sparse_ldlt_t handle. Passing `NULL` is a safe no-op.
 *
 * @param s Complex sparse `L D Lᴴ`/`L D Lᵀ` handle (may be `NULL`).
 */
LS_API void        ls_complex_sparse_ldlt_destroy(ls_complex_sparse_ldlt_t* s);

/**
 * Perform symbolic analysis for general non-Hermitian complex sparse LU factorization
 * (`P A Q = L U`) from a complex CSR matrix.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex CSR matrix.
 * @param config     Optional sparse LU config (`NULL` uses ::ls_sparse_lu_config_default()).
 * @param out_solver Receives newly allocated ::ls_complex_sparse_lu_t handle; free with ::ls_complex_sparse_lu_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_lu_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_sparse_lu_config_t* config, ls_complex_sparse_lu_t** out_solver);

/**
 * Compute numeric complex sparse LU factorization `P A Q = L U` on GPU.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_complex_sparse_lu_t handle.
 * @param a      Complex CSR matrix matching the analyzed pattern and dtype.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_lu_factorize(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, const ls_complex_csr_t* a);

/**
 * Solve `op(A) x = b` (`A`, `Aᵀ`, or `Aᴴ`) using a factorized ::ls_complex_sparse_lu_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_complex_sparse_lu_t handle.
 * @param op     Operation selector (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
 * @param b      Complex right-hand side vector of length `n`.
 * @param x      Pre-allocated complex solution vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_lu_solve(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, ls_complex_op_t op, const ls_complex_vec_t* b, ls_complex_vec_t* x);

/**
 * Destroy a ::ls_complex_sparse_lu_t handle. Passing `NULL` is a safe no-op.
 *
 * @param s Complex sparse LU handle (may be `NULL`).
 */
LS_API void        ls_complex_sparse_lu_destroy(ls_complex_sparse_lu_t* s);

/**
 * Perform symbolic analysis for complex multifrontal sparse Householder QR factorization
 * (`A P = Q R`, `nrows ≥ ncols`).
 *
 * @param ctx        GPU execution context.
 * @param a          Rectangular (`nrows ≥ ncols`) complex CSR matrix.
 * @param ordering   Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
 * @param out_solver Receives newly allocated ::ls_complex_sparse_qr_t handle; free with ::ls_complex_sparse_qr_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_qr_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_qr_t** out_solver);

/**
 * Compute numeric complex multifrontal sparse Householder QR factorization `A P = Q R`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed ::ls_complex_sparse_qr_t handle.
 * @param a      Complex CSR matrix matching the analyzed pattern and dtype.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_qr_factorize(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_csr_t* a);

/**
 * Solve complex sparse linear least-squares `min_x ‖A x − b‖₂` via `x = P R⁻¹ Qᴴ b` using a
 * factorized ::ls_complex_sparse_qr_t handle.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized ::ls_complex_sparse_qr_t handle.
 * @param b      Complex right-hand side vector of length `nrows`.
 * @param x      Pre-allocated complex solution vector of length `ncols`.
 * @return `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_sparse_qr_solve(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);

/**
 * Destroy a ::ls_complex_sparse_qr_t handle. Passing `NULL` is a safe no-op.
 *
 * @param s Complex sparse QR handle (may be `NULL`).
 */
LS_API void        ls_complex_sparse_qr_destroy(ls_complex_sparse_qr_t* s);

/**
 * Create a complex identity (no-op) preconditioner `z ← r`.
 *
 * @param ctx   GPU execution context.
 * @param dtype Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param out_p Receives newly allocated ::ls_complex_precond_t handle; free with ::ls_complex_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_complex_precond_t** out_p);

/**
 * Create a complex Jacobi (diagonal inverse) preconditioner `z_i ← r_i / A(i, i)` from a square complex CSR matrix.
 *
 * @param ctx   GPU execution context.
 * @param a     Square complex CSR matrix.
 * @param out_p Receives newly allocated ::ls_complex_precond_t handle; free with ::ls_complex_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_precond_jacobi_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);

/**
 * Create a complex zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ≈ L Lᴴ`) for
 * Hermitian positive definite complex CSR matrices.
 *
 * @param ctx   GPU execution context.
 * @param a     Square HPD complex CSR matrix.
 * @param out_p Receives newly allocated ::ls_complex_precond_t handle; free with ::ls_complex_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_precond_ic0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);

/**
 * Create a complex zero-fill Incomplete LU `ILU(0)` preconditioner (`A ≈ L U`) for general or
 * complex-symmetric complex CSR matrices.
 *
 * @param ctx   GPU execution context.
 * @param a     Square complex CSR matrix.
 * @param out_p Receives newly allocated ::ls_complex_precond_t handle; free with ::ls_complex_precond_destroy().
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_precond_ilu0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);

/**
 * Destroy a ::ls_complex_precond_t handle. Passing `NULL` is a safe no-op.
 *
 * @param p Complex preconditioner handle (may be `NULL`).
 */
LS_API void        ls_complex_precond_destroy(ls_complex_precond_t* p);

/**
 * Complex Preconditioned Conjugate Gradient (`ZPCG`) for Hermitian positive definite (HPD)
 * complex sparse linear systems `A x = b` (`A = Aᴴ ≻ 0`).
 *
 * @param ctx        GPU execution context.
 * @param a          Square HPD complex CSR matrix.
 * @param precond    Optional HPD complex preconditioner (`NULL` uses identity).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zpcg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/**
 * Complex right-preconditioned `BiCGSTAB` (van der Vorst 1992) for general non-Hermitian
 * complex sparse linear systems `A x = b`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex CSR matrix.
 * @param precond    Optional complex preconditioner (`NULL` uses identity).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zbicgstab_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/**
 * Complex Preconditioned `MINRES` (Paige & Saunders 1975) for Hermitian indefinite sparse
 * systems `A x = b` (`A = Aᴴ`). Requires an HPD preconditioner.
 *
 * @param ctx        GPU execution context.
 * @param a          Square Hermitian indefinite complex CSR matrix.
 * @param precond    Optional HPD complex preconditioner (`NULL` uses identity).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zminres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/**
 * Conjugate Orthogonal Conjugate Gradient (`COCG`; van der Vorst & Melissen 1990) for
 * complex-symmetric non-Hermitian sparse systems `A x = b` (`A = Aᵀ ≠ Aᴴ`, e.g., damped
 * Helmholtz, eddy-current, and frequency-domain Maxwell equations) using unconjugated inner products.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex-symmetric CSR matrix (`A = Aᵀ`).
 * @param precond    Optional complex-symmetric preconditioner (`NULL` uses identity).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcocg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/**
 * Complex restarted right-preconditioned `GMRES(m)` (Saad & Schultz 1986) for general
 * non-Hermitian complex sparse systems `A x = b`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex CSR matrix.
 * @param precond    Optional right complex preconditioner (`NULL` uses identity).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional GMRES config (`NULL` uses ::ls_gmres_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgmres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);

/**
 * Complex Symmetric Minimal Residual (`CSYM`; Bunse-Gerstner & Stöver 1999) for complex-symmetric
 * non-Hermitian sparse systems `A x = b` (`A = Aᵀ`), avoiding breakdown modes of `COCG` by
 * minimizing the 2-norm residual via Takagi/tridiagonalization recurrences.
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex-symmetric CSR matrix (`A = Aᵀ`).
 * @param b          Complex right-hand side vector of length `n`.
 * @param x          Initial guess on entry, overwritten with solution on exit.
 * @param config     Optional solver config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report Optional convergence report (`NULL` discards diagnostics).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsym_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/* ============================================================================
 * Matrix Functions, 64-Bit Index CSR Pipeline & Zero-Copy GPU Interop
 * ============================================================================ */

/**
 * Compute the real dense matrix exponential `exp(A)` using the scaling-and-squaring
 * Padé approximant algorithm (Higham 2005 / Al-Mohy & Higham 2009, degree up to `[13/13]`).
 *
 * @param ctx     GPU execution context.
 * @param a       Square dense matrix `A` of size `n × n`.
 * @param out_exp Receives a newly allocated `n × n` dense matrix containing `exp(A)`.
 *                Caller must free via ::ls_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DIMENSION_MISMATCH` if `a`
 *         is not square, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_expm(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_exp);

/**
 * Compute the complex dense matrix exponential `exp(A)` via scaling-and-squaring Padé
 * approximation (Al-Mohy & Higham 2009).
 *
 * @param ctx     GPU execution context.
 * @param a       Square complex dense matrix `A` of size `n × n`.
 * @param out_exp Receives a newly allocated `n × n` complex dense matrix containing `exp(A)`.
 *                Caller must free via ::ls_complex_dense_destroy().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DIMENSION_MISMATCH`,
 *         `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zexpm(const ls_context_t* ctx, const ls_complex_dense_t* a, ls_complex_dense_t** out_exp);

/**
 * Compute the principal real matrix square root `A^(1/2)` (and optionally its inverse
 * `A^(-1/2)`) via scaled Denman-Beavers / Newton iteration (Higham 1997 / 2008).
 *
 * Requires `A` to have no eigenvalues on the closed negative real axis `(-∞, 0]`.
 *
 * @param ctx           GPU execution context.
 * @param a             Square real dense matrix `A` of size `n × n`.
 * @param config        Optional iteration config (`NULL` uses ::ls_sqrtm_config_default()).
 * @param out_sqrt      Receives newly allocated dense matrix `A^(1/2)` (caller frees via
 *                      ::ls_dense_destroy()).
 * @param out_inv_sqrt  Optional output receiving `A^(-1/2)` (`NULL` skips returning the inverse
 *                      square root; if non-NULL, caller frees via ::ls_dense_destroy()).
 * @param out_iters     Optional output receiving iteration count (`NULL` ignored).
 * @param out_rel_resid Optional output receiving relative residual `‖X² - A‖_F / ‖A‖_F` (`NULL` ignored).
 * @param out_converged Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sqrtm(const ls_context_t* ctx, const ls_dense_t* a, const ls_sqrtm_config_t* config, ls_dense_t** out_sqrt, ls_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);

/**
 * Compute the principal complex matrix square root `A^(1/2)` (and optionally `A^(-1/2)`)
 * via scaled Denman-Beavers / Newton iteration (Higham 1997 / 2008).
 *
 * @param ctx           GPU execution context.
 * @param a             Square complex dense matrix `A` of size `n × n`.
 * @param config        Optional iteration config (`NULL` uses ::ls_sqrtm_config_default()).
 * @param out_sqrt      Receives newly allocated complex dense matrix `A^(1/2)` (caller frees
 *                      via ::ls_complex_dense_destroy()).
 * @param out_inv_sqrt  Optional output receiving `A^(-1/2)` (`NULL` skips; caller frees via
 *                      ::ls_complex_dense_destroy()).
 * @param out_iters     Optional output receiving iteration count (`NULL` ignored).
 * @param out_rel_resid Optional output receiving relative residual `‖X² - A‖_F / ‖A‖_F` (`NULL` ignored).
 * @param out_converged Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zsqrtm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_sqrtm_config_t* config, ls_complex_dense_t** out_sqrt, ls_complex_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);

/**
 * Compute the polar decomposition `A = U H` of an `m × n` (`m ≥ n`) real dense matrix,
 * where `U` (`m × n`) has orthonormal columns (`Uᵀ U = I_n`) and `H` (`n × n`) is symmetric
 * positive semidefinite, using QDWH (Nakatsukasa, Bai & Gygi 2010) or scaled Newton iteration.
 *
 * @param ctx           GPU execution context.
 * @param a             Input dense matrix `A` of size `m × n` (`m ≥ n`).
 * @param config        Optional polar decomposition config (`NULL` uses ::ls_polar_config_default()).
 * @param out_u         Receives newly allocated orthonormal factor `U` (`m × n`; caller frees
 *                      via ::ls_dense_destroy()).
 * @param out_h         Optional output receiving symmetric PSD factor `H` (`n × n`; `NULL` skips;
 *                      caller frees via ::ls_dense_destroy()).
 * @param out_iters     Optional output receiving iteration count (`NULL` ignored).
 * @param out_orth_err  Optional output receiving orthogonality error `‖Uᵀ U - I‖_F` (`NULL` ignored).
 * @param out_recon_err Optional output receiving reconstruction error `‖A - U H‖_F / ‖A‖_F` (`NULL` ignored).
 * @param out_converged Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_polar(const ls_context_t* ctx, const ls_dense_t* a, const ls_polar_config_t* config, ls_dense_t** out_u, ls_dense_t** out_h, size_t* out_iters, double* out_orth_err, double* out_recon_err, int* out_converged);

/**
 * Compute the sparse matrix exponential action `w = exp(t A) v` for a general real sparse
 * CSR matrix `A` using Expokit-style adaptive time-stepping with Arnoldi Krylov projection
 * (Sidje 1998; Saad 1992).
 *
 * @param ctx        GPU execution context.
 * @param a          Square real CSR matrix `A` of size `n × n`.
 * @param t          Scalar time/step parameter `t`.
 * @param v          Input vector `v` of length `n`.
 * @param config     Optional `expmv` config (`NULL` uses ::ls_expmv_config_default()).
 * @param out_w      Receives newly allocated vector `w = exp(t A) v` (caller frees via
 *                   ::ls_vec_destroy()).
 * @param out_report Optional diagnostic report (`NULL` discards diagnostics).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);

/**
 * Compute the sparse matrix exponential action `w = exp(t A) v` for a real symmetric CSR
 * matrix `A = Aᵀ` using symmetric Lanczos projection with adaptive Expokit time-stepping
 * (Sidje 1998).
 *
 * @param ctx        GPU execution context.
 * @param a          Square symmetric real CSR matrix `A`.
 * @param t          Scalar time/step parameter `t`.
 * @param v          Input vector `v` of length `n`.
 * @param config     Optional `expmv` config (`NULL` uses ::ls_expmv_config_default()).
 * @param out_w      Receives newly allocated vector `w = exp(t A) v` (caller frees via
 *                   ::ls_vec_destroy()).
 * @param out_report Optional diagnostic report (`NULL` discards diagnostics).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_expmv_symmetric_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);

/**
 * Compute the complex sparse matrix exponential action `w = exp(t A) v` for a complex CSR
 * matrix `A` and complex time parameter `t` (e.g., `t = -i Δt` for Schrödinger time evolution)
 * via complex Arnoldi Krylov projection with adaptive time-stepping (Sidje 1998).
 *
 * @param ctx        GPU execution context.
 * @param a          Square complex CSR matrix `A`.
 * @param t          Complex scalar time/step parameter `t`.
 * @param v          Input complex vector `v` of length `n`.
 * @param config     Optional `expmv` config (`NULL` uses ::ls_expmv_config_default()).
 * @param out_w      Receives newly allocated complex vector `w = exp(t A) v` (caller frees via
 *                   ::ls_complex_vec_destroy()).
 * @param out_report Optional diagnostic report (`NULL` discards diagnostics).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zexpmv_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex64_t t, const ls_complex_vec_t* v, const ls_expmv_config_t* config, ls_complex_vec_t** out_w, ls_expmv_report_t* out_report);

/* 64-Bit Index CSR Matrix Container & Operations */

/**
 * Create a single-precision (`f32`) GPU CSR matrix with 64-bit (`int64_t`) row pointers and
 * column indices, supporting matrices exceeding 2³¹ − 1 nonzeros or dimensions.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows `m`.
 * @param ncols   Number of columns `n`.
 * @param nnz     Number of stored nonzeros (`row_ptr[nrows] == nnz`).
 * @param row_ptr Host array of length `nrows + 1` containing monotonic 0-based `int64_t` offsets.
 * @param col_idx Host array of length `nnz` containing 0-based `int64_t` column indices.
 * @param values  Host array of length `nnz` containing `float` nonzero values.
 * @param out_csr Receives the newly allocated 64-bit CSR matrix handle (caller frees via
 *                ::ls_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const float* values, ls_csr64_t** out_csr);

/**
 * Create a double-precision (`f64`) GPU CSR matrix with 64-bit (`int64_t`) row pointers and
 * column indices.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows `m`.
 * @param ncols   Number of columns `n`.
 * @param nnz     Number of stored nonzeros (`row_ptr[nrows] == nnz`).
 * @param row_ptr Host array of length `nrows + 1` containing monotonic 0-based `int64_t` offsets.
 * @param col_idx Host array of length `nnz` containing 0-based `int64_t` column indices.
 * @param values  Host array of length `nnz` containing `double` nonzero values.
 * @param out_csr Receives the newly allocated 64-bit CSR matrix handle (caller frees via
 *                ::ls_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const double* values, ls_csr64_t** out_csr);

/**
 * Update the numerical nonzero values of an existing `f32` 64-bit CSR matrix in place while
 * preserving its sparsity structure.
 *
 * @param ctx    GPU execution context.
 * @param csr    Target `f32` 64-bit CSR matrix.
 * @param values Host array of `nnz` new `float` values.
 * @param nnz    Must match ::ls_csr64_nnz(csr).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_update_values_f32(const ls_context_t* ctx, ls_csr64_t* csr, const float* values, size_t nnz);

/**
 * Update the numerical nonzero values of an existing `f64` 64-bit CSR matrix in place while
 * preserving its sparsity structure.
 *
 * @param ctx    GPU execution context.
 * @param csr    Target `f64` 64-bit CSR matrix.
 * @param values Host array of `nnz` new `double` values.
 * @param nnz    Must match ::ls_csr64_nnz(csr).
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_update_values_f64(const ls_context_t* ctx, ls_csr64_t* csr, const double* values, size_t nnz);

/**
 * Query the number of rows of a 64-bit CSR matrix.
 *
 * @param csr 64-bit CSR matrix handle (`NULL` returns `0`).
 * @return Number of rows.
 */
LS_API size_t      ls_csr64_nrows(const ls_csr64_t* csr);

/**
 * Query the number of columns of a 64-bit CSR matrix.
 *
 * @param csr 64-bit CSR matrix handle (`NULL` returns `0`).
 * @return Number of columns.
 */
LS_API size_t      ls_csr64_ncols(const ls_csr64_t* csr);

/**
 * Query the number of stored nonzeros of a 64-bit CSR matrix.
 *
 * @param csr 64-bit CSR matrix handle (`NULL` returns `0`).
 * @return Number of stored nonzeros.
 */
LS_API size_t      ls_csr64_nnz(const ls_csr64_t* csr);

/**
 * Destroy a 64-bit CSR matrix handle and release its GPU buffers.
 *
 * @param csr Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_csr64_destroy(ls_csr64_t* csr);

/**
 * Sparse matrix-vector product `y ← α op(A) x + β y` for a 64-bit indexed CSR matrix `A`.
 *
 * @param ctx   GPU execution context.
 * @param op    Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input 64-bit CSR matrix `A`.
 * @param x     Input vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_spmv(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Sparse matrix-dense matrix product `C ← α op(A) B + β C` for a 64-bit indexed CSR matrix `A`.
 *
 * @param ctx   GPU execution context.
 * @param op    Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input 64-bit CSR matrix `A`.
 * @param b     Input dense matrix `B`.
 * @param beta  Scalar multiplier `β`.
 * @param c     Input/output dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_spmm(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/**
 * Compute the explicit transpose `Aᵀ` of a 64-bit CSR matrix.
 *
 * @param ctx    GPU execution context.
 * @param a      Input 64-bit CSR matrix `A` (`m × n`).
 * @param out_at Receives newly allocated 64-bit CSR matrix `Aᵀ` (`n × m`; caller frees via
 *               ::ls_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_transpose(const ls_context_t* ctx, const ls_csr64_t* a, ls_csr64_t** out_at);

/**
 * Compute the sparse linear combination `C = α A + β B` of two conforming 64-bit CSR matrices.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param a     First 64-bit CSR matrix `A`.
 * @param beta  Scalar multiplier `β`.
 * @param b     Second 64-bit CSR matrix `B` (same shape and dtype as `A`).
 * @param out_c Receives newly allocated 64-bit CSR matrix `C` (caller frees via
 *              ::ls_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_geam(const ls_context_t* ctx, double alpha, const ls_csr64_t* a, double beta, const ls_csr64_t* b, ls_csr64_t** out_c);

/**
 * Compute the sparse-sparse matrix product `C = A B` of two 64-bit CSR matrices.
 *
 * @param ctx   GPU execution context.
 * @param a     Left 64-bit CSR matrix `A` (`m × k`).
 * @param b     Right 64-bit CSR matrix `B` (`k × n`).
 * @param out_c Receives newly allocated 64-bit CSR matrix `C` (`m × n`; caller frees via
 *              ::ls_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_spgemm(const ls_context_t* ctx, const ls_csr64_t* a, const ls_csr64_t* b, ls_csr64_t** out_c);

/**
 * Perform level-scheduling analysis for sparse triangular solves (`SpTRSV`) on a 64-bit
 * indexed triangular CSR matrix `A`.
 *
 * @param ctx          GPU execution context.
 * @param a            Square 64-bit triangular CSR matrix.
 * @param uplo         Specifies whether `A` is lower (`LS_LOWER`) or upper (`LS_UPPER`) triangular.
 * @param out_analysis Receives the reusable level-schedule handle (caller frees via
 *                     ::ls_tri_analysis64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tri_analysis64_create(const ls_context_t* ctx, const ls_csr64_t* a, ls_uplo_t uplo, ls_tri_analysis64_t** out_analysis);

/**
 * Destroy a 64-bit sparse triangular analysis handle.
 *
 * @param analysis Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_tri_analysis64_destroy(ls_tri_analysis64_t* analysis);

/**
 * Solve the 64-bit sparse triangular system `A x = b` using a precomputed level-schedule
 * analysis handle.
 *
 * @param ctx      GPU execution context.
 * @param a        Square 64-bit triangular CSR matrix matching `analysis`.
 * @param analysis Precomputed analysis handle from ::ls_tri_analysis64_create().
 * @param diag     Diagonal type (`LS_NON_UNIT` or `LS_UNIT`).
 * @param b        Right-hand side vector `b`.
 * @param x        Output solution vector `x`.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_sptrsv(const ls_context_t* ctx, const ls_csr64_t* a, const ls_tri_analysis64_t* analysis, ls_diag_t diag, const ls_vec_t* b, ls_vec_t* x);

/* 64-Bit Index Sparse Direct Solvers */

/**
 * Perform symbolic analysis (fill-reducing ordering, elimination tree, and supernodal
 * structure) for 64-bit indexed sparse Cholesky factorization `P A Pᵀ = L Lᵀ`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD 64-bit CSR matrix `A`.
 * @param ordering   Fill-reducing ordering strategy.
 * @param out_solver Receives the newly allocated solver handle (caller frees via
 *                   ::ls_sparse_cholesky64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_cholesky64_t** out_solver);

/**
 * Perform numerical 64-bit sparse Cholesky factorization `P A Pᵀ = L Lᵀ` reusing the
 * symbolic structure in `solver`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed 64-bit Cholesky solver handle.
 * @param a      SPD 64-bit CSR matrix with the same sparsity pattern as analyzed.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky64_factorize(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_csr64_t* a);

/**
 * Solve `A x = b` using a factorized 64-bit sparse Cholesky solver.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized 64-bit Cholesky solver handle.
 * @param b      Right-hand side vector `b`.
 * @param x      Output solution vector `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if not factorized, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky64_solve(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Destroy a 64-bit sparse Cholesky solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_cholesky64_destroy(ls_sparse_cholesky64_t* solver);

/**
 * Perform symbolic analysis for 64-bit indexed symmetric indefinite sparse `L D Lᵀ`
 * factorization `P A Pᵀ = L D Lᵀ` with 1×1 and 2×2 Bunch-Kaufman pivots.
 *
 * @param ctx        GPU execution context.
 * @param a          Square symmetric 64-bit CSR matrix `A`.
 * @param ordering   Fill-reducing ordering strategy.
 * @param config     Optional `LDLᵀ` config (`NULL` uses ::ls_ldlt_config_default()).
 * @param out_solver Receives the newly allocated solver handle (caller frees via
 *                   ::ls_sparse_ldlt64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_sparse_ldlt64_t** out_solver);

/**
 * Perform numerical 64-bit sparse `L D Lᵀ` factorization and optionally return exact inertia.
 *
 * @param ctx         GPU execution context.
 * @param solver      Analyzed 64-bit `LDLᵀ` solver handle.
 * @param a           Symmetric 64-bit CSR matrix with the same sparsity pattern as analyzed.
 * @param out_inertia Optional output receiving matrix inertia `(n_pos, n_neg, n_zero)` (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt64_factorize(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_csr64_t* a, ls_inertia_t* out_inertia);

/**
 * Solve `A x = b` using a factorized 64-bit sparse `L D Lᵀ` solver.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized 64-bit `LDLᵀ` solver handle.
 * @param b      Right-hand side vector `b`.
 * @param x      Output solution vector `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt64_solve(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Destroy a 64-bit sparse `L D Lᵀ` solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_ldlt64_destroy(ls_sparse_ldlt64_t* solver);

/**
 * Perform symbolic analysis for 64-bit indexed general nonsymmetric sparse LU factorization
 * `P A Q = L U`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square general 64-bit CSR matrix `A`.
 * @param config     Optional sparse LU config (`NULL` uses ::ls_sparse_lu_config_default()).
 * @param out_solver Receives the newly allocated solver handle (caller frees via
 *                   ::ls_sparse_lu64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, const ls_sparse_lu_config_t* config, ls_sparse_lu64_t** out_solver);

/**
 * Perform numerical 64-bit sparse LU factorization `P A Q = L U`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed 64-bit LU solver handle.
 * @param a      General 64-bit CSR matrix with the same sparsity pattern as analyzed.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu64_factorize(const ls_context_t* ctx, ls_sparse_lu64_t* solver, const ls_csr64_t* a);

/**
 * Solve `op(A) x = b` using a factorized 64-bit sparse LU solver.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized 64-bit LU solver handle.
 * @param op     Transpose option (`LS_NO_TRANS` for `A x = b`, `LS_TRANS` for `Aᵀ x = b`).
 * @param b      Right-hand side vector `b`.
 * @param x      Output solution vector `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu64_solve(const ls_context_t* ctx, ls_sparse_lu64_t* solver, ls_transpose_t op, const ls_vec_t* b, ls_vec_t* x);

/**
 * Destroy a 64-bit sparse LU solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_lu64_destroy(ls_sparse_lu64_t* solver);

/**
 * Perform symbolic analysis for 64-bit indexed sparse QR factorization `A P = Q R`
 * (suitable for square or overdetermined `m ≥ n` least-squares systems).
 *
 * @param ctx        GPU execution context.
 * @param a          64-bit CSR matrix `A` (`m × n`, `m ≥ n`).
 * @param ordering   Column fill-reducing ordering strategy.
 * @param out_solver Receives the newly allocated solver handle (caller frees via
 *                   ::ls_sparse_qr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_qr64_t** out_solver);

/**
 * Perform numerical 64-bit sparse QR factorization `A P = Q R`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed 64-bit QR solver handle.
 * @param a      64-bit CSR matrix with the same sparsity pattern as analyzed.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr64_factorize(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_csr64_t* a);

/**
 * Solve the least-squares / linear system `min ‖A x - b‖₂` using a factorized 64-bit sparse QR solver.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized 64-bit QR solver handle.
 * @param b      Right-hand side vector `b` of length `m`.
 * @param x      Output solution vector `x` of length `n`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_qr64_solve(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Destroy a 64-bit sparse QR solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_qr64_destroy(ls_sparse_qr64_t* solver);

/* Zero-Copy GPU Buffer Export & CUDA Device Pointer Interop */

/**
 * Export a borrowed/pinned zero-copy GPU buffer descriptor for a vector `v` (e.g., for
 * DLPack, PyTorch/CuPy, or external CUDA/WebGPU kernel interop).
 *
 * The exported device memory remains valid while both `v` and `*out_view` are alive.
 *
 * @param ctx      GPU execution context.
 * @param v        Vector whose underlying GPU buffer is exported.
 * @param out_view Receives the view guard handle (caller frees via ::ls_gpu_buf_view_destroy()).
 * @param out_desc Optional descriptor populated immediately with raw device pointer, byte length,
 *                 dtype, and backend (`NULL` allowed; can also be queried via ::ls_gpu_buf_view_desc()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_export_gpu_buf(const ls_context_t* ctx, const ls_vec_t* v, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);

/**
 * Export a zero-copy GPU buffer view for the contiguous column-major buffer of a dense matrix `a`.
 *
 * @param ctx      GPU execution context.
 * @param a        Dense matrix whose GPU buffer is exported.
 * @param out_view Receives the view guard handle (caller frees via ::ls_gpu_buf_view_destroy()).
 * @param out_desc Optional descriptor populated immediately (`NULL` allowed).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_export_gpu_buf(const ls_context_t* ctx, const ls_dense_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);

/**
 * Export a zero-copy GPU buffer view for the nonzero `values` array of a 32-bit CSR matrix `a`.
 *
 * @param ctx      GPU execution context.
 * @param a        CSR matrix whose nonzero values buffer is exported.
 * @param out_view Receives the view guard handle (caller frees via ::ls_gpu_buf_view_destroy()).
 * @param out_desc Optional descriptor populated immediately (`NULL` allowed).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);

/**
 * Export a zero-copy GPU buffer view for the nonzero `values` array of a 64-bit CSR matrix `a`.
 *
 * @param ctx      GPU execution context.
 * @param a        64-bit CSR matrix whose nonzero values buffer is exported.
 * @param out_view Receives the view guard handle (caller frees via ::ls_gpu_buf_view_destroy()).
 * @param out_desc Optional descriptor populated immediately (`NULL` allowed).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr64_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);

/**
 * Retrieve the `ls_gpu_buffer_desc_t` metadata from an active GPU buffer view handle.
 *
 * @param view     Active GPU buffer view handle.
 * @param out_desc Output descriptor struct to populate.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_gpu_buf_view_desc(const ls_gpu_buf_view_t* view, ls_gpu_buffer_desc_t* out_desc);

/**
 * Release a GPU buffer view guard handle obtained from `ls_*_export_*_gpu_buf`.
 *
 * @param view Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_gpu_buf_view_destroy(ls_gpu_buf_view_t* view);

/**
 * Create a GPU vector by copying device-to-device from an external CUDA `CUdeviceptr`
 * (requiring a CUDA-backed context).
 *
 * @param ctx           CUDA GPU execution context.
 * @param dtype         Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param cu_device_ptr External CUDA device pointer (`CUdeviceptr`) holding `len` elements.
 * @param len           Number of elements to import.
 * @param out_vec       Receives newly allocated GPU vector (caller frees via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, `LS_ERR_INVALID_ARGUMENT`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t len, ls_vec_t** out_vec);

/**
 * Copy a GPU vector's contents device-to-device into an external CUDA `CUdeviceptr`.
 *
 * @param ctx               CUDA GPU execution context.
 * @param v                 Source GPU vector.
 * @param dst_cu_device_ptr Destination CUDA device pointer with capacity at least
 *                          `len * sizeof(element)`.
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_vec_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_vec_t* v, uint64_t dst_cu_device_ptr);

/**
 * Create a column-major GPU dense matrix by copying device-to-device from an external CUDA
 * `CUdeviceptr`.
 *
 * @param ctx           CUDA GPU execution context.
 * @param dtype         Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param cu_device_ptr External CUDA device pointer holding `nrows * ncols` column-major elements.
 * @param nrows         Number of rows.
 * @param ncols         Number of columns.
 * @param out_mat       Receives newly allocated dense matrix (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t nrows, size_t ncols, ls_dense_t** out_mat);

/**
 * Copy a dense GPU matrix's column-major buffer device-to-device into an external CUDA `CUdeviceptr`.
 *
 * @param ctx               CUDA GPU execution context.
 * @param a                 Source GPU dense matrix.
 * @param dst_cu_device_ptr Destination CUDA device pointer with capacity at least
 *                          `nrows * ncols * sizeof(element)`.
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_dense_t* a, uint64_t dst_cu_device_ptr);

/**
 * Update the nonzero values of a 32-bit CSR matrix device-to-device from an external CUDA
 * `CUdeviceptr` without leaving GPU memory.
 *
 * @param ctx               CUDA GPU execution context.
 * @param a                 Target 32-bit CSR matrix.
 * @param src_cu_device_ptr Source CUDA device pointer holding `nnz` values matching `a`'s dtype.
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr_t* a, uint64_t src_cu_device_ptr);

/**
 * Update the nonzero values of a 64-bit CSR matrix device-to-device from an external CUDA
 * `CUdeviceptr` without leaving GPU memory.
 *
 * @param ctx               CUDA GPU execution context.
 * @param a                 Target 64-bit CSR matrix.
 * @param src_cu_device_ptr Source CUDA device pointer holding `nnz` values matching `a`'s dtype.
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr64_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr64_t* a, uint64_t src_cu_device_ptr);

/* ============================================================================
 * Control Theory, Matrix Equations & Extended Matrix Functions
 * ============================================================================ */

/**
 * Solve the continuous-time Sylvester equation `A X + X B = C` via the Bartels-Stewart
 * algorithm (real Schur reduction of `A` and `B` followed by blocked back-substitution;
 * Bartels & Stewart 1972).
 *
 * A unique solution exists iff `λ_i(A) + λ_j(B) ≠ 0` for all eigenvalues `i, j`.
 *
 * @param ctx   GPU execution context.
 * @param a     Square dense matrix `A` (`m × m`).
 * @param b     Square dense matrix `B` (`n × n`).
 * @param c     Dense right-hand side matrix `C` (`m × n`).
 * @param out_x Receives newly allocated dense solution `X` (`m × n`; caller frees via
 *              ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX` if `A` and `-B` share an eigenvalue,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);

/**
 * Solve the discrete-time Sylvester (Stein) equation `A X B - X = C` via Schur reduction
 * and triangular back-substitution (Barraud 1977; Golub, Nash & Van Loan 1979).
 *
 * A unique solution exists iff `λ_i(A) · λ_j(B) ≠ 1` for all eigenvalues `i, j`.
 *
 * @param ctx   GPU execution context.
 * @param a     Square dense matrix `A` (`m × m`).
 * @param b     Square dense matrix `B` (`n × n`).
 * @param c     Dense right-hand side matrix `C` (`m × n`).
 * @param out_x Receives newly allocated dense solution `X` (`m × n`; caller frees via
 *              ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dsylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);

/**
 * Solve the continuous-time Lyapunov equation `A X + X Aᵀ + Q = 0` (with symmetric `Q`)
 * via real Schur decomposition (Bartels-Stewart algorithm).
 *
 * @param ctx   GPU execution context.
 * @param a     Square dense matrix `A` (`n × n`).
 * @param q     Symmetric dense matrix `Q` (`n × n`).
 * @param out_x Receives newly allocated symmetric dense solution `X` (`n × n`; caller frees
 *              via ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);

/**
 * Compute the Cholesky factor `R` (upper triangular, `X = Rᵀ R`) directly for the
 * continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using Hammarling's algorithm
 * (Hammarling 1982) without forming `X` explicitly.
 *
 * Requires `A` to be Hurwitz stable (`Re(λ(A)) < 0`).
 *
 * @param ctx   GPU execution context.
 * @param a     Square Hurwitz-stable dense matrix `A` (`n × n`).
 * @param b     Low-rank / rectangular input factor `B` (`n × p`).
 * @param out_r Receives newly allocated upper-triangular factor `R` (`n × n`) such that
 *              `X = Rᵀ R` solves `A X + X Aᵀ + B Bᵀ = 0` (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE` if `A` is not Hurwitz stable,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lyap_chol(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_r);

/**
 * Solve the discrete-time Lyapunov (Stein) equation `A X Aᵀ - X + Q = 0` (with symmetric `Q`)
 * via Schur reduction (Barraud 1977).
 *
 * @param ctx   GPU execution context.
 * @param a     Square dense matrix `A` (`n × n`).
 * @param q     Symmetric dense matrix `Q` (`n × n`).
 * @param out_x Receives newly allocated symmetric dense solution `X` (`n × n`; caller frees
 *              via ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dlyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);

/**
 * Solve the Continuous-Time Algebraic Riccati Equation (`CARE`):
 * `Aᵀ X + X A - X B R⁻¹ Bᵀ X + Q = 0`,
 * returning the stabilizing symmetric positive semidefinite solution `X` and the optimal
 * state-feedback gain `K = R⁻¹ Bᵀ X` via the matrix sign function / Hamiltonian Schur method
 * with optional Kleinman-Newton refinement (Laub 1979; Roberts 1980; Benner & Byers 1998).
 *
 * @param ctx        GPU execution context.
 * @param a          State matrix `A` (`n × n`).
 * @param b          Input matrix `B` (`n × m`).
 * @param q          Symmetric positive semidefinite state cost `Q` (`n × n`).
 * @param r          Symmetric positive definite control cost `R` (`m × m`).
 * @param config     Optional Riccati solver config (`NULL` uses ::ls_riccati_config_default()).
 * @param out_x      Receives stabilizing solution `X` (`n × n`; caller frees via ::ls_dense_destroy()).
 * @param out_gain   Optional output receiving LQR gain `K = R⁻¹ Bᵀ X` (`m × n`; `NULL` skips;
 *                   caller frees via ::ls_dense_destroy()).
 * @param out_report Optional diagnostic report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NOT_POSITIVE_DEFINITE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_care(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);

/**
 * Solve the Discrete-Time Algebraic Riccati Equation (`DARE`):
 * `Aᵀ X A - X - Aᵀ X B (R + Bᵀ X B)⁻¹ Bᵀ X A + Q = 0`,
 * returning the stabilizing solution `X` and optimal discrete LQR gain
 * `K = (R + Bᵀ X B)⁻¹ Bᵀ X A` via structure-preserving doubling (`SDA`) with optional
 * Newton refinement (Chu, Fan, Lin & Wang 2004; Laub 1979).
 *
 * @param ctx        GPU execution context.
 * @param a          Discrete state matrix `A` (`n × n`).
 * @param b          Discrete input matrix `B` (`n × m`).
 * @param q          Symmetric positive semidefinite state cost `Q` (`n × n`).
 * @param r          Symmetric positive definite control cost `R` (`m × m`).
 * @param config     Optional Riccati solver config (`NULL` uses ::ls_riccati_config_default()).
 * @param out_x      Receives stabilizing solution `X` (`n × n`; caller frees via ::ls_dense_destroy()).
 * @param out_gain   Optional output receiving LQR gain `K` (`m × n`; `NULL` skips; caller frees
 *                   via ::ls_dense_destroy()).
 * @param out_report Optional diagnostic report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NOT_POSITIVE_DEFINITE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dare(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);

/**
 * Compute the principal real matrix logarithm `log(A)` via inverse scaling-and-squaring
 * with Padé approximation (Kenney & Laub 1989; Higham 2001 / Al-Mohy & Higham 2012).
 *
 * Requires `A` to have no eigenvalues on the closed negative real axis `(-∞, 0]`.
 *
 * @param ctx             GPU execution context.
 * @param a               Square real dense matrix `A` (`n × n`).
 * @param config          Optional `logm` config (`NULL` uses ::ls_logm_config_default()).
 * @param out_log         Receives newly allocated dense matrix `log(A)` (caller frees via
 *                        ::ls_dense_destroy()).
 * @param out_sqrt_steps  Optional output receiving the number of square-root scaling steps (`NULL` ignored).
 * @param out_pade_degree Optional output receiving the Padé degree used (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_logm(const ls_context_t* ctx, const ls_dense_t* a, const ls_logm_config_t* config, ls_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);

/**
 * Compute the principal complex matrix logarithm `log(A)` via inverse scaling-and-squaring
 * with Padé approximation (Al-Mohy & Higham 2012).
 *
 * @param ctx             GPU execution context.
 * @param a               Square complex dense matrix `A` (`n × n`).
 * @param config          Optional `logm` config (`NULL` uses ::ls_logm_config_default()).
 * @param out_log         Receives newly allocated complex dense matrix `log(A)` (caller frees
 *                        via ::ls_complex_dense_destroy()).
 * @param out_sqrt_steps  Optional output receiving the number of square-root scaling steps (`NULL` ignored).
 * @param out_pade_degree Optional output receiving the Padé degree used (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zlogm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_logm_config_t* config, ls_complex_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);

/**
 * Compute the arbitrary real matrix power `A^p` for real exponent `p` via binary powering
 * for integer parts combined with principal logarithm/exponential (`exp(r log(A))`) for
 * fractional parts (Higham & Lin 2011).
 *
 * @param ctx            GPU execution context.
 * @param a              Square real dense matrix `A` (`n × n`).
 * @param p              Real exponent `p` (integer, fractional, or negative).
 * @param config         Optional `logm` config used for fractional powers (`NULL` uses default).
 * @param out_pow        Receives newly allocated dense matrix `A^p` (caller frees via
 *                       ::ls_dense_destroy()).
 * @param out_sqrt_steps Optional output receiving the number of square-root steps (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_powm(const ls_context_t* ctx, const ls_dense_t* a, double p, const ls_logm_config_t* config, ls_dense_t** out_pow, size_t* out_sqrt_steps);

/**
 * Compute the arbitrary real power `A^p` of a square complex dense matrix `A` (Higham & Lin 2011).
 *
 * @param ctx            GPU execution context.
 * @param a              Square complex dense matrix `A` (`n × n`).
 * @param p              Real exponent `p`.
 * @param config         Optional `logm` config (`NULL` uses default).
 * @param out_pow        Receives newly allocated complex dense matrix `A^p` (caller frees via
 *                       ::ls_complex_dense_destroy()).
 * @param out_sqrt_steps Optional output receiving the number of square-root steps (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zpowm(const ls_context_t* ctx, const ls_complex_dense_t* a, double p, const ls_logm_config_t* config, ls_complex_dense_t** out_pow, size_t* out_sqrt_steps);

/**
 * Simultaneously compute the matrix exponential `exp(A)` and its Fréchet derivative
 * `L_exp(A, E) = lim_{h→0} (exp(A + h E) - exp(A)) / h` in direction `E` via the
 * Al-Mohy & Higham (2009) coupled Padé scaling-and-squaring algorithm.
 *
 * @param ctx           GPU execution context.
 * @param a             Square real dense matrix `A` (`n × n`).
 * @param e             Direction matrix `E` (`n × n`).
 * @param out_expm      Optional output receiving `exp(A)` (`NULL` skips; caller frees via
 *                      ::ls_dense_destroy()).
 * @param out_frechet   Receives newly allocated Fréchet derivative `L_exp(A, E)` (`n × n`;
 *                      caller frees via ::ls_dense_destroy()).
 * @param out_squarings Optional output receiving the number of squaring steps (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_SINGULAR_MATRIX`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_expm_frechet(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* e, ls_dense_t** out_expm, ls_dense_t** out_frechet, uint32_t* out_squarings);

/**
 * Compute a low-rank Cholesky factor `Z` (`n × r`, `X ≈ Z Zᵀ`) of the large-scale sparse
 * continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using the Extended Krylov
 * Subspace Method (`EKSM`; Simoncini 2007), alternating powers of `A` and `A⁻¹`.
 *
 * @param ctx        GPU execution context.
 * @param a          Large sparse Hurwitz-stable CSR matrix `A` (`n × n`).
 * @param b          Low-rank dense right-hand side factor `B` (`n × p`, `p ≪ n`).
 * @param config     Optional EKSM config (`NULL` uses ::ls_eksm_config_default()).
 * @param out_z      Receives newly allocated low-rank factor `Z` (`n × r`; caller frees via
 *                   ::ls_dense_destroy()).
 * @param out_report Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lyap_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const ls_eksm_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);

/**
 * Compute a low-rank Cholesky factor `Z` (`n × r`, `X ≈ Z Zᵀ`) of the large-scale sparse
 * continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using the Low-Rank Cholesky
 * Factor Alternating Direction Implicit (`LRCF-ADI`) iteration (Li & White 2002; Penzl 2000).
 *
 * @param ctx        GPU execution context.
 * @param a          Large sparse Hurwitz-stable CSR matrix `A` (`n × n`).
 * @param b          Low-rank dense right-hand side factor `B` (`n × p`).
 * @param shifts     Optional host array of `num_shifts` negative real ADI shift parameters
 *                   (`NULL` or `num_shifts == 0` enables automatic Wachspress/Ritz shift generation).
 * @param num_shifts Number of user-supplied shifts in `shifts`.
 * @param config     Optional ADI config (`NULL` uses ::ls_adi_config_default()).
 * @param out_z      Receives newly allocated low-rank factor `Z` (`n × r`; caller frees via
 *                   ::ls_dense_destroy()).
 * @param out_report Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`,
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_lyap_low_rank_adi(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const double* shifts, size_t num_shifts, const ls_adi_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);

/**
 * Compute a factored low-rank approximation `X ≈ Z_A Y Z_Bᵀ` to the large-scale sparse
 * Sylvester equation `A X + X Bᵀ + E Fᵀ = 0` using the two-sided Extended Krylov Subspace
 * Method (`EKSM`; Breiten, Simoncini & Stoll 2016).
 *
 * @param ctx        GPU execution context.
 * @param a          Large sparse CSR matrix `A` (`m × m`).
 * @param b          Large sparse CSR matrix `B` (`n × n`).
 * @param e          Low-rank left factor `E` (`m × p`).
 * @param f          Low-rank right factor `F` (`n × p`).
 * @param config     Optional EKSM config (`NULL` uses ::ls_eksm_config_default()).
 * @param out_za     Receives newly allocated orthonormal left basis `Z_A` (`m × k_a`; caller frees
 *                   via ::ls_dense_destroy()).
 * @param out_y      Receives newly allocated small core matrix `Y` (`k_a × k_b`; caller frees via
 *                   ::ls_dense_destroy()).
 * @param out_zb     Receives newly allocated orthonormal right basis `Z_B` (`n × k_b`; caller frees
 *                   via ::ls_dense_destroy()).
 * @param out_report Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sylvester_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, const ls_dense_t* e, const ls_dense_t* f, const ls_eksm_config_t* config, ls_dense_t** out_za, ls_dense_t** out_y, ls_dense_t** out_zb, ls_low_rank_report_t* out_report);

/* ============================================================================
 * Generic Sparse Operations, Banded & Production Direct Solvers
 * ============================================================================ */

/* Sparse Vectors, Multi-RHS SpSM & SDDMM */

/**
 * Create a single-precision (`f32`) GPU sparse vector storing `nnz` indexed entries in a
 * vector space of ambient length `size`.
 *
 * @param ctx     GPU execution context.
 * @param size    Ambient vector dimension `n`.
 * @param nnz     Number of stored nonzero entries.
 * @param indices Host array of `nnz` 0-based `int32_t` indices (`0 <= indices[k] < size`).
 * @param values  Host array of `nnz` `float` values.
 * @param out_vec Receives newly allocated sparse vector handle (caller frees via
 *                ::ls_sparse_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_vec_create_f32(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const float* values, ls_sparse_vec_t** out_vec);

/**
 * Create a double-precision (`f64`) GPU sparse vector storing `nnz` indexed entries in a
 * vector space of ambient length `size`.
 *
 * @param ctx     GPU execution context.
 * @param size    Ambient vector dimension `n`.
 * @param nnz     Number of stored nonzero entries.
 * @param indices Host array of `nnz` 0-based `int32_t` indices (`0 <= indices[k] < size`).
 * @param values  Host array of `nnz` `double` values.
 * @param out_vec Receives newly allocated sparse vector handle (caller frees via
 *                ::ls_sparse_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_vec_create_f64(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const double* values, ls_sparse_vec_t** out_vec);

/**
 * Destroy a GPU sparse vector handle and release its device buffers.
 *
 * @param vec Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_vec_destroy(ls_sparse_vec_t* vec);

/**
 * Gather elements from a dense GPU vector `y` into the stored positions of sparse vector `x`:
 * `x.values[k] ← y[x.indices[k]]` for `k = 0 .. nnz - 1`.
 *
 * @param ctx GPU execution context.
 * @param y   Source dense vector of length `size`.
 * @param x   Destination sparse vector whose index pattern selects the gathered entries.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gather_vec(const ls_context_t* ctx, const ls_vec_t* y, ls_sparse_vec_t* x);

/**
 * Scatter nonzero values from sparse vector `x` into dense GPU vector `y`:
 * `y[x.indices[k]] ← x.values[k]` for `k = 0 .. nnz - 1` (other entries of `y` are untouched).
 *
 * @param ctx GPU execution context.
 * @param x   Source sparse vector.
 * @param y   Destination dense vector of length `size`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_scatter_vec(const ls_context_t* ctx, const ls_sparse_vec_t* x, ls_vec_t* y);

/**
 * Compute the sparse-dense inner product `∑_{k} x.values[k] * y[x.indices[k]]` (`SpVV`).
 *
 * @param ctx     GPU execution context.
 * @param x       Sparse vector.
 * @param y       Dense vector of matching ambient length and dtype.
 * @param out_val Receives the scalar dot product (widened to `double`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_spvv(const ls_context_t* ctx, const ls_sparse_vec_t* x, const ls_vec_t* y, double* out_val);

/**
 * Compute the sparse-dense scaled addition `y ← α x + β y` (`AXPBY`), scaling `y` by `β`
 * and accumulating `α x.values[k]` into `y[x.indices[k]]`.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param x     Sparse vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output dense vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_spvec_axpby(const ls_context_t* ctx, double alpha, const ls_sparse_vec_t* x, double beta, ls_vec_t* y);

/**
 * Apply a Givens plane rotation `(c, s)` to a sparse vector `x` and dense vector `y` at the
 * nonzero positions of `x`: `[x_i; y_i] ← [c  s; -s  c] [x_i; y_i]`.
 *
 * @param ctx GPU execution context.
 * @param x   Input/output sparse vector.
 * @param y   Input/output dense vector.
 * @param c   Cosine of the rotation angle.
 * @param s   Sine of the rotation angle.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_spvec_rot(const ls_context_t* ctx, ls_sparse_vec_t* x, ls_vec_t* y, double c, double s);

/**
 * Solve a sparse triangular system with multiple dense right-hand sides (`SpSM`):
 * `op(A) X = α B`, where `A` is a square triangular CSR matrix and `B`, `X` are dense
 * `n × nrhs` matrices.
 *
 * @param ctx   GPU execution context.
 * @param a     Square triangular CSR matrix `A`.
 * @param uplo  `LS_LOWER` or `LS_UPPER` triangle of `A`.
 * @param diag  `LS_NON_UNIT` or `LS_UNIT` diagonal.
 * @param trans Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param b     Dense right-hand side matrix `B` (`n × nrhs`).
 * @param x     Dense output solution matrix `X` (`n × nrhs`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_spsm_op(const ls_context_t* ctx, const ls_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_transpose_t trans, double alpha, const ls_dense_t* b, ls_dense_t* x);

/**
 * Solve a complex sparse triangular system with multiple dense right-hand sides (`zSpSM`):
 * `A X = α B`.
 *
 * @param ctx   GPU execution context.
 * @param a     Square triangular complex CSR matrix `A`.
 * @param uplo  `LS_LOWER` or `LS_UPPER` triangle of `A`.
 * @param diag  `LS_NON_UNIT` or `LS_UNIT` diagonal.
 * @param alpha Complex scalar multiplier `α`.
 * @param b     Complex dense right-hand side matrix `B` (`n × nrhs`).
 * @param x     Complex dense output solution matrix `X` (`n × nrhs`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_spsm(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_complex64_t alpha, const ls_complex_dense_t* b, ls_complex_dense_t* x);

/**
 * Sampled Dense-Dense Matrix Multiplication (`SDDMM`):
 * `C ← α (op(A) op(B)) ⊙ spy(C) + β C`,
 * evaluating inner products of rows of `op(A)` and columns of `op(B)` only at the existing
 * sparsity positions of CSR matrix `C` (widely used in graph neural networks, attention,
 * and matrix completion).
 *
 * @param ctx     GPU execution context.
 * @param trans_a Transpose operation on `A`.
 * @param trans_b Transpose operation on `B`.
 * @param alpha   Scalar multiplier `α`.
 * @param a       Left dense matrix `A`.
 * @param b       Right dense matrix `B`.
 * @param beta    Scalar multiplier `β`.
 * @param c       Input/output CSR matrix `C` defining the sampling mask and storing results.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_sddmm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_csr_t* c);

/**
 * Complex Sampled Dense-Dense Matrix Multiplication (`zSDDMM`):
 * `C ← α (op(A) op(B)) ⊙ spy(C) + β C`.
 *
 * @param ctx   GPU execution context.
 * @param op_a  Complex operation (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`) on `A`.
 * @param op_b  Complex operation on `B`.
 * @param alpha Complex scalar multiplier `α`.
 * @param a     Left complex dense matrix `A`.
 * @param b     Right complex dense matrix `B`.
 * @param beta  Complex scalar multiplier `β`.
 * @param c     Input/output complex CSR matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_sddmm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_csr_t* c);

/* Sparse Format Ecosystem (CSC / COO / Dense / Prune / Sort) & Complex Format Parity */

/**
 * Convert a real GPU CSR matrix `A` into Compressed Sparse Column (`CSC`) format.
 *
 * @param ctx     GPU execution context.
 * @param a       Source CSR matrix.
 * @param out_csc Receives newly allocated CSC matrix handle (caller frees via ::ls_csc_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_csc(const ls_context_t* ctx, const ls_csr_t* a, ls_csc_t** out_csc);

/**
 * Convert a real GPU CSC matrix `A` into Compressed Sparse Row (`CSR`) format.
 *
 * @param ctx     GPU execution context.
 * @param a       Source CSC matrix.
 * @param out_csr Receives newly allocated CSR matrix handle (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csc_to_csr(const ls_context_t* ctx, const ls_csc_t* a, ls_csr_t** out_csr);

/**
 * Destroy a GPU CSC matrix handle and release its device buffers.
 *
 * @param a Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_csc_destroy(ls_csc_t* a);

/**
 * Compute the sparse matrix-vector product `y ← α op(A) x + β y` for a real CSC matrix `A`.
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input CSC matrix `A`.
 * @param x     Input vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csc_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Compute the sparse matrix-dense matrix product `C ← α op(A) B + β C` for a real CSC matrix `A`.
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input CSC matrix `A`.
 * @param b     Input dense matrix `B`.
 * @param beta  Scalar multiplier `β`.
 * @param c     Input/output dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csc_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/**
 * Convert a real GPU CSR matrix `A` into Coordinate (`COO`) triplet format.
 *
 * @param ctx     GPU execution context.
 * @param a       Source CSR matrix.
 * @param out_coo Receives newly allocated COO matrix handle (caller frees via ::ls_coo_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_coo(const ls_context_t* ctx, const ls_csr_t* a, ls_coo_t** out_coo);

/**
 * Convert a real GPU COO matrix `A` into Compressed Sparse Row (`CSR`) format.
 *
 * @param ctx     GPU execution context.
 * @param a       Source COO matrix.
 * @param out_csr Receives newly allocated CSR matrix handle (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_coo_to_csr(const ls_context_t* ctx, const ls_coo_t* a, ls_csr_t** out_csr);

/**
 * Destroy a GPU COO matrix handle and release its device buffers.
 *
 * @param a Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_coo_destroy(ls_coo_t* a);

/**
 * Compute the sparse matrix-vector product `y ← α A x + β y` for a real COO matrix `A`.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param a     Input COO matrix `A`.
 * @param x     Input vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_coo_spmv(const ls_context_t* ctx, double alpha, const ls_coo_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Convert a real GPU CSR matrix `A` into a column-major dense matrix.
 *
 * @param ctx       GPU execution context.
 * @param a         Source CSR matrix.
 * @param out_dense Receives newly allocated dense matrix (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_dense(const ls_context_t* ctx, const ls_csr_t* a, ls_dense_t** out_dense);

/**
 * Convert a real dense GPU matrix `A` into CSR format, retaining all entries with `|A_ij| > tol`.
 *
 * @param ctx     GPU execution context.
 * @param a       Source dense matrix.
 * @param tol     Drop threshold (`>= 0.0`; entries with `|A_ij| <= tol` are omitted).
 * @param out_csr Receives newly allocated CSR matrix (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_dense_to_csr(const ls_context_t* ctx, const ls_dense_t* a, double tol, ls_csr_t** out_csr);

/**
 * Convert a complex GPU CSR matrix `A` into a column-major complex dense matrix.
 *
 * @param ctx       GPU execution context.
 * @param a         Source complex CSR matrix.
 * @param out_dense Receives newly allocated complex dense matrix (caller frees via
 *                  ::ls_complex_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_to_dense(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_dense_t** out_dense);

/**
 * Convert a complex dense GPU matrix `A` into complex CSR format, retaining all entries with
 * `|A_ij| > tol`.
 *
 * @param ctx     GPU execution context.
 * @param a       Source complex dense matrix.
 * @param tol     Magnitude drop threshold (`>= 0.0`).
 * @param out_csr Receives newly allocated complex CSR matrix (caller frees via
 *                ::ls_complex_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zdense_to_csr(const ls_context_t* ctx, const ls_complex_dense_t* a, double tol, ls_complex_csr_t** out_csr);

/**
 * Produce a pruned copy of a real CSR matrix `A` by dropping all entries with `|A_ij| <= tol`.
 *
 * @param ctx     GPU execution context.
 * @param a       Source CSR matrix.
 * @param tol     Drop threshold (`>= 0.0`).
 * @param out_csr Receives newly allocated pruned CSR matrix (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_prune(const ls_context_t* ctx, const ls_csr_t* a, double tol, ls_csr_t** out_csr);

/**
 * Produce a copy of a real CSR matrix `A` with column indices sorted in strictly ascending
 * order within every row.
 *
 * @param ctx     GPU execution context.
 * @param a       Source CSR matrix.
 * @param out_csr Receives newly allocated row-sorted CSR matrix (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_sorted_copy(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_csr);

/**
 * Compute the explicit transpose `Aᵀ` (`conj == 0`) or conjugate transpose `Aᴴ` (`conj != 0`)
 * of a complex CSR matrix `A`.
 *
 * @param ctx    GPU execution context.
 * @param a      Source complex CSR matrix (`m × n`).
 * @param conj   Non-zero to conjugate entries (`Aᴴ`), zero for unconjugated transpose (`Aᵀ`).
 * @param out_at Receives newly allocated complex CSR matrix (`n × m`; caller frees via
 *               ::ls_complex_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_transpose(const ls_context_t* ctx, const ls_complex_csr_t* a, int conj, ls_complex_csr_t** out_at);

/**
 * Compute the complex sparse linear combination `C = α A + β B` of two conforming complex
 * CSR matrices.
 *
 * @param ctx   GPU execution context.
 * @param alpha Complex scalar multiplier `α`.
 * @param a     First complex CSR matrix `A`.
 * @param beta  Complex scalar multiplier `β`.
 * @param b     Second complex CSR matrix `B`.
 * @param out_c Receives newly allocated complex CSR matrix `C` (caller frees via
 *              ::ls_complex_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_geam(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, ls_complex64_t beta, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);

/**
 * Compute the complex sparse-sparse matrix product `C = A B` (`zSpGEMM`).
 *
 * @param ctx   GPU execution context.
 * @param a     Left complex CSR matrix `A` (`m × k`).
 * @param b     Right complex CSR matrix `B` (`k × n`).
 * @param out_c Receives newly allocated complex CSR matrix `C` (`m × n`; caller frees via
 *              ::ls_complex_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr_spgemm(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);

/**
 * Convert a complex GPU CSR matrix `A` into complex Compressed Sparse Column (`CSC`) format.
 *
 * @param ctx     GPU execution context.
 * @param a       Source complex CSR matrix.
 * @param out_csc Receives newly allocated complex CSC handle (caller frees via
 *                ::ls_complex_csc_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csc_from_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_csc_t** out_csc);

/**
 * Destroy a complex GPU CSC matrix handle.
 *
 * @param a Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_complex_csc_destroy(ls_complex_csc_t* a);

/**
 * Compute the complex CSC matrix-vector product `y ← α op(A) x + β y`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
 * @param alpha Complex scalar `α`.
 * @param a     Input complex CSC matrix `A`.
 * @param x     Input complex vector `x`.
 * @param beta  Complex scalar `β`.
 * @param y     Input/output complex vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsc_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);

/**
 * Compute the complex CSC matrix-dense matrix product `C ← α op(A) B + β C`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation on `A`.
 * @param alpha Complex scalar `α`.
 * @param a     Input complex CSC matrix `A`.
 * @param b     Input complex dense matrix `B`.
 * @param beta  Complex scalar `β`.
 * @param c     Input/output complex dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsc_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/**
 * Create a single-precision complex (`c32`, split real/imaginary arrays) GPU Block Sparse
 * Row (`BSR`) matrix with uniform `block_size × block_size` dense blocks.
 *
 * @param ctx        GPU execution context.
 * @param mb         Number of block rows (matrix has `mb * block_size` rows).
 * @param nb         Number of block columns (matrix has `nb * block_size` columns).
 * @param block_size Dense block dimension `b >= 1`.
 * @param row_ptr    Host array of `mb + 1` block-row offsets (`nnzb = row_ptr[mb]`).
 * @param col_ind    Host array of `nnzb` 0-based block-column indices.
 * @param re         Host array of `nnzb * block_size * block_size` real parts (`float`).
 * @param im         Host array of `nnzb * block_size * block_size` imaginary parts (`float`).
 * @param out_bsr    Receives newly allocated complex BSR handle (caller frees via
 *                   ::ls_complex_bsr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_bsr_create_f32(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_bsr_t** out_bsr);

/**
 * Create a double-precision complex (`c64`, split real/imaginary arrays) GPU Block Sparse
 * Row (`BSR`) matrix with uniform `block_size × block_size` dense blocks.
 *
 * @param ctx        GPU execution context.
 * @param mb         Number of block rows.
 * @param nb         Number of block columns.
 * @param block_size Dense block dimension `b >= 1`.
 * @param row_ptr    Host array of `mb + 1` block-row offsets (`nnzb = row_ptr[mb]`).
 * @param col_ind    Host array of `nnzb` 0-based block-column indices.
 * @param re         Host array of `nnzb * block_size * block_size` real parts (`double`).
 * @param im         Host array of `nnzb * block_size * block_size` imaginary parts (`double`).
 * @param out_bsr    Receives newly allocated complex BSR handle (caller frees via
 *                   ::ls_complex_bsr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_bsr_create_f64(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_bsr_t** out_bsr);

/**
 * Destroy a complex GPU BSR matrix handle.
 *
 * @param a Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_complex_bsr_destroy(ls_complex_bsr_t* a);

/**
 * Compute the complex BSR matrix-vector product `y ← α op(A) x + β y`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation on `A`.
 * @param alpha Complex scalar `α`.
 * @param a     Input complex BSR matrix `A`.
 * @param x     Input complex vector `x`.
 * @param beta  Complex scalar `β`.
 * @param y     Input/output complex vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zbsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);

/**
 * Compute the complex BSR matrix-dense matrix product `C ← α op(A) B + β C`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation on `A`.
 * @param alpha Complex scalar `α`.
 * @param a     Input complex BSR matrix `A`.
 * @param b     Input complex dense matrix `B`.
 * @param beta  Complex scalar `β`.
 * @param c     Input/output complex dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zbsr_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/**
 * Create a single-precision complex (`c32`) GPU 64-bit indexed CSR matrix from split real
 * and imaginary arrays.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param nnz     Number of stored nonzeros.
 * @param row_ptr Host array of `nrows + 1` `int64_t` offsets.
 * @param col_ind Host array of `nnz` `int64_t` column indices.
 * @param re      Host array of `nnz` real parts (`float`).
 * @param im      Host array of `nnz` imaginary parts (`float`).
 * @param out_csr Receives newly allocated complex 64-bit CSR handle (caller frees via
 *                ::ls_complex_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const float* re, const float* im, ls_complex_csr64_t** out_csr);

/**
 * Create a double-precision complex (`c64`) GPU 64-bit indexed CSR matrix from split real
 * and imaginary arrays.
 *
 * @param ctx     GPU execution context.
 * @param nrows   Number of rows.
 * @param ncols   Number of columns.
 * @param nnz     Number of stored nonzeros.
 * @param row_ptr Host array of `nrows + 1` `int64_t` offsets.
 * @param col_ind Host array of `nnz` `int64_t` column indices.
 * @param re      Host array of `nnz` real parts (`double`).
 * @param im      Host array of `nnz` imaginary parts (`double`).
 * @param out_csr Receives newly allocated complex 64-bit CSR handle (caller frees via
 *                ::ls_complex_csr64_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_complex_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const double* re, const double* im, ls_complex_csr64_t** out_csr);

/**
 * Destroy a complex 64-bit GPU CSR matrix handle.
 *
 * @param a Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_complex_csr64_destroy(ls_complex_csr64_t* a);

/**
 * Compute the complex 64-bit CSR matrix-vector product `y ← α op(A) x + β y`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation on `A`.
 * @param alpha Complex scalar `α`.
 * @param a     Input complex 64-bit CSR matrix `A`.
 * @param x     Input complex vector `x`.
 * @param beta  Complex scalar `β`.
 * @param y     Input/output complex vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr64_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);

/**
 * Compute the complex 64-bit CSR matrix-dense matrix product `C ← α op(A) B + β C`.
 *
 * @param ctx   GPU execution context.
 * @param op    Complex operation on `A`.
 * @param alpha Complex scalar `α`.
 * @param a     Input complex 64-bit CSR matrix `A`.
 * @param b     Input complex dense matrix `B`.
 * @param beta  Complex scalar `β`.
 * @param c     Input/output complex dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zcsr64_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/* GPU Banded Direct Solvers (Tridiagonal & Pentadiagonal) */

/**
 * Solve a real tridiagonal system `T x = b` of order `m` without pivoting using parallel
 * cyclic reduction / Thomas elimination (suitable for diagonally dominant or SPD systems;
 * cuSPARSE `gtsv2_nopivot` parity).
 *
 * @param ctx GPU execution context.
 * @param m   System dimension `m`.
 * @param dl  Lower sub-diagonal vector of length `m` (`dl[0]` unused).
 * @param d   Main diagonal vector of length `m`.
 * @param du  Upper super-diagonal vector of length `m` (`du[m-1]` unused).
 * @param x   Right-hand side `b` on entry, overwritten in place with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);

/**
 * Solve a strided batch of `batch_count` independent real tridiagonal systems of order `m`
 * without pivoting (`gtsv2StridedBatch_nopivot` parity; ideal for ADI PDE sweeps).
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each tridiagonal system.
 * @param dl           Packed lower diagonals (length `>= (batch_count - 1) * batch_stride + m`).
 * @param d            Packed main diagonals.
 * @param du           Packed upper diagonals.
 * @param x            Packed right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of tridiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);

/**
 * Solve a general real tridiagonal system `T x = b` of order `m` with partial pivoting for
 * numerical stability on non-diagonally-dominant systems (cuSPARSE `gtsv2` parity).
 *
 * @param ctx GPU execution context.
 * @param m   System dimension `m`.
 * @param dl  Lower sub-diagonal vector of length `m` (`dl[0]` unused).
 * @param d   Main diagonal vector of length `m`.
 * @param du  Upper super-diagonal vector of length `m` (`du[m-1]` unused).
 * @param x   Right-hand side `b` on entry, overwritten in place with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gtsv2(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);

/**
 * Solve a strided batch of `batch_count` general real tridiagonal systems of order `m`
 * with partial pivoting.
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each tridiagonal system.
 * @param dl           Packed lower diagonals.
 * @param d            Packed main diagonals.
 * @param du           Packed upper diagonals.
 * @param x            Packed right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of tridiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);

/**
 * Solve a complex tridiagonal system `T x = b` of order `m` without pivoting.
 *
 * @param ctx GPU execution context.
 * @param m   System dimension `m`.
 * @param dl  Complex lower sub-diagonal vector of length `m`.
 * @param d   Complex main diagonal vector of length `m`.
 * @param du  Complex upper super-diagonal vector of length `m`.
 * @param x   Complex right-hand side `b` on entry, overwritten with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);

/**
 * Solve a strided batch of `batch_count` complex tridiagonal systems of order `m` without
 * pivoting.
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each tridiagonal system.
 * @param dl           Packed complex lower diagonals.
 * @param d            Packed complex main diagonals.
 * @param du           Packed complex upper diagonals.
 * @param x            Packed complex right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of tridiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);

/**
 * Solve a general complex tridiagonal system `T x = b` of order `m` with partial pivoting.
 *
 * @param ctx GPU execution context.
 * @param m   System dimension `m`.
 * @param dl  Complex lower sub-diagonal vector of length `m`.
 * @param d   Complex main diagonal vector of length `m`.
 * @param du  Complex upper super-diagonal vector of length `m`.
 * @param x   Complex right-hand side `b` on entry, overwritten with solution `x` on exit.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgtsv2(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);

/**
 * Solve a strided batch of `batch_count` general complex tridiagonal systems of order `m`
 * with partial pivoting.
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each tridiagonal system.
 * @param dl           Packed complex lower diagonals.
 * @param d            Packed complex main diagonals.
 * @param du           Packed complex upper diagonals.
 * @param x            Packed complex right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of tridiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);

/**
 * Solve a strided batch of `batch_count` real pentadiagonal linear systems of order `m`
 * (diagonals at offsets `-2, -1, 0, +1, +2`; cuSPARSE `gpsvInterleavedBatch` / `gpsv` parity).
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each pentadiagonal system.
 * @param ds           Packed second lower sub-diagonals (offset `-2`; first 2 entries per slice unused).
 * @param dl           Packed first lower sub-diagonals (offset `-1`; first entry per slice unused).
 * @param d            Packed main diagonals (offset `0`).
 * @param du           Packed first upper super-diagonals (offset `+1`; last entry per slice unused).
 * @param dw           Packed second upper super-diagonals (offset `+2`; last 2 entries per slice unused).
 * @param x            Packed right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of pentadiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* ds, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, const ls_vec_t* dw, ls_vec_t* x, size_t batch_count, size_t batch_stride);

/**
 * Solve a strided batch of `batch_count` complex pentadiagonal linear systems of order `m`.
 *
 * @param ctx          GPU execution context.
 * @param m            Order of each pentadiagonal system.
 * @param ds           Packed complex second lower sub-diagonals (offset `-2`).
 * @param dl           Packed complex first lower sub-diagonals (offset `-1`).
 * @param d            Packed complex main diagonals (offset `0`).
 * @param du           Packed complex first upper super-diagonals (offset `+1`).
 * @param dw           Packed complex second upper super-diagonals (offset `+2`).
 * @param x            Packed complex right-hand sides on entry, overwritten with solutions on exit.
 * @param batch_count  Number of pentadiagonal systems in the batch.
 * @param batch_stride Element stride between consecutive systems (`>= m`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_zgpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* ds, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, const ls_complex_vec_t* dw, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);

/* Direct Solver Diagnostics, Shifted Refactorization, Built-in IR & Takahashi Selected Inverse */

/**
 * Query estimated host and device memory footprints for an analyzed sparse Cholesky solver
 * (cuDSS `MEMORY_ESTIMATES` parity).
 *
 * @param ctx     GPU execution context.
 * @param solver  Analyzed sparse Cholesky solver handle.
 * @param out_est Output struct populated with permanent, peak, and hybrid memory estimates in bytes.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_cholesky_memory_estimates(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_memory_estimate_t* out_est);

/**
 * Query the number of stored nonzeros `nnz(L)` in the symbolic/numeric sparse Cholesky factor.
 *
 * @param ctx     GPU execution context.
 * @param solver  Analyzed sparse Cholesky solver handle.
 * @param out_nnz Receives `nnz(L)`.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_cholesky_factor_nnz(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, size_t* out_nnz);

/**
 * Extract the diagonal vector `diag(L)` of a factorized sparse Cholesky solver.
 *
 * @param ctx      GPU execution context.
 * @param solver   Factorized sparse Cholesky solver handle.
 * @param out_diag Receives newly allocated vector containing `diag(L)` (caller frees via
 *                 ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if not factorized, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_extract_diag(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag);

/**
 * Compute the log-determinant `log det(A) = 2 ∑ log(L_ii)` from a factorized sparse Cholesky
 * solver in `O(n)` time without overflow.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse Cholesky solver handle.
 * @param out_logdet Output struct populated with `log_abs_det` and `sign = +1`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_logdet(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_logdet_result_t* out_logdet);

/**
 * Compute the exact diagonal of the inverse `diag(A⁻¹)` from a factorized sparse Cholesky
 * solver using the Takahashi recursion (Takahashi, Fagan & Chin 1973; Erisman & Tinney 1975)
 * at cost comparable to a single factorization (used for marginal variances in Gaussian
 * processes, GMRFs, and uncertainty quantification).
 *
 * @param ctx          GPU execution context.
 * @param solver       Factorized sparse Cholesky solver handle.
 * @param out_diag_inv Receives newly allocated vector containing `diag(A⁻¹)` in original
 *                     matrix ordering (caller frees via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag_inv);

/**
 * Factorize the diagonally shifted SPD matrix `A + σ I` reusing the existing symbolic analysis
 * in `solver` without modifying `A` (ideal for Levenberg-Marquardt, shift-and-invert, and
 * Tikhonov regularization).
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed sparse Cholesky solver handle.
 * @param a      Original sparse CSR matrix `A`.
 * @param sigma  Scalar diagonal shift `σ`.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, double sigma);

/**
 * Factorize the vector-shifted SPD matrix `A + diag(d_shift)` reusing the existing symbolic
 * analysis in `solver` (ideal for interior-point methods and diagonally scaled LM).
 *
 * @param ctx     GPU execution context.
 * @param solver  Analyzed sparse Cholesky solver handle.
 * @param a       Original sparse CSR matrix `A`.
 * @param d_shift Vector of length `n` added to the main diagonal of `A`.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted_diag(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* d_shift);

/**
 * Solve `A x = b` with built-in iterative refinement using a factorized sparse Cholesky
 * solver, computing residuals against the original matrix `A` to restore full backward
 * accuracy.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse Cholesky solver handle.
 * @param a          Original CSR matrix `A`.
 * @param b          Right-hand side vector `b`.
 * @param x          Output refined solution vector `x`.
 * @param config     Optional IR config (`NULL` uses ::ls_ir_config_default()).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_solve_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

/**
 * Solve `A X = B` for multiple dense right-hand sides with built-in iterative refinement
 * using a factorized sparse Cholesky solver.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse Cholesky solver handle.
 * @param a          Original CSR matrix `A`.
 * @param b          Dense right-hand side matrix `B` (`n × nrhs`).
 * @param x          Dense output refined solution matrix `X` (`n × nrhs`).
 * @param config     Optional IR config (`NULL` uses ::ls_ir_config_default()).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_cholesky_solve_mat_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_dense_t* b, ls_dense_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

/**
 * Query estimated host and device memory footprints for an analyzed sparse `L D Lᵀ` solver.
 *
 * @param ctx     GPU execution context.
 * @param solver  Analyzed sparse `LDLᵀ` solver handle.
 * @param out_est Output struct populated with memory estimates in bytes.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_ldlt_memory_estimates(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_memory_estimate_t* out_est);

/**
 * Query the number of stored nonzeros `nnz(L)` in an analyzed/factorized sparse `L D Lᵀ` solver.
 *
 * @param ctx     GPU execution context.
 * @param solver  Sparse `LDLᵀ` solver handle.
 * @param out_nnz Receives `nnz(L)`.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_ldlt_factor_nnz(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, size_t* out_nnz);

/**
 * Compute `(log |det(A)|, sign(det(A)))` from the 1×1 and 2×2 block-diagonal factor `D` of a
 * factorized sparse `L D Lᵀ` solver.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse `LDLᵀ` solver handle.
 * @param out_logdet Output struct populated with `log_abs_det` and `sign` (`-1`, `0`, or `+1`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_logdet(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_logdet_result_t* out_logdet);

/**
 * Compute the exact diagonal of the inverse `diag(A⁻¹)` from a factorized sparse `L D Lᵀ`
 * solver via the Takahashi selected-inversion recursion.
 *
 * @param ctx          GPU execution context.
 * @param solver       Factorized sparse `LDLᵀ` solver handle.
 * @param out_diag_inv Receives newly allocated vector containing `diag(A⁻¹)` (caller frees
 *                     via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_vec_t** out_diag_inv);

/**
 * Factorize the shifted symmetric matrix `A + σ I` via sparse `L D Lᵀ` reusing the existing
 * symbolic analysis, and optionally return the exact inertia (useful for Sylvester's law
 * eigenvalue counting / spectrum slicing).
 *
 * @param ctx         GPU execution context.
 * @param solver      Analyzed sparse `LDLᵀ` solver handle.
 * @param a           Original symmetric CSR matrix `A`.
 * @param sigma       Scalar diagonal shift `σ`.
 * @param out_inertia Optional output receiving inertia of `A + σ I` (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_factorize_shifted(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, double sigma, ls_inertia_t* out_inertia);

/**
 * Solve `A x = b` with built-in iterative refinement using a factorized sparse `L D Lᵀ` solver.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse `LDLᵀ` solver handle.
 * @param a          Original symmetric CSR matrix `A`.
 * @param b          Right-hand side vector `b`.
 * @param x          Output refined solution vector `x`.
 * @param config     Optional IR config (`NULL` uses ::ls_ir_config_default()).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_ldlt_solve_refined(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

/**
 * Query estimated host and device memory footprints for an analyzed sparse LU solver.
 *
 * @param ctx     GPU execution context.
 * @param solver  Analyzed sparse LU solver handle.
 * @param out_est Output struct populated with memory estimates in bytes.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_lu_memory_estimates(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_memory_estimate_t* out_est);

/**
 * Query the total number of stored nonzeros `nnz(L) + nnz(U)` in a sparse LU solver.
 *
 * @param ctx     GPU execution context.
 * @param solver  Sparse LU solver handle.
 * @param out_nnz Receives `nnz(L) + nnz(U)`.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sparse_lu_factor_nnz(const ls_context_t* ctx, const ls_sparse_lu_t* solver, size_t* out_nnz);

/**
 * Extract the diagonal vector `diag(U)` of a factorized sparse LU solver.
 *
 * @param ctx      GPU execution context.
 * @param solver   Factorized sparse LU solver handle.
 * @param out_diag Receives newly allocated vector containing `diag(U)` (caller frees via
 *                 ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_extract_diag(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_vec_t** out_diag);

/**
 * Compute `(log |det(A)|, sign(det(A)))` from `diag(U)` and the permutation parities of a
 * factorized sparse LU solver.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse LU solver handle.
 * @param out_logdet Output struct populated with `log_abs_det` and `sign`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_logdet(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_logdet_result_t* out_logdet);

/**
 * Factorize the diagonally shifted matrix `A + σ I` via sparse LU reusing the existing
 * symbolic structure in `solver`.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed sparse LU solver handle.
 * @param a      Original sparse CSR matrix `A`.
 * @param sigma  Scalar diagonal shift `σ`.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_factorize_shifted(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, double sigma);

/**
 * Solve `A x = b` with built-in iterative refinement using a factorized sparse LU solver.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized sparse LU solver handle.
 * @param a          Original sparse CSR matrix `A`.
 * @param b          Right-hand side vector `b`.
 * @param x          Output refined solution vector `x`.
 * @param config     Optional IR config (`NULL` uses ::ls_ir_config_default()).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_lu_solve_refined(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

/* Schur Complement, Batched Direct Solvers & Hybrid Out-of-Core Cholesky */

/**
 * Perform symbolic analysis for partial sparse elimination computing the Schur complement
 * `S = A_SS - A_SI A_II⁻¹ A_IS` over the designated interface/Schur degrees of freedom
 * `schur_indices` (used in substructuring, domain decomposition, and bundle adjustment).
 *
 * @param ctx           GPU execution context.
 * @param a             Square sparse CSR matrix `A` (`n × n`).
 * @param schur_indices Host array of `num_schur` distinct 0-based DOF indices belonging to `S`.
 * @param num_schur     Number of Schur-complement variables `|S|`.
 * @param kind          Interior factorization type (`LS_SCHUR_CHOLESKY`, `LS_SCHUR_LDLT`, or `LS_SCHUR_LU`).
 * @param ordering      Fill-reducing ordering for the interior block `A_II`.
 * @param out_solver    Receives newly allocated Schur solver handle (caller frees via
 *                      ::ls_sparse_schur_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_analyze(const ls_context_t* ctx, const ls_csr_t* a, const size_t* schur_indices, size_t num_schur, ls_schur_factor_kind_t kind, ls_ordering_t ordering, ls_sparse_schur_t** out_solver);

/**
 * Factorize the interior block `A_II` and assemble the Schur complement
 * `S = A_SS - A_SI A_II⁻¹ A_IS` numerically.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed Schur solver handle.
 * @param a      Sparse CSR matrix `A` matching the analyzed sparsity pattern.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_SINGULAR_MATRIX`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_factorize(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_csr_t* a);

/**
 * Retrieve the assembled Schur complement `S` as a dense `|S| × |S|` GPU matrix.
 *
 * @param ctx       GPU execution context.
 * @param solver    Factorized Schur solver handle.
 * @param out_schur Receives newly allocated dense matrix `S` (caller frees via
 *                  ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_complement_dense(const ls_context_t* ctx, const ls_sparse_schur_t* solver, ls_dense_t** out_schur);

/**
 * Retrieve the assembled Schur complement `S` as a sparse CSR matrix, pruning entries with
 * `|S_ij| <= tol`.
 *
 * @param ctx       GPU execution context.
 * @param solver    Factorized Schur solver handle.
 * @param tol       Drop tolerance (`>= 0.0`).
 * @param out_schur Receives newly allocated CSR matrix `S` (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_complement_csr(const ls_context_t* ctx, const ls_sparse_schur_t* solver, double tol, ls_csr_t** out_schur);

/**
 * Perform forward Schur elimination on a full right-hand side `b = [b_I; b_S]`, returning
 * the reduced right-hand side `b̃_S = b_S - A_SI A_II⁻¹ b_I` of length `|S|`.
 *
 * @param ctx       GPU execution context.
 * @param solver    Factorized Schur solver handle.
 * @param b         Full right-hand side vector `b` of length `n`.
 * @param out_rhs_s Receives newly allocated reduced RHS vector `b̃_S` of length `|S|` (caller
 *                  frees via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_forward_eliminate(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, ls_vec_t** out_rhs_s);

/**
 * Back-substitute a solved Schur interface vector `x_S` (satisfying `S x_S = b̃_S`) to
 * recover the complete solution `x_full = [A_II⁻¹ (b_I - A_IS x_S); x_S]`.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized Schur solver handle.
 * @param b      Full right-hand side vector `b` of length `n`.
 * @param x_s    Solved Schur interface vector `x_S` of length `|S|`.
 * @param x_full Pre-allocated output vector of length `n` receiving the full solution `x`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sparse_schur_back_substitute(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, const ls_vec_t* x_s, ls_vec_t* x_full);

/**
 * Destroy a sparse Schur complement solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sparse_schur_destroy(ls_sparse_schur_t* solver);

/**
 * Perform shared symbolic analysis for a uniform batch of `batch_size` SPD sparse matrices
 * sharing the sparsity pattern of `template_mat` (cuDSS uniform batch parity).
 *
 * @param ctx          GPU execution context.
 * @param template_mat Template SPD CSR matrix defining the shared sparsity structure.
 * @param batch_size   Number of systems in the batch.
 * @param ordering     Fill-reducing ordering strategy.
 * @param out_solver   Receives newly allocated batched Cholesky handle (caller frees via
 *                     ::ls_batched_sparse_cholesky_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, ls_batched_sparse_cholesky_t** out_solver);

/**
 * Query whether a batched sparse Cholesky handle is executing on the fused GPU uniform-batch
 * fast path (`*out_flag = 1`) or the fallback per-instance path (`*out_flag = 0`).
 *
 * @param ctx      GPU execution context.
 * @param solver   Batched sparse Cholesky handle.
 * @param out_flag Receives `1` if GPU uniform-batch kernels are active, `0` otherwise.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_is_gpu_uniform(const ls_context_t* ctx, const ls_batched_sparse_cholesky_t* solver, int* out_flag);

/**
 * Numerically factorize a uniform batch of `batch_size` SPD CSR matrices given as an array
 * of handles.
 *
 * @param ctx        GPU execution context.
 * @param solver     Analyzed batched sparse Cholesky handle.
 * @param matrices   Host array of `batch_size` CSR matrix pointers sharing the analyzed pattern.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_csr_t* const* matrices, size_t batch_size);

/**
 * Numerically factorize a uniform batch of SPD sparse matrices whose nonzero values are
 * packed contiguously into a single GPU vector of length `batch_size * nnz`.
 *
 * @param ctx           GPU execution context.
 * @param solver        Analyzed batched sparse Cholesky handle.
 * @param packed_values Contiguous GPU vector containing `batch_size` slices of `nnz` values.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_values);

/**
 * Solve a uniform batch of factorized SPD sparse systems with right-hand sides and outputs
 * packed contiguously in GPU vectors of length `batch_size * n`.
 *
 * @param ctx      GPU execution context.
 * @param solver   Factorized batched sparse Cholesky handle.
 * @param packed_b Contiguous GPU vector of `batch_size` RHS vectors (length `batch_size * n`).
 * @param packed_x Contiguous output GPU vector receiving `batch_size` solutions.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_solve_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_b, ls_vec_t* packed_x);

/**
 * Solve a uniform batch of `batch_size` factorized SPD sparse systems given as arrays of
 * vector handles.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized batched sparse Cholesky handle.
 * @param rhs        Host array of `batch_size` right-hand side vector handles.
 * @param x          Host array of `batch_size` output solution vector handles.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_cholesky_solve_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);

/**
 * Destroy a batched sparse Cholesky solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_batched_sparse_cholesky_destroy(ls_batched_sparse_cholesky_t* solver);

/**
 * Perform shared symbolic analysis for a uniform batch of `batch_size` symmetric indefinite
 * sparse matrices sharing the sparsity pattern of `template_mat`.
 *
 * @param ctx          GPU execution context.
 * @param template_mat Template symmetric CSR matrix.
 * @param batch_size   Number of systems in the batch.
 * @param ordering     Fill-reducing ordering strategy.
 * @param config       Optional `LDLᵀ` config (`NULL` uses ::ls_ldlt_config_default()).
 * @param out_solver   Receives newly allocated batched `LDLᵀ` handle (caller frees via
 *                     ::ls_batched_sparse_ldlt_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_ldlt_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_batched_sparse_ldlt_t** out_solver);

/**
 * Numerically factorize a uniform batch of `batch_size` symmetric indefinite CSR matrices.
 *
 * @param ctx        GPU execution context.
 * @param solver     Analyzed batched sparse `LDLᵀ` handle.
 * @param matrices   Host array of `batch_size` symmetric CSR matrix pointers.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_ldlt_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_csr_t* const* matrices, size_t batch_size);

/**
 * Solve a uniform batch of `batch_size` factorized symmetric indefinite sparse systems.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized batched sparse `LDLᵀ` handle.
 * @param rhs        Host array of `batch_size` right-hand side vector handles.
 * @param x          Host array of `batch_size` output solution vector handles.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_ldlt_solve_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);

/**
 * Destroy a batched sparse `L D Lᵀ` solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_batched_sparse_ldlt_destroy(ls_batched_sparse_ldlt_t* solver);

/**
 * Perform shared symbolic analysis for a uniform batch of `batch_size` general nonsymmetric
 * sparse matrices sharing the sparsity pattern of `template_mat`.
 *
 * @param ctx          GPU execution context.
 * @param template_mat Template general CSR matrix.
 * @param batch_size   Number of systems in the batch.
 * @param config       Optional sparse LU config (`NULL` uses ::ls_sparse_lu_config_default()).
 * @param out_solver   Receives newly allocated batched LU handle (caller frees via
 *                     ::ls_batched_sparse_lu_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_lu_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, const ls_sparse_lu_config_t* config, ls_batched_sparse_lu_t** out_solver);

/**
 * Numerically factorize a uniform batch of `batch_size` general nonsymmetric CSR matrices.
 *
 * @param ctx        GPU execution context.
 * @param solver     Analyzed batched sparse LU handle.
 * @param matrices   Host array of `batch_size` CSR matrix pointers.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_lu_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_csr_t* const* matrices, size_t batch_size);

/**
 * Solve a uniform batch of `batch_size` factorized general nonsymmetric sparse systems.
 *
 * @param ctx        GPU execution context.
 * @param solver     Factorized batched sparse LU handle.
 * @param rhs        Host array of `batch_size` right-hand side vector handles.
 * @param x          Host array of `batch_size` output solution vector handles.
 * @param batch_size Must match the analyzed batch size.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_batched_sparse_lu_solve_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);

/**
 * Destroy a batched sparse LU solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_batched_sparse_lu_destroy(ls_batched_sparse_lu_t* solver);

/**
 * Perform symbolic analysis for hybrid CPU-RAM / GPU-VRAM out-of-core supernodal sparse
 * Cholesky factorization (cuDSS hybrid memory mode parity), enabling factorizations whose
 * factor `L` exceeds device VRAM by paging supernodes between host and device memory.
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD CSR matrix `A`.
 * @param ordering   Fill-reducing ordering strategy.
 * @param config     Optional hybrid memory budget config (`NULL` uses
 *                   ::ls_hybrid_memory_config_default()).
 * @param out_solver Receives newly allocated hybrid Cholesky handle (caller frees via
 *                   ::ls_hybrid_sparse_cholesky_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hybrid_sparse_cholesky_analyze(const ls_context_t* ctx, const ls_csr_t* a, ls_ordering_t ordering, const ls_hybrid_memory_config_t* config, ls_hybrid_sparse_cholesky_t** out_solver);

/**
 * Numerically factorize `A` using the hybrid out-of-core GPU/host sparse Cholesky solver.
 *
 * @param ctx    GPU execution context.
 * @param solver Analyzed hybrid Cholesky handle.
 * @param a      SPD CSR matrix `A` matching the analyzed sparsity pattern.
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hybrid_sparse_cholesky_factorize(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_csr_t* a);

/**
 * Solve `A x = b` using a factorized hybrid out-of-core sparse Cholesky solver, streaming
 * paged supernodes onto the GPU as needed.
 *
 * @param ctx    GPU execution context.
 * @param solver Factorized hybrid Cholesky handle.
 * @param b      Right-hand side vector `b`.
 * @param x      Output solution vector `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hybrid_sparse_cholesky_solve(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);

/**
 * Retrieve memory-residency and paging statistics (device-resident vs. host-resident
 * supernodes and bytes transferred) for a hybrid out-of-core sparse Cholesky solver.
 *
 * @param ctx       GPU execution context.
 * @param solver    Hybrid Cholesky handle.
 * @param out_stats Output stats struct to populate.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_hybrid_sparse_cholesky_stats(const ls_context_t* ctx, const ls_hybrid_sparse_cholesky_t* solver, ls_hybrid_stats_t* out_stats);

/**
 * Destroy a hybrid out-of-core sparse Cholesky solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_hybrid_sparse_cholesky_destroy(ls_hybrid_sparse_cholesky_t* solver);

/* ============================================================================
 * Specialized GPU Sparse Formats (SELL-C-sigma, Blocked-ELL) &
 *          Overlapping Domain Decomposition (Additive Schwarz)
 * ============================================================================ */

/**
 * Configuration parameters for the Sliced ELLPACK (`SELL-C-σ`) GPU sparse matrix format
 * (Kreutzer et al. 2014).
 */
typedef struct ls_sellcs_config {
    size_t slice_size; /**< Number of rows per warp/SIMD slice `C` (typically 32 on NVIDIA GPUs). */
    size_t sigma;      /**< Row-sorting window size `σ` (multiple of `slice_size`; `1` disables sorting). */
} ls_sellcs_config_t;

/** Overlapping Schwarz domain-decomposition aggregation variant. */
typedef int32_t ls_schwarz_variant_t;
/** Restricted Additive Schwarz (`RAS`; Cai & Sarkis 1999) — generally faster convergence than AS. */
#define LS_SCHWARZ_RESTRICTED      ((ls_schwarz_variant_t)0)
/** Standard symmetric Additive Schwarz (`AS`) — preserves symmetry for SPD systems with PCG. */
#define LS_SCHWARZ_ADDITIVE        ((ls_schwarz_variant_t)1)
/** Partition-of-unity weighted Additive Schwarz (`AS` scaled by overlap multiplicity). */
#define LS_SCHWARZ_SCALED_ADDITIVE ((ls_schwarz_variant_t)2)

/** Local subdomain direct solver selection for Additive Schwarz. */
typedef int32_t ls_local_solver_kind_t;
/** Automatically choose Cholesky for symmetric patterns or LU for general matrices. */
#define LS_LOCAL_SOLVER_AUTO       ((ls_local_solver_kind_t)0)
/** Force sparse/dense Cholesky factorization on each local subdomain block. */
#define LS_LOCAL_SOLVER_CHOLESKY   ((ls_local_solver_kind_t)1)
/** Force sparse/dense LU factorization on each local subdomain block. */
#define LS_LOCAL_SOLVER_LU         ((ls_local_solver_kind_t)2)

/** Second-level coarse-space correction strategy for scalable two-level Schwarz. */
typedef int32_t ls_coarse_space_kind_t;
/** One-level overlapping Schwarz (no coarse-space correction). */
#define LS_COARSE_NONE             ((ls_coarse_space_kind_t)0)
/** Nicolaides piecewise-constant coarse space (1 mode per subdomain; Nicolaides 1987). */
#define LS_COARSE_NICOLAIDES       ((ls_coarse_space_kind_t)1)
/** GenEO / local spectral coarse space using lowest generalized eigenmodes per subdomain. */
#define LS_COARSE_SPECTRAL         ((ls_coarse_space_kind_t)2)
/** Schur-complement interface coarse space coupled across subdomain boundaries. */
#define LS_COARSE_SCHUR_INTERFACE  ((ls_coarse_space_kind_t)3)

/**
 * Configuration for the overlapping Additive Schwarz / Restricted Additive Schwarz
 * domain-decomposition preconditioner (Toselli & Widlund 2005).
 */
typedef struct ls_schwarz_config {
    size_t                 num_subdomains;             /**< Number of graph-partitioned subdomains `N_s` (`0` selects automatically). */
    size_t                 overlap;                    /**< Algebraic overlap depth `δ` in graph hops (`0` = block Jacobi). */
    ls_schwarz_variant_t   variant;                    /**< `LS_SCHWARZ_RESTRICTED`, `LS_SCHWARZ_ADDITIVE`, or `LS_SCHWARZ_SCALED_ADDITIVE`. */
    ls_local_solver_kind_t local_solver;               /**< Local subdomain factorization method. */
    ls_coarse_space_kind_t coarse_space;               /**< Optional second-level coarse space for mesh-independent convergence. */
    size_t                 coarse_modes_per_subdomain; /**< Number of eigenmodes per subdomain when `coarse_space == LS_COARSE_SPECTRAL`. */
    int                    multiplicative_coarse;      /**< Non-zero for hybrid multiplicative coarse correction, zero for additive. */
    int                    use_gpu_batched;            /**< Non-zero to solve local subdomain blocks concurrently via GPU batched kernels. */
} ls_schwarz_config_t;

/**
 * Return default `SELL-C-σ` format configuration (`slice_size = 32`, `sigma = 256`).
 *
 * @return Default `ls_sellcs_config_t` value.
 */
LS_API ls_sellcs_config_t  ls_sellcs_config_default(void);

/**
 * Return default two-level overlapping Schwarz preconditioner configuration.
 *
 * @return Default `ls_schwarz_config_t` value.
 */
LS_API ls_schwarz_config_t ls_schwarz_config_default(void);

/* SELL-C-sigma Sparse Matrix Format */

/**
 * Convert a real GPU CSR matrix `A` into Sliced ELLPACK (`SELL-C-σ`) format for coalesced,
 * low-divergence GPU `SpMV`/`SpMM` (Kreutzer et al. 2014).
 *
 * @param ctx      GPU execution context.
 * @param a        Source CSR matrix.
 * @param config   Optional `SELL-C-σ` config (`NULL` uses ::ls_sellcs_config_default()).
 * @param out_sell Receives newly allocated `SELL-C-σ` handle (caller frees via
 *                 ::ls_sellcs_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_sellcs(const ls_context_t* ctx, const ls_csr_t* a, const ls_sellcs_config_t* config, ls_sellcs_t** out_sell);

/**
 * Convert a `SELL-C-σ` matrix back into standard CSR format (undoing any `σ`-window row
 * permutation).
 *
 * @param ctx     GPU execution context.
 * @param sell    Source `SELL-C-σ` matrix.
 * @param out_csr Receives newly allocated CSR matrix (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sellcs_to_csr(const ls_context_t* ctx, const ls_sellcs_t* sell, ls_csr_t** out_csr);

/**
 * Query dimensions, nonzero count, and padding overhead (`stored_entries / nnz >= 1.0`)
 * of a `SELL-C-σ` matrix.
 *
 * @param ctx            GPU execution context.
 * @param sell           `SELL-C-σ` matrix handle.
 * @param out_nrows      Optional output receiving row count (`NULL` ignored).
 * @param out_ncols      Optional output receiving column count (`NULL` ignored).
 * @param out_nnz        Optional output receiving logical nonzero count (`NULL` ignored).
 * @param out_fill_ratio Optional output receiving storage padding ratio `>= 1.0` (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_sellcs_info(const ls_context_t* ctx, const ls_sellcs_t* sell, size_t* out_nrows, size_t* out_ncols, size_t* out_nnz, double* out_fill_ratio);

/**
 * Destroy a `SELL-C-σ` matrix handle and release its GPU buffers.
 *
 * @param sell Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_sellcs_destroy(ls_sellcs_t* sell);

/**
 * Compute the `SELL-C-σ` sparse matrix-vector product `y ← α op(A) x + β y`.
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input `SELL-C-σ` matrix `A`.
 * @param x     Input vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sellcs_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_sellcs_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Compute the `SELL-C-σ` sparse matrix-dense matrix product `C ← α A B + β C`.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param a     Input `SELL-C-σ` matrix `A`.
 * @param b     Input dense matrix `B`.
 * @param beta  Scalar multiplier `β`.
 * @param c     Input/output dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_sellcs_spmm(const ls_context_t* ctx, double alpha, const ls_sellcs_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/* Blocked-ELL Sparse Matrix Format */

/**
 * Convert a real GPU CSR matrix `A` into Blocked-ELLPACK (`Blocked-ELL`) format with
 * fixed `block_size × block_size` dense blocks (cuSPARSE `BlockedEll` parity, suited to
 * structured block sparsity and Tensor Core `SpMM`).
 *
 * @param ctx        GPU execution context.
 * @param a          Source CSR matrix.
 * @param block_size Uniform dense block dimension `b >= 1`.
 * @param out_bell   Receives newly allocated Blocked-ELL handle (caller frees via
 *                   ::ls_blocked_ell_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_to_blocked_ell(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_blocked_ell_t** out_bell);

/**
 * Convert a real GPU BSR matrix `A` directly into Blocked-ELL format preserving its block size.
 *
 * @param ctx      GPU execution context.
 * @param a        Source BSR matrix.
 * @param out_bell Receives newly allocated Blocked-ELL handle (caller frees via
 *                 ::ls_blocked_ell_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_bsr_to_blocked_ell(const ls_context_t* ctx, const ls_bsr_t* a, ls_blocked_ell_t** out_bell);

/**
 * Convert a Blocked-ELL matrix back into standard CSR format.
 *
 * @param ctx     GPU execution context.
 * @param bell    Source Blocked-ELL matrix.
 * @param out_csr Receives newly allocated CSR matrix (caller frees via ::ls_csr_destroy()).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_blocked_ell_to_csr(const ls_context_t* ctx, const ls_blocked_ell_t* bell, ls_csr_t** out_csr);

/**
 * Query dimensions, block size, and ELL column width (`ell_cols = max_blocks_per_row * block_size`)
 * of a Blocked-ELL matrix.
 *
 * @param ctx            GPU execution context.
 * @param bell           Blocked-ELL matrix handle.
 * @param out_nrows      Optional output receiving row count (`NULL` ignored).
 * @param out_ncols      Optional output receiving column count (`NULL` ignored).
 * @param out_block_size Optional output receiving dense block dimension (`NULL` ignored).
 * @param out_ell_cols   Optional output receiving padded ELL column width (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_blocked_ell_info(const ls_context_t* ctx, const ls_blocked_ell_t* bell, size_t* out_nrows, size_t* out_ncols, size_t* out_block_size, size_t* out_ell_cols);

/**
 * Destroy a Blocked-ELL matrix handle and release its GPU buffers.
 *
 * @param bell Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_blocked_ell_destroy(ls_blocked_ell_t* bell);

/**
 * Compute the Blocked-ELL sparse matrix-vector product `y ← α op(A) x + β y`.
 *
 * @param ctx   GPU execution context.
 * @param trans Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
 * @param alpha Scalar multiplier `α`.
 * @param a     Input Blocked-ELL matrix `A`.
 * @param x     Input vector `x`.
 * @param beta  Scalar multiplier `β`.
 * @param y     Input/output vector `y`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_blocked_ell_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_blocked_ell_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

/**
 * Compute the Blocked-ELL sparse matrix-dense matrix product `C ← α A B + β C`.
 *
 * @param ctx   GPU execution context.
 * @param alpha Scalar multiplier `α`.
 * @param a     Input Blocked-ELL matrix `A`.
 * @param b     Input dense matrix `B`.
 * @param beta  Scalar multiplier `β`.
 * @param c     Input/output dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_blocked_ell_spmm(const ls_context_t* ctx, double alpha, const ls_blocked_ell_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/* Multilevel k-Way Partitioning & Overlapping Additive Schwarz Preconditioner */

/**
 * Partition the symmetrized adjacency graph of an `n × n` CSR matrix into `k` balanced
 * subdomains minimizing edge cut via multilevel k-way partitioning (Karypis & Kumar 1998).
 *
 * @param n        Number of vertices / matrix dimension `n`.
 * @param row_ptr  Host CSR row-pointer array of length `n + 1`.
 * @param col_ind  Host CSR column-index array of length `row_ptr[n]`.
 * @param k        Target number of partitions (`1 <= k <= n`).
 * @param out_part Pre-allocated host array of length `n` receiving partition IDs in `0 .. k-1`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_k_way_partition_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t k, size_t* out_part);

/**
 * Construct an overlapping Additive / Restricted Additive Schwarz domain-decomposition
 * preconditioner `M⁻¹` (optionally two-level with Nicolaides, GenEO spectral, or Schur
 * interface coarse correction) for a square CSR matrix `A`.
 *
 * @param ctx    GPU execution context.
 * @param a      Square CSR matrix `A`.
 * @param config Optional Schwarz configuration (`NULL` uses ::ls_schwarz_config_default()).
 * @param out_p  Receives newly allocated preconditioner handle (caller frees via
 *               ::ls_precond_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_SINGULAR_MATRIX`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_schwarz(const ls_context_t* ctx, const ls_csr_t* a, const ls_schwarz_config_t* config, ls_precond_t** out_p);

/* ============================================================================
 * GPU Optimization & Nonlinear Solvers
 *          (Levenberg-Marquardt, Dogleg, JFNK, Anderson Acceleration, ADMM QP)
 * ============================================================================ */

/**
 * Robust M-estimator loss kernel `ρ(s)` applied to squared residual block norms
 * `s = ‖r_i‖₂²` via Iteratively Reweighted Least Squares (`IRLS`; Triggs et al. 2000).
 */
typedef int32_t ls_robust_loss_kind_t;
/** Ordinary least squares: `ρ(s) = s`. */
#define LS_LOSS_TRIVIAL                  ((ls_robust_loss_kind_t)0)
/** Huber loss: quadratic for `√s <= δ`, linear for `√s > δ`. */
#define LS_LOSS_HUBER                    ((ls_robust_loss_kind_t)1)
/** Cauchy (Lorentzian) loss: `ρ(s) = δ² log(1 + s / δ²)`. */
#define LS_LOSS_CAUCHY                   ((ls_robust_loss_kind_t)2)
/** Smooth L1 (Charbonnier) loss: `ρ(s) = 2 δ² (√(1 + s / δ²) - 1)`. */
#define LS_LOSS_SOFT_L1                  ((ls_robust_loss_kind_t)3)
/** Arctangent loss: `ρ(s) = δ² atan(s / δ²)`. */
#define LS_LOSS_ARCTAN                   ((ls_robust_loss_kind_t)4)
/** Tukey biweight redescending loss (completely rejects outliers beyond `δ`). */
#define LS_LOSS_TUKEY                    ((ls_robust_loss_kind_t)5)

/** Inner linear solver strategy for Levenberg-Marquardt and Dogleg trust-region steps. */
typedef int32_t ls_nlls_linear_solver_t;
/** Automatic selection based on Jacobian storage (dense vs. CSR) and dimensions. */
#define LS_NLLS_LINEAR_AUTO              ((ls_nlls_linear_solver_t)0)
/** Dense normal-equations Cholesky solve `(Jᵀ W J + λ D²) Δx = -Jᵀ W r`. */
#define LS_NLLS_LINEAR_DENSE_CHOLESKY    ((ls_nlls_linear_solver_t)1)
/** Dense QR solve on the augmented damped Jacobian `[√W J; √λ D]`. */
#define LS_NLLS_LINEAR_DENSE_QR          ((ls_nlls_linear_solver_t)2)
/** Sparse Cholesky solve on normal equations `Jᵀ W J + λ D²`. */
#define LS_NLLS_LINEAR_SPARSE_CHOLESKY   ((ls_nlls_linear_solver_t)3)
/** Sparse QR solve on the augmented damped Jacobian. */
#define LS_NLLS_LINEAR_SPARSE_QR         ((ls_nlls_linear_solver_t)4)
/** Iterative matrix-free `LSQR` solve on the damped Jacobian. */
#define LS_NLLS_LINEAR_LSQR              ((ls_nlls_linear_solver_t)5)
/** Iterative matrix-free `LSMR` solve on the damped Jacobian. */
#define LS_NLLS_LINEAR_LSMR              ((ls_nlls_linear_solver_t)6)

/** Stopping reason reported in `ls_nlls_report_t::termination`. */
typedef int32_t ls_nlls_termination_t;
/** Converged: infinity/2-norm of gradient `‖Jᵀ W r‖ <= grad_tol`. */
#define LS_NLLS_TERM_GRAD_TOL            ((ls_nlls_termination_t)0)
/** Converged: relative step norm `‖Δx‖ <= step_tol * (‖x‖ + step_tol)`. */
#define LS_NLLS_TERM_STEP_TOL            ((ls_nlls_termination_t)1)
/** Converged: relative cost decrease `ΔF / max(1, F) <= cost_tol`. */
#define LS_NLLS_TERM_COST_TOL            ((ls_nlls_termination_t)2)
/** Terminated without meeting tolerance after `max_iters` outer iterations. */
#define LS_NLLS_TERM_MAX_ITERS           ((ls_nlls_termination_t)3)
/** Aborted due to NaN/Inf evaluation, rank deficiency, or step failure. */
#define LS_NLLS_TERM_NUMERICAL_FAILURE   ((ls_nlls_termination_t)4)

/**
 * Configuration for GPU Levenberg-Marquardt nonlinear least-squares optimization
 * `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` (Marquardt 1963; Moré 1978; Madsen, Nielsen & Tingleff 2004).
 */
typedef struct ls_lm_config {
    size_t                  max_iters;            /**< Maximum outer LM iterations. */
    double                  grad_tol;             /**< Gradient norm convergence tolerance `‖g‖_∞ <= grad_tol`. */
    double                  step_tol;             /**< Relative parameter step convergence tolerance. */
    double                  cost_tol;             /**< Relative objective change convergence tolerance. */
    double                  initial_lambda;       /**< Initial damping factor `λ₀ > 0`. */
    double                  min_lambda;           /**< Lower clamp on damping factor `λ`. */
    double                  max_lambda;           /**< Upper clamp on damping factor `λ`. */
    size_t                  max_inner_rejections; /**< Maximum rejected damping increases per outer iteration. */
    int                     jacobi_scaling;       /**< Non-zero to use Marquardt diagonal column scaling `D_jj = ‖J_{:,j}‖₂`. */
    double                  min_diagonal;         /**< Lower clamp on diagonal scaling entries `D_jj`. */
    double                  max_diagonal;         /**< Upper clamp on diagonal scaling entries `D_jj`. */
    ls_robust_loss_kind_t   loss_kind;            /**< Robust M-estimator loss kernel (`LS_LOSS_TRIVIAL` for standard NLLS). */
    double                  loss_delta;           /**< Scale parameter `δ > 0` for robust loss kernels. */
    ls_nlls_linear_solver_t linear_solver;        /**< Linear solver for damped trust-region subproblems. */
    ls_ordering_t           ordering;             /**< Fill-reducing ordering for sparse direct inner solvers. */
    double                  linear_rtol;          /**< Relative tolerance for iterative (`LSQR`/`LSMR`) inner solves. */
    size_t                  linear_max_iters;     /**< Maximum iterations for iterative inner solves. */
} ls_lm_config_t;

/**
 * Configuration for Powell's Dogleg trust-region nonlinear least-squares solver
 * (Powell 1970; Nocedal & Wright 2006).
 */
typedef struct ls_dogleg_config {
    size_t                  max_iters;            /**< Maximum outer trust-region iterations. */
    double                  grad_tol;             /**< Gradient norm convergence tolerance. */
    double                  step_tol;             /**< Relative parameter step convergence tolerance. */
    double                  cost_tol;             /**< Relative objective change convergence tolerance. */
    double                  initial_radius;       /**< Initial trust-region radius `Δ₀ > 0`. */
    double                  min_radius;           /**< Minimum trust-region radius before termination. */
    double                  max_radius;           /**< Maximum trust-region radius cap. */
    double                  eta;                  /**< Step acceptance threshold on gain ratio `ρ > η` (typically `0.05`–`0.1`). */
    size_t                  max_inner_rejections; /**< Maximum consecutive radius contractions per outer iteration. */
    double                  gn_reg;               /**< Small diagonal Tikhonov regularization for Gauss-Newton step stability. */
    int                     jacobi_scaling;       /**< Non-zero to apply diagonal column scaling to trust region. */
    double                  min_diagonal;         /**< Lower clamp on diagonal scaling entries. */
    double                  max_diagonal;         /**< Upper clamp on diagonal scaling entries. */
    ls_robust_loss_kind_t   loss_kind;            /**< Robust loss kernel (`LS_LOSS_TRIVIAL` for standard NLLS). */
    double                  loss_delta;           /**< Scale parameter `δ > 0` for robust loss kernels. */
    ls_nlls_linear_solver_t linear_solver;        /**< Inner linear solver for the Gauss-Newton step. */
    ls_ordering_t           ordering;             /**< Fill-reducing ordering for sparse direct inner solvers. */
    double                  linear_rtol;          /**< Relative tolerance for iterative inner solves. */
    size_t                  linear_max_iters;     /**< Maximum iterations for iterative inner solves. */
} ls_dogleg_config_t;

/** Diagnostic report populated by Levenberg-Marquardt and Dogleg NLLS solvers. */
typedef struct ls_nlls_report {
    int                   converged;         /**< Non-zero if a convergence criterion was met. */
    ls_nlls_termination_t termination;       /**< Specific stopping reason (`LS_NLLS_TERM_*`). */
    size_t                iterations;        /**< Outer iterations completed. */
    size_t                residual_evals;    /**< Total residual callback evaluations. */
    size_t                jacobian_evals;    /**< Total Jacobian callback evaluations. */
    size_t                linear_solves;     /**< Total inner linear subproblem solves. */
    double                initial_cost;      /**< Objective value `½ ∑ ρ(‖r_i(x₀)‖²)` at entry. */
    double                final_cost;        /**< Objective value at termination. */
    double                grad_norm;         /**< Final gradient norm `‖Jᵀ W r‖`. */
    double                final_trust_param; /**< Final damping `λ` (LM) or trust-region radius `Δ` (Dogleg). */
} ls_nlls_report_t;

/** Eisenstat-Walker (1996) inexact Newton forcing-term strategy for JFNK. */
typedef int32_t ls_forcing_strategy_t;
/** Constant forcing term `η_k = forcing_eta_0`. */
#define LS_FORCING_FIXED                 ((ls_forcing_strategy_t)0)
/** Eisenstat-Walker Choice 1: adaptive based on actual vs. linearized residual reduction. */
#define LS_FORCING_CHOICE1               ((ls_forcing_strategy_t)1)
/** Eisenstat-Walker Choice 2: `η_k = γ (‖F(x_k)‖ / ‖F(x_{k-1})‖)^α` with safeguarding. */
#define LS_FORCING_CHOICE2               ((ls_forcing_strategy_t)2)

/** Inner Krylov method for Jacobian-Free Newton-Krylov (`JFNK`) linear subproblems. */
typedef int32_t ls_jfnk_krylov_t;
/** Restarted right-preconditioned `GMRES(m)`. */
#define LS_JFNK_GMRES                    ((ls_jfnk_krylov_t)0)
/** Flexible `FGMRES(m)` supporting variable/nonlinear preconditioners. */
#define LS_JFNK_FGMRES                   ((ls_jfnk_krylov_t)1)
/** `BiCGSTAB` (short-recurrence, constant memory). */
#define LS_JFNK_BICGSTAB                 ((ls_jfnk_krylov_t)2)

/** Finite-difference stencil used for matrix-free JVP `J(x) v` when `eval_jvp == NULL`. */
typedef int32_t ls_fd_scheme_t;
/** First-order forward difference `(F(x + ε v) - F(x)) / ε` (1 extra `F` evaluation per JVP). */
#define LS_FD_FORWARD                    ((ls_fd_scheme_t)0)
/** Second-order central difference `(F(x + ε v) - F(x - ε v)) / (2 ε)` (2 `F` evaluations per JVP). */
#define LS_FD_CENTRAL                    ((ls_fd_scheme_t)1)

/**
 * Configuration for the Jacobian-Free Newton-Krylov (`JFNK`) nonlinear root finder
 * solving `F(x) = 0` (Knoll & Keyes 2004; Eisenstat & Walker 1996).
 */
typedef struct ls_jfnk_config {
    size_t                max_iters;                /**< Maximum outer Newton iterations. */
    double                atol;                     /**< Absolute residual tolerance `‖F(x)‖₂ <= atol`. */
    double                rtol;                     /**< Relative residual tolerance `‖F(x)‖₂ <= rtol * ‖F(x₀)‖₂`. */
    double                step_tol;                 /**< Relative step-size stopping tolerance. */
    ls_forcing_strategy_t forcing_strategy;         /**< Inexact Newton forcing-term rule (`LS_FORCING_*`). */
    double                forcing_eta_0;            /**< Initial / fixed forcing parameter `η₀ ∈ (0, 1)`. */
    double                forcing_eta_max;          /**< Upper cap `η_max < 1` on adaptive forcing terms. */
    double                forcing_gamma;            /**< Multiplier `γ ∈ (0, 1]` for Eisenstat-Walker Choice 2. */
    double                forcing_alpha;            /**< Exponent `α ∈ (1, 2]` for Eisenstat-Walker Choice 2. */
    ls_jfnk_krylov_t      krylov_method;            /**< Inner Krylov solver (`LS_JFNK_GMRES`, `FGMRES`, or `BICGSTAB`). */
    size_t                krylov_restart;           /**< Restart dimension `m` for `GMRES`/`FGMRES`. */
    size_t                max_krylov_iters;         /**< Maximum inner Krylov iterations per Newton step. */
    ls_fd_scheme_t        fd_scheme;                /**< Finite-difference JVP stencil when `eval_jvp == NULL`. */
    double                fd_eps;                   /**< Base perturbation step (`<= 0.0` uses automatic Brown-Saad scaling). */
    size_t                max_line_search_steps;    /**< Maximum backtracking Armijo line-search trials per Newton step. */
    double                armijo_c1;                /**< Armijo sufficient-decrease constant `c₁ ∈ (0, 1)` (typically `1e-4`). */
    double                min_alpha;                /**< Minimum allowed line-search step length `α_min`. */
    size_t                precond_refresh_interval; /**< Preconditioner refresh cadence (`0` = never refresh internally). */
} ls_jfnk_config_t;

/** Diagnostic report populated by ::ls_jfnk_solve(). */
typedef struct ls_jfnk_report {
    int    converged;        /**< Non-zero if residual or step tolerance was satisfied. */
    size_t iterations;       /**< Outer Newton iterations performed. */
    size_t function_evals;   /**< Total `eval_residual` invocations (including finite-difference JVPs and line search). */
    size_t jvp_evals;        /**< Total Jacobian-vector products evaluated. */
    size_t linear_iters;     /**< Cumulative inner Krylov iterations across all Newton steps. */
    double initial_residual; /**< Initial residual norm `‖F(x₀)‖₂`. */
    double final_residual;   /**< Final residual norm `‖F(x)‖₂`. */
    double final_step_norm;  /**< Norm `‖Δx‖₂` of the last accepted Newton step. */
} ls_jfnk_report_t;

/**
 * Configuration for GPU Anderson Acceleration (`AA(m)`) of fixed-point iterations
 * `x_{k+1} = g(x_k)` (Anderson 1965; Walker & Ni 2011; Pollock, Rebholz & Xiao 2019).
 */
typedef struct ls_anderson_config {
    size_t history;          /**< History window depth `m` (number of previous differences stored). */
    double beta;             /**< Mixing/damping parameter `β ∈ (0, 1]` (`1.0` = undamped). */
    double reg;              /**< Tikhonov regularization added to the small `m × m` normal/QR system. */
    double max_cond;         /**< Condition-number threshold triggering column drop or restart. */
    double safeguard_factor; /**< Fallback factor: revert to Picard step if extrapolated residual exceeds `safeguard_factor * ‖f_k‖`. */
    size_t restart_interval; /**< Periodic history flush interval (`0` = no periodic restart). */
    size_t max_iters;        /**< Maximum fixed-point iterations for ::ls_anderson_solve(). */
    double atol;             /**< Absolute fixed-point residual tolerance `‖g(x) - x‖₂ <= atol`. */
    double rtol;             /**< Relative fixed-point residual tolerance `‖g(x) - x‖₂ <= rtol * ‖g(x₀) - x₀‖₂`. */
} ls_anderson_config_t;

/** Diagnostic report populated by ::ls_anderson_solve(). */
typedef struct ls_anderson_report {
    int    converged;           /**< Non-zero if fixed-point tolerance was reached. */
    size_t iterations;          /**< Fixed-point iterations completed. */
    double initial_residual;    /**< Initial residual norm `‖g(x₀) - x₀‖₂`. */
    double final_residual;      /**< Final residual norm `‖g(x) - x‖₂`. */
    size_t restarts;            /**< Number of history restarts triggered. */
    size_t safeguard_fallbacks; /**< Number of times the safeguard fell back to a damped Picard step. */
} ls_anderson_report_t;

/** Termination status of the GPU ADMM Quadratic Programming solver. */
typedef int32_t ls_qp_status_t;
/** Optimal primal-dual solution found within `eps_abs` / `eps_rel`. */
#define LS_QP_SOLVED                     ((ls_qp_status_t)0)
/** Terminated near optimum with relaxed accuracy after polishing or max iterations. */
#define LS_QP_SOLVED_INACCURATE          ((ls_qp_status_t)1)
/** Primal infeasibility certificate detected (`A x ∈ [l, u]` has no solution). */
#define LS_QP_PRIMAL_INFEASIBLE          ((ls_qp_status_t)2)
/** Dual infeasibility (unbounded below) certificate detected. */
#define LS_QP_DUAL_INFEASIBLE            ((ls_qp_status_t)3)
/** Iteration limit `max_iters` reached without certification. */
#define LS_QP_MAX_ITERS_REACHED          ((ls_qp_status_t)4)

/**
 * Configuration for the OSQP-style GPU Alternating Direction Method of Multipliers (`ADMM`)
 * convex quadratic programming solver (Stellato et al. 2020) for:
 * `min_x  ½ xᵀ P x + qᵀ x   subject to   l <= A x <= u`.
 */
typedef struct ls_admm_qp_config {
    size_t        max_iters;              /**< Maximum ADMM iterations. */
    double        eps_abs;                /**< Absolute primal/dual optimality tolerance. */
    double        eps_rel;                /**< Relative primal/dual optimality tolerance. */
    double        eps_prim_inf;           /**< Primal infeasibility detection tolerance. */
    double        eps_dual_inf;           /**< Dual infeasibility detection tolerance. */
    double        alpha;                  /**< Over-relaxation parameter `α ∈ (0, 2)` (default `1.6`). */
    double        rho;                    /**< Initial ADMM penalty parameter `ρ > 0`. */
    double        rho_min;                /**< Lower bound for adaptive `ρ` updates. */
    double        rho_max;                /**< Upper bound for adaptive `ρ` updates. */
    double        sigma;                  /**< Primal proximal regularization `σ > 0` (typically `1e-6`). */
    int           adaptive_rho;           /**< Non-zero to dynamically rebalance `ρ` from primal/dual residual ratio. */
    double        adaptive_rho_tolerance; /**< Minimum multiplicative ratio before triggering a `ρ` refactorization. */
    size_t        check_interval;         /**< Residual/termination check cadence in iterations (typically `25`). */
    size_t        scaling_iters;          /**< Number of modified Ruiz equilibration passes during setup (`0` disables). */
    int           polish;                 /**< Non-zero to run active-set KKT solution polishing after ADMM convergence. */
    double        polish_delta;           /**< Regularization `δ` for the active-set polish KKT factorization. */
    size_t        polish_refine_iter;     /**< Iterative refinement steps during KKT polishing. */
    ls_ordering_t ordering;               /**< Fill-reducing ordering for the sparse `LDLᵀ` KKT solver. */
} ls_admm_qp_config_t;

/** Diagnostic report populated by ::ls_admm_qp_solve(). */
typedef struct ls_admm_qp_report {
    ls_qp_status_t status;      /**< Solver termination status (`LS_QP_*`). */
    size_t         iterations;  /**< Total ADMM iterations executed. */
    size_t         rho_updates; /**< Number of adaptive `ρ` updates and KKT refactorizations. */
    double         obj_val;     /**< Primal objective value `½ xᵀ P x + qᵀ x` at termination. */
    double         prim_res;    /**< Infinity-norm primal residual `‖A x - z‖_∞`. */
    double         dual_res;    /**< Infinity-norm dual residual `‖P x + q + Aᵀ y‖_∞`. */
    int            polished;    /**< Non-zero if active-set KKT polishing succeeded and improved the solution. */
} ls_admm_qp_report_t;

/* Callback Signatures for NLLS Jacobians & JFNK Analytic JVPs */

/**
 * User callback evaluating the dense `m × n` Jacobian matrix `J(x)` for nonlinear
 * least-squares optimization.
 *
 * The callback must allocate `*out_jac` (e.g., via ::ls_dense_from_col_major_f64() or
 * ::ls_dense_from_col_major_f32()); ownership transfers to the solver, which destroys it.
 *
 * @param ctx       Active GPU execution context.
 * @param x         Current parameter vector of length `n`.
 * @param out_jac   Must be set to a newly allocated `m × n` dense matrix `J(x)`.
 * @param user_data Opaque user context pointer passed to the solver.
 * @return `LS_OK` on success, or an error code to abort optimization.
 */
typedef ls_status_t (*ls_nlls_dense_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_dense_t**        out_jac,
    void*               user_data
);

/**
 * User callback evaluating the sparse `m × n` CSR Jacobian matrix `J(x)` for nonlinear
 * least-squares optimization.
 *
 * Ownership of `*out_jac` transfers to the solver, which destroys it after use.
 *
 * @param ctx       Active GPU execution context.
 * @param x         Current parameter vector of length `n`.
 * @param out_jac   Must be set to a newly allocated `m × n` CSR matrix `J(x)`.
 * @param user_data Opaque user context pointer passed to the solver.
 * @return `LS_OK` on success, or an error code to abort optimization.
 */
typedef ls_status_t (*ls_nlls_csr_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_csr_t**          out_jac,
    void*               user_data
);

/**
 * User callback evaluating an analytic Jacobian-vector product `jv = J(x) v` for JFNK.
 *
 * @param ctx       Active GPU execution context.
 * @param x         Current Newton iterate of length `dim`.
 * @param v         Direction vector of length `dim`.
 * @param jv        Pre-allocated output vector of length `dim` to receive `J(x) v`.
 * @param user_data Opaque user context pointer passed to ::ls_jfnk_solve().
 * @return `LS_OK` on success, or an error code to abort the solve.
 */
typedef ls_status_t (*ls_jfnk_jvp_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    const ls_vec_t*     v,
    ls_vec_t*           jv,
    void*               user_data
);

/**
 * Return default Levenberg-Marquardt NLLS solver configuration.
 *
 * @return Default `ls_lm_config_t` value.
 */
LS_API ls_lm_config_t       ls_lm_config_default(void);

/**
 * Return default Powell's Dogleg trust-region NLLS solver configuration.
 *
 * @return Default `ls_dogleg_config_t` value.
 */
LS_API ls_dogleg_config_t   ls_dogleg_config_default(void);

/**
 * Return default Jacobian-Free Newton-Krylov (`JFNK`) solver configuration.
 *
 * @return Default `ls_jfnk_config_t` value.
 */
LS_API ls_jfnk_config_t     ls_jfnk_config_default(void);

/**
 * Return default Anderson Acceleration (`AA(m)`) configuration.
 *
 * @return Default `ls_anderson_config_t` value.
 */
LS_API ls_anderson_config_t ls_anderson_config_default(void);

/**
 * Return default OSQP-style GPU ADMM quadratic programming configuration.
 *
 * @return Default `ls_admm_qp_config_t` value.
 */
LS_API ls_admm_qp_config_t  ls_admm_qp_config_default(void);

/* GPU Nonlinear Least-Squares (Levenberg-Marquardt & Powell Dogleg) */

/**
 * Evaluate the robust M-estimator total cost `½ ∑_i ρ(‖r_i‖₂²)` and per-component IRLS
 * square-root weights `√(ρ'(‖r_i‖₂²))` on GPU for a residual vector partitioned into blocks
 * of size `block_size`.
 *
 * @param ctx              GPU execution context.
 * @param residual         Residual vector `r` of length `m` (multiple of `block_size`).
 * @param block_size       Number of scalar components per logical residual block (`>= 1`).
 * @param loss_kind        Robust loss kernel (`LS_LOSS_*`).
 * @param loss_delta       Loss scale parameter `δ > 0`.
 * @param out_sqrt_weights Pre-allocated output vector of length `m` receiving `√w` weights.
 * @param out_cost         Output scalar receiving robust objective value `½ ∑_i ρ(‖r_i‖₂²)`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_eval_robust_loss_and_weights(const ls_context_t* ctx, const ls_vec_t* residual, size_t block_size, ls_robust_loss_kind_t loss_kind, double loss_delta, ls_vec_t* out_sqrt_weights, double* out_cost);

/**
 * Solve a dense-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
 * using the Levenberg-Marquardt algorithm (Moré 1978; Madsen, Nielsen & Tingleff 2004).
 *
 * @param ctx                 GPU execution context.
 * @param num_residuals       Total scalar residual length `m`.
 * @param num_params          Number of optimization parameters `n` (`x` length).
 * @param residual_block_size Components per robust loss block (`1` for scalar residuals).
 * @param eval_residual       Callback evaluating `r = r(x)` (writes length-`m` output vector).
 * @param eval_jacobian       Callback returning dense `m × n` Jacobian `J(x)`.
 * @param user_data           Opaque context forwarded to both callbacks.
 * @param x                   Initial guess on entry, overwritten with optimized parameters on exit.
 * @param config              Optional LM config (`NULL` uses ::ls_lm_config_default()).
 * @param out_report          Optional optimization report (`NULL` ignored).
 * @return `LS_OK` on success (inspect `out_report->converged`), `LS_ERR_INVALID_ARGUMENT`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nlls_lm_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);

/**
 * Solve a sparse-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
 * using Levenberg-Marquardt with sparse Cholesky, sparse QR, `LSQR`, or `LSMR` inner solves.
 *
 * @param ctx                 GPU execution context.
 * @param num_residuals       Total scalar residual length `m`.
 * @param num_params          Number of optimization parameters `n`.
 * @param residual_block_size Components per robust loss block (`1` for scalar residuals).
 * @param eval_residual       Callback evaluating `r = r(x)`.
 * @param eval_jacobian       Callback returning sparse CSR `m × n` Jacobian `J(x)`.
 * @param user_data           Opaque context forwarded to callbacks.
 * @param x                   Initial guess on entry, overwritten with optimized parameters on exit.
 * @param config              Optional LM config (`NULL` uses ::ls_lm_config_default()).
 * @param out_report          Optional optimization report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nlls_lm_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);

/**
 * Solve a dense-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
 * using Powell's Dogleg trust-region method (Powell 1970).
 *
 * @param ctx                 GPU execution context.
 * @param num_residuals       Total scalar residual length `m`.
 * @param num_params          Number of optimization parameters `n`.
 * @param residual_block_size Components per robust loss block (`1` for scalar residuals).
 * @param eval_residual       Callback evaluating `r = r(x)`.
 * @param eval_jacobian       Callback returning dense `m × n` Jacobian `J(x)`.
 * @param user_data           Opaque context forwarded to callbacks.
 * @param x                   Initial guess on entry, overwritten with optimized parameters on exit.
 * @param config              Optional Dogleg config (`NULL` uses ::ls_dogleg_config_default()).
 * @param out_report          Optional optimization report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nlls_dogleg_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);

/**
 * Solve a sparse-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
 * using Powell's Dogleg trust-region method.
 *
 * @param ctx                 GPU execution context.
 * @param num_residuals       Total scalar residual length `m`.
 * @param num_params          Number of optimization parameters `n`.
 * @param residual_block_size Components per robust loss block (`1` for scalar residuals).
 * @param eval_residual       Callback evaluating `r = r(x)`.
 * @param eval_jacobian       Callback returning sparse CSR `m × n` Jacobian `J(x)`.
 * @param user_data           Opaque context forwarded to callbacks.
 * @param x                   Initial guess on entry, overwritten with optimized parameters on exit.
 * @param config              Optional Dogleg config (`NULL` uses ::ls_dogleg_config_default()).
 * @param out_report          Optional optimization report (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nlls_dogleg_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);

/* Jacobian-Free Newton-Krylov (JFNK) & GPU Anderson Acceleration */

/**
 * Solve a nonlinear system of equations `F(x) = 0` on GPU using Jacobian-Free Newton-Krylov
 * (`JFNK`; Knoll & Keyes 2004) with Eisenstat-Walker forcing terms and Armijo backtracking
 * line search.
 *
 * When `eval_jvp` is `NULL`, Jacobian-vector products `J(x) v` are approximated via
 * Brown-Saad finite differences (`config->fd_scheme`).
 *
 * @param ctx           GPU execution context.
 * @param dim           Unknowns/equations dimension `n`.
 * @param eval_residual Callback evaluating `F(x)` into output vector of length `dim`.
 * @param eval_jvp      Optional analytic JVP callback (`NULL` enables matrix-free finite differences).
 * @param precond       Optional right preconditioner `M⁻¹` for inner Krylov solves (`NULL` = identity).
 * @param user_data     Opaque context forwarded to `eval_residual` and `eval_jvp`.
 * @param x             Initial guess on entry, overwritten with solution on exit.
 * @param config        Optional JFNK config (`NULL` uses ::ls_jfnk_config_default()).
 * @param out_report    Optional diagnostic report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_jfnk_solve(const ls_context_t* ctx, size_t dim, ls_apply_fn eval_residual, ls_jfnk_jvp_fn eval_jvp, const ls_precond_t* precond, void* user_data, ls_vec_t* x, const ls_jfnk_config_t* config, ls_jfnk_report_t* out_report);

/**
 * Create a stateful GPU Anderson Acceleration (`AA(m)`) handle for accelerating arbitrary
 * fixed-point maps `x_{k+1} = g(x_k)` (Walker & Ni 2011).
 *
 * @param ctx        GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim        State vector dimension `n`.
 * @param config     Optional Anderson config (`NULL` uses ::ls_anderson_config_default()).
 * @param out_handle Receives newly allocated accelerator handle (caller frees via
 *                   ::ls_anderson_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_anderson_create(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, const ls_anderson_config_t* config, ls_anderson_t** out_handle);

/**
 * Clear the stored iterate/residual difference history of an Anderson Accelerator handle.
 *
 * @param handle Anderson handle to reset.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_anderson_reset(ls_anderson_t* handle);

/**
 * Query the number of history columns currently stored in an Anderson Accelerator handle.
 *
 * @param handle    Anderson handle.
 * @param out_depth Receives current history depth (`0 .. config->history`).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_anderson_depth(const ls_anderson_t* handle, size_t* out_depth);

/**
 * Advance an external fixed-point loop by one Anderson-accelerated step, given the current
 * iterate `x` and fixed-point map evaluation `g(x)`.
 *
 * @param ctx          GPU execution context.
 * @param handle       Stateful Anderson handle.
 * @param x            Current iterate `x_k` of length `dim`.
 * @param g_x          Map evaluation `g(x_k)` of length `dim`.
 * @param x_next       Pre-allocated output vector receiving the extrapolated next iterate `x_{k+1}`.
 * @param out_residual Optional output receiving residual norm `‖g(x_k) - x_k‖₂` (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_anderson_step(const ls_context_t* ctx, ls_anderson_t* handle, const ls_vec_t* x, const ls_vec_t* g_x, ls_vec_t* x_next, double* out_residual);

/**
 * Run a complete Anderson-accelerated fixed-point solve finding `x = g(x)` using callback
 * `eval_g` until convergence or `max_iters`.
 *
 * @param ctx        GPU execution context.
 * @param handle     Anderson handle (automatically reset before solving).
 * @param eval_g     Callback computing `g(x)` from `x`.
 * @param user_data  Opaque context forwarded to `eval_g`.
 * @param x          Initial guess on entry, overwritten with fixed-point solution on exit.
 * @param out_report Optional diagnostic report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_anderson_solve(const ls_context_t* ctx, ls_anderson_t* handle, ls_apply_fn eval_g, void* user_data, ls_vec_t* x, ls_anderson_report_t* out_report);

/**
 * Destroy an Anderson Accelerator handle and release its history buffers.
 *
 * @param handle Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_anderson_destroy(ls_anderson_t* handle);

/* GPU ADMM Quadratic Programming Solver */

/**
 * Set up a reusable GPU OSQP-style ADMM convex Quadratic Programming solver for:
 * `min_x  ½ xᵀ P x + qᵀ x   subject to   l <= A x <= u`,
 * performing Ruiz equilibration and symbolic/numeric sparse `LDLᵀ` factorization of the
 * quasi-definite KKT matrix (Stellato et al. 2020).
 *
 * Use `-INFINITY` / `+INFINITY` entries in `l` / `u` for one-sided or free constraints,
 * and `l_i == u_i` for equality constraints.
 *
 * @param ctx        GPU execution context.
 * @param p          Square `n × n` symmetric positive semidefinite Hessian CSR matrix `P`.
 * @param q          Linear cost vector `q` of length `n`.
 * @param a          Constraint CSR matrix `A` of size `m × n`.
 * @param l          Lower constraint bound vector `l` of length `m`.
 * @param u          Upper constraint bound vector `u` of length `m`.
 * @param config     Optional ADMM QP config (`NULL` uses ::ls_admm_qp_config_default()).
 * @param out_handle Receives newly allocated QP solver handle (caller frees via
 *                   ::ls_admm_qp_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_admm_qp_setup(const ls_context_t* ctx, const ls_csr_t* p, const ls_vec_t* q, const ls_csr_t* a, const ls_vec_t* l, const ls_vec_t* u, const ls_admm_qp_config_t* config, ls_admm_qp_t** out_handle);

/**
 * Solve the configured convex QP on GPU and return primal variables `x`, slack variables
 * `z = A x`, and dual multipliers `y`.
 *
 * @param ctx        GPU execution context.
 * @param handle     ADMM QP solver handle from ::ls_admm_qp_setup().
 * @param out_x      Receives newly allocated primal solution vector `x` of length `n`
 *                   (caller frees via ::ls_vec_destroy()).
 * @param out_z      Optional output receiving slack vector `z = A x` of length `m` (`NULL` skips;
 *                   caller frees via ::ls_vec_destroy()).
 * @param out_y      Optional output receiving dual multiplier vector `y` of length `m` (`NULL` skips;
 *                   caller frees via ::ls_vec_destroy()).
 * @param out_report Optional solver status and residual report (`NULL` ignored).
 * @return `LS_OK` on completion (check `out_report->status` for solved/infeasible/max-iters),
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_admm_qp_solve(const ls_context_t* ctx, ls_admm_qp_t* handle, ls_vec_t** out_x, ls_vec_t** out_z, ls_vec_t** out_y, ls_admm_qp_report_t* out_report);

/**
 * Warm-start the primal (`x₀`) and/or dual (`y₀`) iterates of an ADMM QP solver handle
 * (ideal for Model Predictive Control and sequential quadratic programming).
 *
 * @param ctx    GPU execution context.
 * @param handle ADMM QP solver handle.
 * @param x0     Optional primal initial guess of length `n` (`NULL` keeps current primal state).
 * @param y0     Optional dual initial guess of length `m` (`NULL` keeps current dual state).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_admm_qp_warm_start(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* x0, const ls_vec_t* y0);

/**
 * Reset the internal primal, slack, and dual iterates of an ADMM QP handle to zero while
 * keeping the KKT factorization intact.
 *
 * @param ctx    GPU execution context.
 * @param handle ADMM QP solver handle.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_admm_qp_reset_state(const ls_context_t* ctx, ls_admm_qp_t* handle);

/**
 * Update the linear objective vector `q` in place without re-factorizing the KKT matrix.
 *
 * @param ctx    GPU execution context.
 * @param handle ADMM QP solver handle.
 * @param new_q  New linear cost vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_admm_qp_update_q(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_q);

/**
 * Update the lower and/or upper constraint bound vectors `l`, `u` in place without
 * re-factorizing the KKT matrix.
 *
 * @param ctx    GPU execution context.
 * @param handle ADMM QP solver handle.
 * @param new_l  Optional new lower bound vector of length `m` (`NULL` keeps current `l`).
 * @param new_u  Optional new upper bound vector of length `m` (`NULL` keeps current `u`).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_admm_qp_update_bounds(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_l, const ls_vec_t* new_u);

/**
 * Destroy an ADMM QP solver handle and release its KKT factors and GPU buffers.
 *
 * @param handle Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_admm_qp_destroy(ls_admm_qp_t* handle);

/* ============================================================================
 * Randomized Nystrom Approximation & Nystrom-PCG Preconditioner
 * ============================================================================ */

/** Sketching distribution for the randomized Nyström low-rank PSD approximation. */
typedef int32_t ls_nystrom_sketch_t;
/** Dense i.i.d. standard Gaussian test matrix `Ω ~ N(0, 1)`. */
#define LS_NYSTROM_GAUSSIAN ((ls_nystrom_sketch_t)0)
/** Subsampled Randomized Hadamard Transform (`SRHT`) for `O(n² log ℓ)` sketching on dense operators. */
#define LS_NYSTROM_SRHT     ((ls_nystrom_sketch_t)1)

/**
 * Configuration for the randomized Nyström approximation `A_nys = U Λ Uᵀ ≈ A` of a symmetric
 * positive semidefinite operator `A` (Tropp et al. 2017; Frangella, Tropp & Udell 2023).
 */
typedef struct ls_nystrom_config {
    size_t              rank;         /**< Target Nyström approximation rank `k`. */
    size_t              oversampling; /**< Extra sketch columns `p` (`ℓ = k + p`) to stabilize subspace capture. */
    double              shift;        /**< Numerical stabilization shift `ν` (`< 0.0` selects adaptive machine-precision shift). */
    size_t              power_iters;  /**< Optional subspace power iterations `q` (`0` = single pass; `1`–`2` sharpens slow decay). */
    ls_nystrom_sketch_t sketch;       /**< Test matrix distribution (`LS_NYSTROM_GAUSSIAN` or `LS_NYSTROM_SRHT`). */
    uint64_t            seed;         /**< Deterministic PRNG seed for reproducible sketches. */
} ls_nystrom_config_t;

/**
 * Return default randomized Nyström configuration for target rank `rank`.
 *
 * @param rank Target Nyström rank `k >= 1`.
 * @return Default `ls_nystrom_config_t` value.
 */
LS_API ls_nystrom_config_t ls_nystrom_config_default(size_t rank);

/**
 * Compute a rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ` of a symmetric
 * positive semidefinite sparse CSR matrix `A` (Tropp et al. 2017).
 *
 * @param ctx                 GPU execution context.
 * @param a                   Square symmetric PSD CSR matrix `A` (`n × n`).
 * @param config              Nyström configuration (must specify `rank`).
 * @param out_eigenvalues     Receives newly allocated vector of descending approximate eigenvalues `λ`
 *                            (length `<= k`; caller frees via ::ls_vec_destroy()).
 * @param out_eigenvectors    Receives newly allocated orthonormal eigenvector matrix `U` (`n × r`;
 *                            caller frees via ::ls_dense_destroy()).
 * @param out_tail_eigenvalue Optional output receiving the tail eigenvalue `λ_k` (`NULL` ignored).
 * @param out_shift_used      Optional output receiving the stabilization shift `ν` applied (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nystrom_approx_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);

/**
 * Compute a rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ` of a symmetric
 * positive semidefinite dense matrix `A` (Tropp et al. 2017).
 *
 * @param ctx                 GPU execution context.
 * @param a                   Square symmetric PSD dense matrix `A` (`n × n`).
 * @param config              Nyström configuration.
 * @param out_eigenvalues     Receives newly allocated eigenvalue vector `λ` (caller frees via ::ls_vec_destroy()).
 * @param out_eigenvectors    Receives newly allocated eigenvector matrix `U` (caller frees via ::ls_dense_destroy()).
 * @param out_tail_eigenvalue Optional output receiving tail eigenvalue `λ_k` (`NULL` ignored).
 * @param out_shift_used      Optional output receiving stabilization shift `ν` (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nystrom_approx_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);

/**
 * Compute a matrix-free rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ`
 * for an implicit symmetric PSD linear operator defined by `apply_fn`.
 *
 * @param ctx                 GPU execution context.
 * @param dtype               Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim                 Operator dimension `n`.
 * @param apply_fn            Callback evaluating `y = A x`.
 * @param user_data           Opaque context forwarded to `apply_fn`.
 * @param config              Nyström configuration.
 * @param out_eigenvalues     Receives newly allocated eigenvalue vector `λ` (caller frees via ::ls_vec_destroy()).
 * @param out_eigenvectors    Receives newly allocated eigenvector matrix `U` (caller frees via ::ls_dense_destroy()).
 * @param out_tail_eigenvalue Optional output receiving tail eigenvalue `λ_k` (`NULL` ignored).
 * @param out_shift_used      Optional output receiving stabilization shift `ν` (`NULL` ignored).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nystrom_approx_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);

/**
 * Construct a randomized Nyström preconditioner `P⁻¹ = (λ_k + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)`
 * for regularized SPD linear systems `(A + μ I) x = b` from a CSR matrix `A`
 * (Frangella, Tropp & Udell 2023; ideal for kernel ridge regression and GP inference).
 *
 * @param ctx          GPU execution context.
 * @param a            Square symmetric PSD CSR matrix `A`.
 * @param mu           Positive regularization parameter `μ > 0`.
 * @param config       Nyström configuration.
 * @param out_precond  Receives newly allocated preconditioner handle (caller frees via
 *                     ::ls_precond_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_nystrom_from_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);

/**
 * Construct a randomized Nyström preconditioner for `(A + μ I) x = b` from a dense PSD
 * matrix `A` (Frangella, Tropp & Udell 2023).
 *
 * @param ctx          GPU execution context.
 * @param a            Square symmetric PSD dense matrix `A`.
 * @param mu           Positive regularization parameter `μ > 0`.
 * @param config       Nyström configuration.
 * @param out_precond  Receives newly allocated preconditioner handle (caller frees via
 *                     ::ls_precond_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_nystrom_from_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);

/**
 * Construct a matrix-free randomized Nyström preconditioner for `(A + μ I) x = b` from a
 * symmetric PSD linear operator callback `apply_fn`.
 *
 * @param ctx          GPU execution context.
 * @param dtype        Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param dim          Operator dimension `n`.
 * @param apply_fn     Callback evaluating `y = A x`.
 * @param user_data    Opaque context forwarded to `apply_fn`.
 * @param mu           Positive regularization parameter `μ > 0`.
 * @param config       Nyström configuration.
 * @param out_precond  Receives newly allocated preconditioner handle (caller frees via
 *                     ::ls_precond_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_nystrom_from_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);

/**
 * Update the regularization parameter `μ` of an existing Nyström preconditioner in `O(k)` time
 * without recomputing the Nyström sketch (enabling fast hyperparameter sweeps over `μ`).
 *
 * @param ctx     GPU execution context.
 * @param precond Existing Nyström preconditioner handle.
 * @param new_mu  New positive regularization parameter `μ' > 0`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if `precond` is not a Nyström
 *         preconditioner or `new_mu <= 0`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_precond_nystrom_update_regularization(const ls_context_t* ctx, ls_precond_t* precond, double new_mu);

/**
 * Solve the regularized SPD sparse linear system `(A + μ I) x = b` using Nyström-Preconditioned
 * Conjugate Gradient (`Nyström-PCG`; Frangella, Tropp & Udell 2023).
 *
 * @param ctx            GPU execution context.
 * @param a              Square symmetric PSD CSR matrix `A`.
 * @param mu             Positive regularization parameter `μ > 0`.
 * @param b              Right-hand side vector `b`.
 * @param x              Initial guess on entry, overwritten with solution `x` on exit.
 * @param nystrom_config Nyström sketch configuration.
 * @param pcg_config     Optional PCG configuration (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report     Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nystrom_pcg_solve_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);

/**
 * Solve the regularized SPD dense linear system `(A + μ I) x = b` using `Nyström-PCG`
 * (Frangella, Tropp & Udell 2023).
 *
 * @param ctx            GPU execution context.
 * @param a              Square symmetric PSD dense matrix `A`.
 * @param mu             Positive regularization parameter `μ > 0`.
 * @param b              Right-hand side vector `b`.
 * @param x              Initial guess on entry, overwritten with solution `x` on exit.
 * @param nystrom_config Nyström sketch configuration.
 * @param pcg_config     Optional PCG configuration (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report     Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_nystrom_pcg_solve_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);

/* ============================================================================
 * GPU Tensor Decompositions (DenseTensor, Tucker/HOSVD/HOOI, CP-ALS, TT-SVD)
 * ============================================================================ */

/** Opaque handle to an N-dimensional GPU dense tensor stored in Fortran (mode-0 fastest) order. */
typedef struct ls_tensor ls_tensor_t;
/** Opaque handle to a Tucker decomposition `X ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d`. */
typedef struct ls_tucker ls_tucker_t;
/** Opaque handle to a Canonical Polyadic (`CP`) decomposition `X ≈ ∑_r λ_r a_r^(1) ∘ … ∘ a_r^(d)`. */
typedef struct ls_cp     ls_cp_t;
/** Opaque handle to a Tensor-Train (`TT`) decomposition `X(i₁,…,i_d) = G₁(i₁) G₂(i₂) … G_d(i_d)`. */
typedef struct ls_tt     ls_tt_t;

/**
 * Configuration for Sequentially Truncated HOSVD (`ST-HOSVD`; Vannieuwenhoven, Vandebril &
 * Meerbergen 2012) and Higher-Order Orthogonal Iteration (`HOOI`; De Lathauwer et al. 2000).
 */
typedef struct ls_tucker_config {
    double   rel_tol;      /**< `< 0.0` uses explicit `ranks[]`; `>= 0.0` enables adaptive truncation `‖X - X̂‖_F <= rel_tol * ‖X‖_F`. */
    size_t   max_iters;    /**< Maximum alternating HOOI sweeps (unused by single-pass `ls_hosvd`). */
    double   tol;          /**< HOOI relative core-norm change convergence tolerance. */
    int      use_rsvd;     /**< Non-zero to use randomized SVD for mode unfoldings (faster for large tensors). */
    size_t   oversampling; /**< Randomized SVD oversampling parameter when `use_rsvd != 0`. */
    size_t   power_iters;  /**< Randomized SVD power iterations when `use_rsvd != 0`. */
    uint64_t seed;         /**< Deterministic PRNG seed for randomized mode SVDs. */
} ls_tucker_config_t;

/**
 * Return default Tucker / HOSVD / HOOI configuration.
 *
 * @return Default `ls_tucker_config_t` value.
 */
LS_API ls_tucker_config_t ls_tucker_config_default(void);

/** Factor initialization strategy for `CP-ALS`. */
typedef int32_t ls_cp_init_t;
/** Initialize factor matrices from leading left singular vectors of mode unfoldings (`HOSVD`). */
#define LS_CP_INIT_HOSVD  ((ls_cp_init_t)0)
/** Initialize factor matrices with deterministic pseudorandom entries. */
#define LS_CP_INIT_RANDOM ((ls_cp_init_t)1)

/**
 * Configuration for Canonical Polyadic Alternating Least Squares (`CP-ALS`; Kolda & Bader 2009).
 */
typedef struct ls_cp_config {
    size_t       rank;           /**< Target CP rank `R >= 1`. */
    size_t       max_iters;      /**< Maximum ALS sweeps across all modes. */
    double       tol;            /**< Relative fit-change stopping tolerance. */
    ls_cp_init_t init;           /**< Factor initialization method (`LS_CP_INIT_HOSVD` or `LS_CP_INIT_RANDOM`). */
    double       regularization; /**< Optional Tikhonov damping `λ >= 0` added to the Gram Hadamard matrix. */
    uint64_t     seed;           /**< Deterministic PRNG seed when `init == LS_CP_INIT_RANDOM`. */
} ls_cp_config_t;

/**
 * Return default `CP-ALS` configuration for target rank `rank`.
 *
 * @param rank Target CP rank `R >= 1`.
 * @return Default `ls_cp_config_t` value.
 */
LS_API ls_cp_config_t ls_cp_config_default(size_t rank);

/**
 * Configuration for Tensor-Train SVD (`TT-SVD`) and TT-rounding (Oseledets 2011).
 */
typedef struct ls_tt_config {
    double   rel_tol;      /**< Target global relative Frobenius error `ε >= 0` (per-step threshold `ε / √(d - 1)`). */
    size_t   max_rank;     /**< Maximum allowed TT bond rank `r_k` (`0` = uncapped). */
    int      use_rsvd;     /**< Non-zero to accelerate unfolding SVDs via randomized SVD. */
    size_t   oversampling; /**< Randomized SVD oversampling count. */
    size_t   power_iters;  /**< Randomized SVD power iterations. */
    uint64_t seed;         /**< Deterministic PRNG seed for randomized SVDs. */
} ls_tt_config_t;

/**
 * Return default `TT-SVD` / `TT-rounding` configuration for relative tolerance `rel_tol`.
 *
 * @param rel_tol Target relative Frobenius accuracy `ε`.
 * @return Default `ls_tt_config_t` value.
 */
LS_API ls_tt_config_t ls_tt_config_default(double rel_tol);

/* DenseTensor Container, Unfolding/Folding, TTM & Norms */

/**
 * Allocate a zero-initialized GPU dense tensor with the given `shape` and precision.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param shape      Host array of `ndim` positive mode extents `[I_0, I_1, ..., I_{d-1}]`.
 * @param ndim       Tensor order `d >= 1`.
 * @param out_tensor Receives newly allocated tensor handle (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);

/**
 * Create a double-precision (`f64`) GPU dense tensor from a host buffer laid out in
 * Fortran / column-major order (mode `0` stride `1`, matching Kolda & Bader 2009).
 *
 * @param ctx        GPU execution context.
 * @param shape      Host array of `ndim` mode extents.
 * @param ndim       Tensor order `d >= 1`.
 * @param data       Host array of `len = ∏ shape[k]` `double` elements in Fortran order.
 * @param len        Total element count (must equal `∏ shape[k]`).
 * @param out_tensor Receives newly allocated tensor handle (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_from_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);

/**
 * Create a single-precision (`f32`) GPU dense tensor from a Fortran-order host buffer.
 *
 * @param ctx        GPU execution context.
 * @param shape      Host array of `ndim` mode extents.
 * @param ndim       Tensor order `d >= 1`.
 * @param data       Host array of `len` `float` elements in Fortran order.
 * @param len        Total element count.
 * @param out_tensor Receives newly allocated tensor handle (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_from_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);

/**
 * Create an `f64` GPU dense tensor from a C / NumPy row-major host buffer (last mode fastest),
 * transposing internally into Fortran order.
 *
 * @param ctx        GPU execution context.
 * @param shape      Host array of `ndim` mode extents.
 * @param ndim       Tensor order `d >= 1`.
 * @param data       Host array of `len` `double` elements in row-major order.
 * @param len        Total element count.
 * @param out_tensor Receives newly allocated tensor handle (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_from_row_major_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);

/**
 * Create an `f32` GPU dense tensor from a C / NumPy row-major host buffer.
 *
 * @param ctx        GPU execution context.
 * @param shape      Host array of `ndim` mode extents.
 * @param ndim       Tensor order `d >= 1`.
 * @param data       Host array of `len` `float` elements in row-major order.
 * @param len        Total element count.
 * @param out_tensor Receives newly allocated tensor handle (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_from_row_major_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);

/**
 * Download an `f64` GPU dense tensor into a Fortran-order host buffer.
 *
 * @param ctx      GPU execution context.
 * @param tensor   Source `f64` tensor.
 * @param out_data Pre-allocated host array of length `len`.
 * @param len      Must equal tensor's `numel`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_to_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);

/**
 * Download an `f32` GPU dense tensor into a Fortran-order host buffer.
 *
 * @param ctx      GPU execution context.
 * @param tensor   Source `f32` tensor.
 * @param out_data Pre-allocated host array of length `len`.
 * @param len      Must equal tensor's `numel`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_to_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);

/**
 * Download an `f64` GPU dense tensor into a C / NumPy row-major host buffer.
 *
 * @param ctx      GPU execution context.
 * @param tensor   Source `f64` tensor.
 * @param out_data Pre-allocated host array of length `len`.
 * @param len      Must equal tensor's `numel`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_to_row_major_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);

/**
 * Download an `f32` GPU dense tensor into a C / NumPy row-major host buffer.
 *
 * @param ctx      GPU execution context.
 * @param tensor   Source `f32` tensor.
 * @param out_data Pre-allocated host array of length `len`.
 * @param len      Must equal tensor's `numel`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_to_row_major_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);

/**
 * Query the order (number of modes `d`) of a GPU dense tensor.
 *
 * @param tensor   Tensor handle.
 * @param out_ndim Receives number of modes `d`.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_tensor_ndim(const ls_tensor_t* tensor, size_t* out_ndim);

/**
 * Copy the mode extents of a GPU dense tensor into `out_shape`.
 *
 * @param tensor    Tensor handle.
 * @param out_shape Pre-allocated host array of length `ndim`.
 * @param ndim      Must match ::ls_tensor_ndim().
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_tensor_shape(const ls_tensor_t* tensor, size_t* out_shape, size_t ndim);

/**
 * Query the total number of elements `∏_k shape[k]` of a GPU dense tensor.
 *
 * @param tensor    Tensor handle.
 * @param out_numel Receives total element count.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_tensor_numel(const ls_tensor_t* tensor, size_t* out_numel);

/**
 * Compute the mode-`n` matricization (unfolding) `X_(mode)` of size `I_mode × (∏_{k≠mode} I_k)`
 * following the Kolda & Bader (2009) column ordering.
 *
 * @param ctx     GPU execution context.
 * @param tensor  Input tensor `X`.
 * @param mode    0-based mode index (`0 <= mode < ndim`).
 * @param out_mat Receives newly allocated dense matrix `X_(mode)` (caller frees via
 *                ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_unfold(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, ls_dense_t** out_mat);

/**
 * Refold a mode-`n` matricized dense matrix `M` back into an N-dimensional tensor of shape
 * `shape[0..ndim-1]` (exact inverse of ::ls_tensor_unfold()).
 *
 * @param ctx        GPU execution context.
 * @param mat        Mode-`mode` unfolded dense matrix.
 * @param mode       0-based mode index (`0 <= mode < ndim`).
 * @param shape      Target tensor shape array of length `ndim`.
 * @param ndim       Tensor order `d >= 1`.
 * @param out_tensor Receives newly allocated folded tensor (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_fold(const ls_context_t* ctx, const ls_dense_t* mat, size_t mode, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);

/**
 * Compute the Tensor-Times-Matrix (`TTM`) n-mode product `Y = X ×_{mode} op(M)`, replacing
 * extent `I_mode` with `nrows(op(M))` (Kolda & Bader 2009).
 *
 * @param ctx        GPU execution context.
 * @param tensor     Input tensor `X`.
 * @param mode       0-based mode along which to contract (`0 <= mode < ndim`).
 * @param mat        Dense matrix `M` (`op(M)` has `I_mode` columns).
 * @param trans      Transpose flag (`LS_NO_TRANS` uses `M`, `LS_TRANS` uses `Mᵀ`).
 * @param out_tensor Receives newly allocated contracted tensor `Y` (caller frees via
 *                   ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_ttm(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, const ls_dense_t* mat, ls_transpose_t trans, ls_tensor_t** out_tensor);

/**
 * Compute the Frobenius norm `‖X‖_F = √(∑ X_{i₁…i_d}²)` of a GPU dense tensor.
 *
 * @param ctx      GPU execution context.
 * @param tensor   Input tensor `X`.
 * @param out_norm Receives `‖X‖_F`.
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_frobenius_norm(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_norm);

/**
 * Compute the relative Frobenius error `‖A - B‖_F / ‖A‖_F` between two tensors of identical
 * shape and dtype.
 *
 * @param ctx     GPU execution context.
 * @param a       Reference tensor `A`.
 * @param b       Approximation tensor `B`.
 * @param out_err Receives `‖A - B‖_F / ‖A‖_F`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tensor_relative_error(const ls_context_t* ctx, const ls_tensor_t* a, const ls_tensor_t* b, double* out_err);

/**
 * Destroy a GPU dense tensor handle and release its device buffer.
 *
 * @param tensor Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_tensor_destroy(ls_tensor_t* tensor);

/* Tucker / ST-HOSVD / HOOI Decompositions */

/**
 * Compute a Sequentially Truncated Higher-Order SVD (`ST-HOSVD`; Vannieuwenhoven, Vandebril
 * & Meerbergen 2012) producing a Tucker representation `X ≈ G ×₁ U₁ … ×_d U_d` with
 * orthonormal factor matrices `U_k`.
 *
 * @param ctx        GPU execution context.
 * @param tensor     Input dense tensor `X`.
 * @param ranks      Optional host array of `ndim` target multilinear ranks `[r_0, ..., r_{d-1}]`
 *                   (may be `NULL` when `config->rel_tol >= 0.0` enables adaptive truncation).
 * @param ndim       Length of `ranks` (must match tensor order if `ranks != NULL`).
 * @param config     Optional Tucker config (`NULL` uses ::ls_tucker_config_default()).
 * @param out_tucker Receives newly allocated Tucker handle (caller frees via ::ls_tucker_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hosvd(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);

/**
 * Compute the best multilinear rank-`(r_1, ..., r_d)` Tucker approximation via Higher-Order
 * Orthogonal Iteration (`HOOI`; De Lathauwer, De Moor & Vandewalle 2000), initialized by
 * `ST-HOSVD` and refined via alternating orthonormal mode projections.
 *
 * @param ctx        GPU execution context.
 * @param tensor     Input dense tensor `X`.
 * @param ranks      Optional host array of `ndim` target multilinear ranks.
 * @param ndim       Length of `ranks`.
 * @param config     Optional Tucker config (`NULL` uses ::ls_tucker_config_default()).
 * @param out_tucker Receives newly allocated Tucker handle (caller frees via ::ls_tucker_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tucker_hooi(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);

/**
 * Reconstruct the full dense tensor `X̂ = G ×₁ U₁ … ×_d U_d` from a Tucker decomposition.
 *
 * @param ctx        GPU execution context.
 * @param tucker     Tucker decomposition handle.
 * @param out_tensor Receives newly allocated reconstructed tensor (caller frees via
 *                   ::ls_tensor_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tucker_reconstruct(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_tensor);

/**
 * Extract a copy of the Tucker core tensor `G` of shape `(r_0, ..., r_{d-1})`.
 *
 * @param ctx      GPU execution context.
 * @param tucker   Tucker decomposition handle.
 * @param out_core Receives newly allocated core tensor (caller frees via ::ls_tensor_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tucker_core(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_core);

/**
 * Extract a copy of the mode-`mode` orthonormal factor matrix `U_mode` (`I_mode × r_mode`)
 * from a Tucker decomposition.
 *
 * @param ctx        GPU execution context.
 * @param tucker     Tucker decomposition handle.
 * @param mode       0-based mode index.
 * @param out_factor Receives newly allocated dense factor matrix (caller frees via
 *                   ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tucker_factor(const ls_context_t* ctx, const ls_tucker_t* tucker, size_t mode, ls_dense_t** out_factor);

/**
 * Retrieve the multilinear core ranks `[r_0, ..., r_{d-1}]` of a Tucker decomposition.
 *
 * @param tucker    Tucker decomposition handle.
 * @param out_ranks Pre-allocated host array of length `ndim`.
 * @param ndim      Must match the tensor order.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_tucker_ranks(const ls_tucker_t* tucker, size_t* out_ranks, size_t ndim);

/**
 * Query convergence diagnostics and storage compression ratio of a Tucker decomposition.
 *
 * @param tucker                Tucker decomposition handle.
 * @param out_iterations        Optional output receiving HOOI iterations performed (`0` for `ST-HOSVD`).
 * @param out_converged         Optional output receiving `1` if converged, `0` otherwise.
 * @param out_compression_ratio Optional output receiving `numel(X) / (numel(G) + ∑ I_k r_k)`.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_tucker_info(const ls_tucker_t* tucker, size_t* out_iterations, int* out_converged, double* out_compression_ratio);

/**
 * Destroy a Tucker decomposition handle and release its core and factor matrices.
 *
 * @param tucker Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_tucker_destroy(ls_tucker_t* tucker);

/* Canonical Polyadic (CP-ALS) & MTTKRP */

/**
 * Compute the Matricized Tensor Times Khatri-Rao Product (`MTTKRP`):
 * `M = X_(mode) (U_{d-1} ⊙ … ⊙ U_{mode+1} ⊙ U_{mode-1} ⊙ … ⊙ U_0)`,
 * the core computational kernel of `CP-ALS` (Kolda & Bader 2009).
 *
 * @param ctx         GPU execution context.
 * @param tensor      Input dense tensor `X` of order `d`.
 * @param factors     Host array of `num_factors == d` factor matrices `U_k` (`I_k × R`);
 *                    `factors[mode]` may be `NULL` or unused.
 * @param num_factors Must equal the tensor order `d`.
 * @param mode        0-based target mode (`0 <= mode < d`).
 * @param out_mat     Receives newly allocated `I_mode × R` dense result (caller frees via
 *                    ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mttkrp(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_dense_t* const* factors, size_t num_factors, size_t mode, ls_dense_t** out_mat);

/**
 * Compute a rank-`R` Canonical Polyadic (`CP` / `PARAFAC`) decomposition
 * `X ≈ ∑_{r=1}^R λ_r a_r^(0) ∘ a_r^(1) ∘ … ∘ a_r^(d-1)`
 * with unit-norm factor columns using Alternating Least Squares (`CP-ALS`; Kolda & Bader 2009).
 *
 * @param ctx    GPU execution context.
 * @param tensor Input dense tensor `X`.
 * @param config CP-ALS configuration (specifying rank, tolerance, regularization, init).
 * @param out_cp Receives newly allocated CP decomposition handle (caller frees via
 *               ::ls_cp_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cp_als(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_cp_config_t* config, ls_cp_t** out_cp);

/**
 * Reconstruct the full dense tensor `X̂` from a CP decomposition handle.
 *
 * @param ctx        GPU execution context.
 * @param cp         CP decomposition handle.
 * @param out_tensor Receives newly allocated reconstructed tensor (caller frees via
 *                   ::ls_tensor_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cp_reconstruct(const ls_context_t* ctx, const ls_cp_t* cp, ls_tensor_t** out_tensor);

/**
 * Extract the length-`R` vector of rank-1 component weights `λ` from a CP decomposition.
 *
 * @param ctx         GPU execution context.
 * @param cp          CP decomposition handle.
 * @param out_weights Receives newly allocated weight vector `λ` (caller frees via
 *                    ::ls_vec_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cp_weights(const ls_context_t* ctx, const ls_cp_t* cp, ls_vec_t** out_weights);

/**
 * Extract the mode-`mode` normalized factor matrix `A^(mode)` (`I_mode × R`) from a CP
 * decomposition.
 *
 * @param ctx        GPU execution context.
 * @param cp         CP decomposition handle.
 * @param mode       0-based mode index.
 * @param out_factor Receives newly allocated dense factor matrix (caller frees via
 *                   ::ls_dense_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cp_factor(const ls_context_t* ctx, const ls_cp_t* cp, size_t mode, ls_dense_t** out_factor);

/**
 * Query rank, iteration count, convergence status, and fit score `1 - ‖X - X̂‖_F / ‖X‖_F`
 * of a CP decomposition.
 *
 * @param cp             CP decomposition handle.
 * @param out_rank       Optional output receiving CP rank `R` (`NULL` ignored).
 * @param out_iterations Optional output receiving ALS sweeps completed (`NULL` ignored).
 * @param out_converged  Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).
 * @param out_fit        Optional output receiving relative fit in `(-∞, 1]` (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_cp_info(const ls_cp_t* cp, size_t* out_rank, size_t* out_iterations, int* out_converged, double* out_fit);

/**
 * Destroy a CP decomposition handle and release its weights and factor matrices.
 *
 * @param cp Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_cp_destroy(ls_cp_t* cp);

/* Tensor-Train (TT-SVD) & TT-Rounding */

/**
 * Compute a Tensor-Train (`TT` / Matrix Product State) decomposition of an N-dimensional
 * dense tensor `X` using the quasi-optimal `TT-SVD` algorithm (Oseledets 2011), satisfying
 * `‖X - X_TT‖_F <= rel_tol * ‖X‖_F` when `max_rank == 0`.
 *
 * @param ctx    GPU execution context.
 * @param tensor Input dense tensor `X`.
 * @param config Optional TT configuration (`NULL` uses default tolerance).
 * @param out_tt Receives newly allocated Tensor-Train handle (caller frees via ::ls_tt_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_svd(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_tt_config_t* config, ls_tt_t** out_tt);

/**
 * Re-compress (round) an existing Tensor-Train `tt` to lower TT bond ranks via right-to-left
 * QR orthogonalization followed by left-to-right truncated SVD (Oseledets 2011, Algorithm 2),
 * without ever forming the full dense tensor.
 *
 * @param ctx    GPU execution context.
 * @param tt     Source Tensor-Train handle.
 * @param config Rounding configuration (`rel_tol` and optional `max_rank`).
 * @param out_tt Receives newly allocated rounded Tensor-Train handle (caller frees via
 *               ::ls_tt_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_round(const ls_context_t* ctx, const ls_tt_t* tt, const ls_tt_config_t* config, ls_tt_t** out_tt);

/**
 * Reconstruct the full dense tensor from a Tensor-Train representation by contracting all
 * 3-way TT cores sequentially.
 *
 * @param ctx        GPU execution context.
 * @param tt         Tensor-Train handle.
 * @param out_tensor Receives newly allocated reconstructed dense tensor (caller frees via
 *                   ::ls_tensor_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_reconstruct(const ls_context_t* ctx, const ls_tt_t* tt, ls_tensor_t** out_tensor);

/**
 * Compute the exact Frobenius norm `‖X_TT‖_F` directly in Tensor-Train format in
 * `O(d I r³)` time without reconstructing the full tensor.
 *
 * @param ctx      GPU execution context.
 * @param tt       Tensor-Train handle.
 * @param out_norm Receives `‖X_TT‖_F`.
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_frobenius_norm(const ls_context_t* ctx, const ls_tt_t* tt, double* out_norm);

/**
 * Compute the exact Frobenius inner product `⟨A, B⟩_F` between two conforming Tensor-Train
 * tensors directly in TT format without reconstruction.
 *
 * @param ctx     GPU execution context.
 * @param a       First Tensor-Train handle.
 * @param b       Second Tensor-Train handle (must have identical mode shape and dtype).
 * @param out_dot Receives scalar inner product `⟨A, B⟩_F`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_dot(const ls_context_t* ctx, const ls_tt_t* a, const ls_tt_t* b, double* out_dot);

/**
 * Extract the `mode`-th 3-way TT core tensor `G_mode` of shape `(r_mode, I_mode, r_{mode+1})`.
 *
 * @param ctx      GPU execution context.
 * @param tt       Tensor-Train handle.
 * @param mode     0-based core index (`0 <= mode < ndim`).
 * @param out_core Receives newly allocated 3-way `ls_tensor_t` core (caller frees via
 *                 ::ls_tensor_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_tt_core(const ls_context_t* ctx, const ls_tt_t* tt, size_t mode, ls_tensor_t** out_core);

/**
 * Copy the `ndim + 1` TT bond ranks `[r_0, r_1, ..., r_d]` (with `r_0 = r_d = 1`) into
 * `out_ranks`.
 *
 * @param tt        Tensor-Train handle.
 * @param out_ranks Pre-allocated host array of length `len`.
 * @param len       Must equal `ndim + 1`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_tt_ranks(const ls_tt_t* tt, size_t* out_ranks, size_t len);

/**
 * Query order, maximum bond rank, and compression ratio of a Tensor-Train handle.
 *
 * @param tt                    Tensor-Train handle.
 * @param out_ndim              Optional output receiving tensor order `d` (`NULL` ignored).
 * @param out_max_rank          Optional output receiving `max_k r_k` (`NULL` ignored).
 * @param out_compression_ratio Optional output receiving `numel(X) / ∑ r_k I_k r_{k+1}` (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_tt_info(const ls_tt_t* tt, size_t* out_ndim, size_t* out_max_rank, double* out_compression_ratio);

/**
 * Destroy a Tensor-Train handle and release all its core tensors.
 *
 * @param tt Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_tt_destroy(ls_tt_t* tt);

/* ============================================================================
 * GPU Interpolative Decomposition (ID) & CUR Matrix Factorizations
 * ============================================================================ */

/** Opaque handle to a Column or Row Interpolative Decomposition (`A ≈ C P` or `A ≈ P R`). */
typedef struct ls_id  ls_id_t;
/** Opaque handle to a CUR matrix factorization `A ≈ C U R` built from actual columns and rows. */
typedef struct ls_cur ls_cur_t;

/** Side selector for Interpolative Decomposition (`ID`). */
typedef int32_t ls_id_side_t;
/** Column ID: `A ≈ A[:, J] P` selecting `k` skeleton columns. */
#define LS_ID_COLUMN ((ls_id_side_t)0)
/** Row ID: `A ≈ P A[I, :]` selecting `k` skeleton rows. */
#define LS_ID_ROW    ((ls_id_side_t)1)

/** Skeleton selection algorithm for ID and CUR factorizations. */
typedef int32_t ls_id_method_t;
/** Deterministic column-pivoted QR (`QRCP`) directly on `A` (or `Aᵀ`). */
#define LS_ID_DIRECT     ((ls_id_method_t)0)
/** Randomized range sketching followed by `QRCP` on the compressed sketch (Martinsson et al. 2011). */
#define LS_ID_RANDOMIZED ((ls_id_method_t)1)

/** Core matrix `U` computation method for CUR factorizations `A ≈ C U R`. */
typedef int32_t ls_cur_core_method_t;
/** Minimum-Frobenius-norm optimal core `U = C⁺ A R⁺` (Mahoney & Drineas 2009; Stewart 1999). */
#define LS_CUR_LEAST_SQUARES ((ls_cur_core_method_t)0)
/** Fast pseudoinverse of the submatrix intersection `U = (A[I, J])⁺` (Goreinov et al. 1997). */
#define LS_CUR_INTERSECTION  ((ls_cur_core_method_t)1)

/**
 * Configuration for GPU Interpolative Decomposition (`ID`; Cheng et al. 2005; Martinsson,
 * Rokhlin & Tygert 2011).
 */
typedef struct ls_id_config {
    size_t         rank;         /**< Target (or maximum) skeleton rank `k`. */
    ls_id_side_t   side;         /**< `LS_ID_COLUMN` (`A ≈ C P`) or `LS_ID_ROW` (`A ≈ P R`). */
    ls_id_method_t method;       /**< `LS_ID_DIRECT` (`QRCP`) or `LS_ID_RANDOMIZED`. */
    size_t         oversampling; /**< Extra sketch columns when `method == LS_ID_RANDOMIZED`. */
    size_t         power_iters;  /**< Subspace power iterations when `method == LS_ID_RANDOMIZED`. */
    double         tol;          /**< `< 0.0` disables adaptive tolerance (fixed `rank`); `>= 0.0` truncates at relative `R_kk / R_00 <= tol`. */
    uint64_t       seed;         /**< Deterministic PRNG seed for randomized ID. */
} ls_id_config_t;

/**
 * Return default Interpolative Decomposition configuration for target rank `rank`.
 *
 * @param rank Target skeleton rank `k >= 1`.
 * @return Default `ls_id_config_t` value.
 */
LS_API ls_id_config_t ls_id_config_default(size_t rank);

/**
 * Configuration for GPU CUR matrix factorization `A ≈ C U R` using actual matrix columns `C`
 * and rows `R` (Mahoney & Drineas 2009; Sorensen & Embree 2016).
 */
typedef struct ls_cur_config {
    size_t               col_rank;     /**< Target number of skeleton columns `k_c` in `C`. */
    size_t               row_rank;     /**< Target number of skeleton rows `k_r` in `R` (`0` defaults to `col_rank`). */
    ls_id_method_t       method;       /**< `LS_ID_DIRECT` or `LS_ID_RANDOMIZED` index selection. */
    ls_cur_core_method_t core_method;  /**< `LS_CUR_LEAST_SQUARES` (`C⁺ A R⁺`) or `LS_CUR_INTERSECTION` (`A[I,J]⁺`). */
    size_t               oversampling; /**< Oversampling for randomized selection. */
    size_t               power_iters;  /**< Power iterations for randomized selection. */
    double               tol;          /**< `< 0.0` disables adaptive rank truncation. */
    double               rcond;        /**< Relative singular-value cutoff for pseudoinverse (`< 0.0` uses `max(k_c, k_r) * eps`). */
    uint64_t             seed;         /**< Deterministic PRNG seed. */
} ls_cur_config_t;

/**
 * Return default CUR decomposition configuration for column/row rank `rank`.
 *
 * @param rank Target rank `k >= 1`.
 * @return Default `ls_cur_config_t` value.
 */
LS_API ls_cur_config_t ls_cur_config_default(size_t rank);

/* Interpolative Decomposition */

/**
 * Compute a Column (`A ≈ C P`) or Row (`A ≈ P R`) Interpolative Decomposition of a dense GPU
 * matrix `A`, preserving sparsity, non-negativity, and interpretability of actual matrix
 * columns/rows (Cheng et al. 2005; Martinsson, Rokhlin & Tygert 2011).
 *
 * @param ctx    GPU execution context.
 * @param a      Input dense matrix `A` (`m × n`).
 * @param config ID configuration.
 * @param out_id Receives newly allocated ID handle (caller frees via ::ls_id_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_interpolative_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_id_config_t* config, ls_id_t** out_id);

/**
 * Query side, matrix dimensions, selected rank, and numerical rank of an ID handle.
 *
 * @param id                 ID handle.
 * @param out_side           Optional output receiving `LS_ID_COLUMN` or `LS_ID_ROW` (`NULL` ignored).
 * @param out_nrows          Optional output receiving original row count `m` (`NULL` ignored).
 * @param out_ncols          Optional output receiving original column count `n` (`NULL` ignored).
 * @param out_rank           Optional output receiving skeleton rank `k` (`NULL` ignored).
 * @param out_numerical_rank Optional output receiving detected numerical rank (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_id_info(const ls_id_t* id, ls_id_side_t* out_side, size_t* out_nrows, size_t* out_ncols, size_t* out_rank, size_t* out_numerical_rank);

/**
 * Copy the 0-based selected skeleton column (or row) indices `J` (or `I`) into `out_indices`.
 *
 * @param id          ID handle.
 * @param out_indices Pre-allocated host array of length `len`.
 * @param len         Must equal the ID rank `k`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_id_indices(const ls_id_t* id, size_t* out_indices, size_t len);

/**
 * Extract the skeleton matrix `C = A[:, J]` (`m × k`, column ID) or `R = A[I, :]` (`k × n`,
 * row ID) as a dense GPU matrix.
 *
 * @param ctx     GPU execution context.
 * @param id      ID handle.
 * @param out_mat Receives newly allocated skeleton matrix (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_id_skeleton(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);

/**
 * Extract the interpolation coefficient matrix `P` (`k × n` for column ID, `m × k` for row ID).
 *
 * @param ctx     GPU execution context.
 * @param id      ID handle.
 * @param out_mat Receives newly allocated interpolation matrix (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_id_interp(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);

/**
 * Reconstruct the full dense approximation `Â = C P` (column ID) or `Â = P R` (row ID).
 *
 * @param ctx     GPU execution context.
 * @param id      ID handle.
 * @param out_mat Receives newly allocated `m × n` dense matrix (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_id_reconstruct(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);

/**
 * Apply the factored ID approximation to a vector `y ← Â x` in `O((m + n) k)` time without
 * forming `Â`.
 *
 * @param ctx GPU execution context.
 * @param id  ID handle.
 * @param x   Input vector of length `n`.
 * @param y   Pre-allocated output vector of length `m`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_id_apply(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);

/**
 * Apply the transposed ID approximation to a vector `y ← Âᵀ x` in `O((m + n) k)` time.
 *
 * @param ctx GPU execution context.
 * @param id  ID handle.
 * @param x   Input vector of length `m`.
 * @param y   Pre-allocated output vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_id_apply_transpose(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);

/**
 * Destroy an Interpolative Decomposition handle and release its GPU buffers.
 *
 * @param id Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_id_destroy(ls_id_t* id);

/* CUR Matrix Factorization */

/**
 * Compute a CUR matrix factorization `A ≈ C U R` of a dense GPU matrix `A`, where
 * `C = A[:, J]` (`m × k_c`), `R = A[I, :]` (`k_r × n`), and `U` (`k_c × k_r`) is the core
 * matrix (Mahoney & Drineas 2009; Sorensen & Embree 2016).
 *
 * @param ctx     GPU execution context.
 * @param a       Input dense matrix `A` (`m × n`).
 * @param config  CUR configuration.
 * @param out_cur Receives newly allocated CUR handle (caller frees via ::ls_cur_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_cur_config_t* config, ls_cur_t** out_cur);

/**
 * Query matrix dimensions and selected column/row ranks of a CUR handle.
 *
 * @param cur          CUR handle.
 * @param out_nrows    Optional output receiving row count `m` (`NULL` ignored).
 * @param out_ncols    Optional output receiving column count `n` (`NULL` ignored).
 * @param out_col_rank Optional output receiving selected column count `k_c` (`NULL` ignored).
 * @param out_row_rank Optional output receiving selected row count `k_r` (`NULL` ignored).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_cur_info(const ls_cur_t* cur, size_t* out_nrows, size_t* out_ncols, size_t* out_col_rank, size_t* out_row_rank);

/**
 * Copy the 0-based selected column indices `J` of length `k_c` into `out_indices`.
 *
 * @param cur         CUR handle.
 * @param out_indices Pre-allocated host array of length `len`.
 * @param len         Must equal `k_c`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_cur_col_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);

/**
 * Copy the 0-based selected row indices `I` of length `k_r` into `out_indices`.
 *
 * @param cur         CUR handle.
 * @param out_indices Pre-allocated host array of length `len`.
 * @param len         Must equal `k_r`.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.
 */
LS_API ls_status_t ls_cur_row_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);

/**
 * Extract the column skeleton matrix `C = A[:, J]` (`m × k_c`).
 *
 * @param ctx   GPU execution context.
 * @param cur   CUR handle.
 * @param out_c Receives newly allocated dense matrix `C` (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_c(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_c);

/**
 * Extract the core linking matrix `U` (`k_c × k_r`).
 *
 * @param ctx   GPU execution context.
 * @param cur   CUR handle.
 * @param out_u Receives newly allocated dense matrix `U` (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_u(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_u);

/**
 * Extract the row skeleton matrix `R = A[I, :]` (`k_r × n`).
 *
 * @param ctx   GPU execution context.
 * @param cur   CUR handle.
 * @param out_r Receives newly allocated dense matrix `R` (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_r(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_r);

/**
 * Reconstruct the full dense approximation `Â = C U R` (`m × n`).
 *
 * @param ctx     GPU execution context.
 * @param cur     CUR handle.
 * @param out_mat Receives newly allocated dense matrix `Â` (caller frees via ::ls_dense_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_reconstruct(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_mat);

/**
 * Apply the factored CUR approximation `y ← C (U (R x))` in `O(m k_c + k_c k_r + k_r n)` time.
 *
 * @param ctx GPU execution context.
 * @param cur CUR handle.
 * @param x   Input vector of length `n`.
 * @param y   Pre-allocated output vector of length `m`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_apply(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);

/**
 * Apply the transposed CUR approximation `y ← Rᵀ (Uᵀ (Cᵀ x))`.
 *
 * @param ctx GPU execution context.
 * @param cur CUR handle.
 * @param x   Input vector of length `m`.
 * @param y   Pre-allocated output vector of length `n`.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_cur_apply_transpose(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);

/**
 * Destroy a CUR decomposition handle and release its GPU buffers.
 *
 * @param cur Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_cur_destroy(ls_cur_t* cur);

/* ============================================================================
 * GPU Stochastic Trace & Diagonal Estimation (Hutch++ / SLQ / XTrace / XDiag)
 * ============================================================================ */

/** Random probe vector distribution for stochastic trace and diagonal estimators. */
typedef int32_t ls_probe_dist_t;
/** Independent Rademacher entries `±1` (minimum variance for diagonal entries). */
#define LS_PROBE_RADEMACHER ((ls_probe_dist_t)0)
/** Independent standard normal entries `N(0, 1)`. */
#define LS_PROBE_GAUSSIAN   ((ls_probe_dist_t)1)
/** Uniformly distributed on the radius-`√n` sphere (`‖ω‖₂ = √n`, optimal for XTrace). */
#define LS_PROBE_SPHERE     ((ls_probe_dist_t)2)

/** Scalar matrix function `f(A)` supported by implicit Hutch++ / SLQ trace estimators. */
typedef int32_t ls_matfun_kind_t;
/** Log-determinant `tr(log(A)) = log det(A)` for SPD `A`. */
#define LS_MATFUN_LOG     ((ls_matfun_kind_t)0)
/** Exponential trace `tr(exp(param * A))` (partition function / Estrada index). */
#define LS_MATFUN_EXP     ((ls_matfun_kind_t)1)
/** Inverse trace `tr((A + param * I)⁻¹)` (resolvent / generalized cross-validation). */
#define LS_MATFUN_INV     ((ls_matfun_kind_t)2)
/** Square-root trace `tr(A^(1/2))` (nuclear norm for PSD `A`). */
#define LS_MATFUN_SQRT    ((ls_matfun_kind_t)3)
/** Fractional power trace `tr(A^param)` (Schatten-`p` norm / spectral moments). */
#define LS_MATFUN_POW     ((ls_matfun_kind_t)4)
/** Von Neumann entropy `-tr(A log(A))` for PSD density operators `A`. */
#define LS_MATFUN_ENTROPY ((ls_matfun_kind_t)5)

/**
 * Configuration for the variance-reduced `Hutch++` stochastic trace estimator
 * (Meyer, Musco, Musco & Woodruff 2021), achieving `O(1/m)` error with `m` matvecs
 * instead of Hutchinson's `O(1/√m)`.
 */
typedef struct ls_hutchpp_config {
    size_t          sketch_dim;   /**< Subspace sketch dimension `s` (uses `2 s` matvecs for exact low-rank trace). */
    size_t          num_probes;   /**< Number of Hutchinson residual probes `g` on the deflated operator `(I - Q Qᵀ) A (I - Q Qᵀ)`. */
    size_t          power_iters;  /**< Optional subspace power iterations `q` to sharpen range basis `Q`. */
    ls_probe_dist_t distribution; /**< Probe distribution (`LS_PROBE_RADEMACHER`, `GAUSSIAN`, or `SPHERE`). */
    uint64_t        seed;         /**< Deterministic PRNG seed. */
} ls_hutchpp_config_t;

/**
 * Return default `Hutch++` configuration partitioning a budget of `total_matvecs` optimally
 * between sketch basis construction and residual Hutchinson probes (`s ≈ m/3`, `g ≈ m/3`).
 *
 * @param total_matvecs Target total matrix-vector product budget.
 * @return Default `ls_hutchpp_config_t` value.
 */
LS_API ls_hutchpp_config_t ls_hutchpp_config_default(size_t total_matvecs);

/**
 * Configuration for implicit matrix-function trace estimation `tr(f(A))` combining `Hutch++`
 * variance reduction with Stochastic Lanczos Quadrature (`SLQ`; Ubaru, Chen & Saad 2017;
 * Persson, Cortinovis & Kressner 2022).
 */
typedef struct ls_matfun_trace_config {
    ls_hutchpp_config_t hutchpp;         /**< Underlying `Hutch++` sketch and probe parameters. */
    size_t              lanczos_steps;   /**< Number of Lanczos quadrature steps per quadratic form `vᵀ f(A) v`. */
    int                 sketch_function; /**< Subspace sketching mode: `< 0` auto-selects, `0` sketches `A S`, `> 0` sketches `f(A) S`. */
} ls_matfun_trace_config_t;

/**
 * Return default matrix-function trace (`Hutch++` + `SLQ`) configuration.
 *
 * @param sketch_dim    Low-rank subspace sketch dimension `s`.
 * @param num_probes    Number of residual SLQ probes `g`.
 * @param lanczos_steps Lanczos quadrature order per probe.
 * @return Default `ls_matfun_trace_config_t` value.
 */
LS_API ls_matfun_trace_config_t ls_matfun_trace_config_default(size_t sketch_dim, size_t num_probes, size_t lanczos_steps);

/**
 * Configuration for exchangeability-based `XTrace` and `XDiag` estimators
 * (Epperly, Tropp & Webber 2024), reusing every test vector for both low-rank deflation
 * and trace/diagonal estimation via leave-one-out orthogonalization.
 */
typedef struct ls_xtrace_config {
    size_t          num_samples;  /**< Number of test vectors `m` (`>= 2`). */
    ls_probe_dist_t distribution; /**< Probe distribution (`LS_PROBE_SPHERE` default for XTrace, `LS_PROBE_RADEMACHER` for XDiag). */
    uint64_t        seed;         /**< Deterministic PRNG seed. */
} ls_xtrace_config_t;

/**
 * Return default `XTrace` configuration using spherical probes (`LS_PROBE_SPHERE`).
 *
 * @param num_samples Number of test vectors `m`.
 * @return Default `ls_xtrace_config_t` value for `XTrace`.
 */
LS_API ls_xtrace_config_t ls_xtrace_config_default(size_t num_samples);

/**
 * Return default `XDiag` configuration using Rademacher probes (`LS_PROBE_RADEMACHER`).
 *
 * @param num_samples Number of test vectors `m`.
 * @return Default `ls_xtrace_config_t` value for `XDiag`.
 */
LS_API ls_xtrace_config_t ls_xdiag_config_default(size_t num_samples);

/** Output summary returned by `Hutch++`, `SLQ`, `XTrace`, and `XDiag` estimators. */
typedef struct ls_trace_result {
    double trace;          /**< Total trace estimate `low_rank_trace + residual_trace`. */
    double std_error;      /**< Empirical standard error estimate of `trace`. */
    double low_rank_trace; /**< Deterministic trace contribution from the captured low-rank subspace. */
    double residual_trace; /**< Stochastic trace contribution from the deflated residual. */
    size_t matvecs;        /**< Total matrix-vector products consumed. */
    size_t sketch_rank;    /**< Effective orthonormal basis rank used for deflation. */
} ls_trace_result_t;

/* Hutch++ Explicit Trace Estimation */

/**
 * Estimate `tr(A)` of a square CSR matrix `A` using the variance-reduced `Hutch++` algorithm
 * (Meyer, Musco, Musco & Woodruff 2021).
 *
 * @param ctx        GPU execution context.
 * @param a          Square CSR matrix `A` (`n × n`).
 * @param config     `Hutch++` configuration.
 * @param out_result Output struct populated with trace estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(A)` of a square dense matrix `A` using `Hutch++`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square dense matrix `A` (`n × n`).
 * @param config     `Hutch++` configuration.
 * @param out_result Output struct populated with trace estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(A)` of an implicit matrix-free linear operator `A` using `Hutch++`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Operator dimension `n`.
 * @param apply_fn   Callback evaluating `y = A x`.
 * @param user_data  Opaque context forwarded to `apply_fn`.
 * @param config     `Hutch++` configuration.
 * @param out_result Output struct populated with trace estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);

/* Hutch++ Implicit Matrix-Function Trace Estimation (SLQ & Expokit expmv) */

/**
 * Estimate `tr(f(A))` for a symmetric sparse CSR matrix `A` using `Hutch++` combined with
 * Stochastic Lanczos Quadrature (`SLQ`; Ubaru, Chen & Saad 2017; Persson et al. 2022).
 *
 * @param ctx        GPU execution context.
 * @param a          Square symmetric CSR matrix `A` (must be SPD for `LOG`, `SQRT`, `POW`, `ENTROPY`).
 * @param func_kind  Matrix function selector (`LS_MATFUN_*`).
 * @param param      Function parameter (`t` for `EXP`, shift `σ` for `INV`, exponent `p` for `POW`;
 *                   ignored for `LOG`, `SQRT`, `ENTROPY`).
 * @param config     `Hutch++` + `SLQ` configuration.
 * @param out_result Output struct populated with `tr(f(A))` estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_fun_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(f(A))` for a symmetric dense matrix `A` using `Hutch++` + `SLQ`.
 *
 * @param ctx        GPU execution context.
 * @param a          Square symmetric dense matrix `A`.
 * @param func_kind  Matrix function selector (`LS_MATFUN_*`).
 * @param param      Function parameter (used by `EXP`, `INV`, `POW`).
 * @param config     `Hutch++` + `SLQ` configuration.
 * @param out_result Output struct populated with `tr(f(A))` estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_fun_dense(const ls_context_t* ctx, const ls_dense_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(exp(t A))` for a general or symmetric sparse CSR matrix `A` by wrapping
 * Expokit `expmv` actions inside `Hutch++` (supports non-symmetric `A` when `symmetric == 0`).
 *
 * @param ctx            GPU execution context.
 * @param a              Square CSR matrix `A`.
 * @param t              Scalar exponent multiplier `t`.
 * @param symmetric      Non-zero if `A = Aᵀ` (uses Lanczos `expmv`), zero for general Arnoldi `expmv`.
 * @param expmv_config   Optional `expmv` config (`NULL` uses ::ls_expmv_config_default()).
 * @param hutchpp_config `Hutch++` sketch/probe configuration.
 * @param out_result     Output struct populated with `tr(exp(t A))` estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(exp(t A))` for a general or symmetric dense matrix `A` via `Hutch++` + `expmv`.
 *
 * @param ctx            GPU execution context.
 * @param a              Square dense matrix `A`.
 * @param t              Scalar exponent multiplier `t`.
 * @param symmetric      Non-zero if `A = Aᵀ`, zero for general `A`.
 * @param expmv_config   Optional `expmv` config (`NULL` uses ::ls_expmv_config_default()).
 * @param hutchpp_config `Hutch++` sketch/probe configuration.
 * @param out_result     Output struct populated with `tr(exp(t A))` estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_hutchpp_trace_expmv_dense(const ls_context_t* ctx, const ls_dense_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);

/* XTrace & XDiag Exchangeability-Based Trace & Diagonal Estimation */

/**
 * Estimate `tr(A)` of a square CSR matrix `A` using the exchangeability-based `XTrace`
 * estimator (Epperly, Tropp & Webber 2024), achieving strictly lower variance than `Hutch++`
 * at the same matvec budget via leave-one-out subspace deflation.
 *
 * @param ctx        GPU execution context.
 * @param a          Square CSR matrix `A`.
 * @param config     `XTrace` configuration.
 * @param out_result Output struct populated with trace estimate and empirical standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(A)` of a square dense matrix `A` using `XTrace` (Epperly, Tropp & Webber 2024).
 *
 * @param ctx        GPU execution context.
 * @param a          Square dense matrix `A`.
 * @param config     `XTrace` configuration.
 * @param out_result Output struct populated with trace estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);

/**
 * Estimate `tr(A)` of an implicit matrix-free operator `A` using `XTrace`.
 *
 * @param ctx        GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Operator dimension `n`.
 * @param apply_fn   Callback evaluating `y = A x`.
 * @param user_data  Opaque context forwarded to `apply_fn`.
 * @param config     `XTrace` configuration.
 * @param out_result Output struct populated with trace estimate and standard error.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);

/**
 * Simultaneously estimate `diag(A)` (with entrywise standard errors) and `tr(A)` for a
 * symmetric CSR matrix `A` using `XDiag` (Epperly, Tropp & Webber 2024).
 *
 * @param ctx         GPU execution context.
 * @param a           Square symmetric CSR matrix `A`.
 * @param config      `XDiag` configuration (typically from ::ls_xdiag_config_default()).
 * @param out_result  Optional output receiving trace summary (`NULL` ignored).
 * @param out_diag    Receives newly allocated vector estimating `diag(A)` (caller frees via
 *                    ::ls_vec_destroy()).
 * @param out_diag_se Optional output receiving entrywise standard-error vector (`NULL` skips;
 *                    caller frees via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_diag_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/**
 * Simultaneously estimate `diag(A)` and `tr(A)` for a symmetric dense matrix `A` using `XDiag`.
 *
 * @param ctx         GPU execution context.
 * @param a           Square symmetric dense matrix `A`.
 * @param config      `XDiag` configuration.
 * @param out_result  Optional output receiving trace summary (`NULL` ignored).
 * @param out_diag    Receives newly allocated diagonal estimate vector (caller frees via ::ls_vec_destroy()).
 * @param out_diag_se Optional output receiving entrywise standard errors (`NULL` skips; caller frees
 *                    via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_diag_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/**
 * Simultaneously estimate `diag(A)` and `tr(A)` for an implicit symmetric matrix-free
 * operator `A` using `XDiag`.
 *
 * @param ctx         GPU execution context.
 * @param dtype       Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n           Operator dimension `n`.
 * @param apply_fn    Callback evaluating `y = A x` for symmetric `A`.
 * @param user_data   Opaque context forwarded to `apply_fn`.
 * @param config      `XDiag` configuration.
 * @param out_result  Optional output receiving trace summary (`NULL` ignored).
 * @param out_diag    Receives newly allocated diagonal estimate vector (caller frees via ::ls_vec_destroy()).
 * @param out_diag_se Optional output receiving entrywise standard errors (`NULL` skips; caller frees
 *                    via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_diag_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/**
 * Estimate `diag(A)` and `tr(A)` for a general non-symmetric dense matrix `A` using
 * two-sided `XDiag` (applying both `A` and `Aᵀ`).
 *
 * @param ctx         GPU execution context.
 * @param a           Square non-symmetric dense matrix `A`.
 * @param config      `XDiag` configuration.
 * @param out_result  Optional output receiving trace summary (`NULL` ignored).
 * @param out_diag    Receives newly allocated diagonal estimate vector (caller frees via ::ls_vec_destroy()).
 * @param out_diag_se Optional output receiving entrywise standard errors (`NULL` skips; caller frees
 *                    via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_diag_nonsym_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/**
 * Estimate `diag(A)` and `tr(A)` for a general non-symmetric sparse CSR matrix `A` using
 * two-sided `XDiag` (applying both `A` and `Aᵀ`).
 *
 * @param ctx         GPU execution context.
 * @param a           Square non-symmetric CSR matrix `A`.
 * @param config      `XDiag` configuration.
 * @param out_result  Optional output receiving trace summary (`NULL` ignored).
 * @param out_diag    Receives newly allocated diagonal estimate vector (caller frees via ::ls_vec_destroy()).
 * @param out_diag_se Optional output receiving entrywise standard errors (`NULL` skips; caller frees
 *                    via ::ls_vec_destroy()).
 * @return `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_xtrace_diag_nonsym_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/* ============================================================================
 * Hardware Tensor Core & Low-Precision Mixed-Precision (f16 / bf16 / tf32)
 * ============================================================================ */

/** Low-precision Tensor Core / MMA compute format selector. */
typedef int32_t ls_low_precision_t;
/** Disabled — use native full-precision `f32`/`f64` arithmetic. */
#define LS_LOWP_NONE ((ls_low_precision_t)-1)
/** IEEE-754 binary16 (`f16`) inputs with `f32` accumulation (SM 7.0+ Volta / Tensor Cores). */
#define LS_LOWP_F16  ((ls_low_precision_t)0)
/** Brain floating-point (`bf16`) inputs with `f32` accumulation (SM 8.0+ Ampere+; same exponent range as `f32`). */
#define LS_LOWP_BF16 ((ls_low_precision_t)1)
/** TensorFloat-32 (`tf32`, 19-bit) inputs with `f32` accumulation (SM 8.0+ Ampere+). */
#define LS_LOWP_TF32 ((ls_low_precision_t)2)

/** Iterative refinement update strategy for low-precision mixed-precision solvers. */
typedef int32_t ls_refinement_strategy_t;
/** Classical stationary iterative refinement `x_{k+1} = x_k + M⁻¹ r_k` (requires `κ(A) < u_low⁻¹`). */
#define LS_REFINEMENT_CLASSICAL ((ls_refinement_strategy_t)0)
/** Preconditioned `GMRES-IR` (Carson & Higham 2018), converging even for `κ(A)` up to `u_low⁻¹ u_work⁻¹/²`. */
#define LS_REFINEMENT_GMRES_IR  ((ls_refinement_strategy_t)1)

/** Hardware Tensor Core / cooperative-matrix capability flags for an active GPU context. */
typedef struct ls_tensor_core_capabilities {
    int f16_f32;  /**< Non-zero if hardware `f16 × f16 -> f32` Tensor Core MMA is supported. */
    int bf16_f32; /**< Non-zero if hardware `bf16 × bf16 -> f32` Tensor Core MMA is supported. */
    int tf32_f32; /**< Non-zero if hardware `tf32 × tf32 -> f32` Tensor Core MMA is supported. */
    int f16_f16;  /**< Non-zero if hardware `f16 × f16 -> f16` Tensor Core MMA is supported. */
} ls_tensor_core_capabilities_t;

/**
 * Configuration for three-precision Tensor Core iterative refinement (`f16`/`bf16`/`tf32`
 * factorization accelerated to full `f32` or `f64` accuracy; Carson & Higham 2018).
 */
typedef struct ls_lowp_refinement_config {
    ls_low_precision_t       precision;     /**< Low-precision factorization/GEMM format (`LS_LOWP_F16`, `BF16`, or `TF32`). */
    ls_refinement_strategy_t strategy;      /**< `LS_REFINEMENT_CLASSICAL` or `LS_REFINEMENT_GMRES_IR` (recommended for `f16`/`bf16`). */
    int                      equilibrate;   /**< Non-zero to apply Ruiz/diagonal equilibration before low-precision conversion (avoids `f16` overflow). */
    size_t                   max_iters;     /**< Maximum outer iterative refinement steps. */
    size_t                   gmres_restart; /**< Restart dimension `m` when `strategy == LS_REFINEMENT_GMRES_IR`. */
    double                   rtol;          /**< Target relative backward residual tolerance. */
    double                   atol;          /**< Target absolute residual tolerance. */
} ls_lowp_refinement_config_t;

/**
 * Return recommended low-precision iterative refinement configuration targeting full `f64`
 * accuracy using `GMRES-IR` and equilibration (Carson & Higham 2018).
 *
 * @param precision Low-precision compute format (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @return Recommended `ls_lowp_refinement_config_t` for `f64` systems.
 */
LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f64(ls_low_precision_t precision);

/**
 * Return recommended low-precision iterative refinement configuration targeting full `f32`
 * accuracy.
 *
 * @param precision Low-precision compute format (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @return Recommended `ls_lowp_refinement_config_t` for `f32` systems.
 */
LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f32(ls_low_precision_t precision);

/* Hardware Tensor Core Capability Queries */

/**
 * Query detailed hardware Tensor Core / cooperative-matrix capabilities for the device
 * associated with `ctx`.
 *
 * @param ctx      GPU execution context.
 * @param out_caps Output struct populated with supported mixed-precision MMA modes.
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_tensor_core_capabilities(const ls_context_t* ctx, ls_tensor_core_capabilities_t* out_caps);

/**
 * Check whether the GPU device in `ctx` natively supports hardware Tensor Core execution
 * for a specific low-precision format.
 *
 * @param ctx       GPU execution context.
 * @param precision Low-precision format to test (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @return `1` if hardware-accelerated Tensor Core support is available, `0` otherwise
 *         (software/emulated fallback remains available on all backends).
 */
LS_API int         ls_supports_tensor_core(const ls_context_t* ctx, ls_low_precision_t precision);

/* Mixed-Precision Tensor Core GEMM / SpMM / SDDMM */

/**
 * Mixed-precision Tensor Core dense matrix multiplication `C ← α op(A) op(B) + β C` on
 * `f32` matrices, down-converting tiles on the fly to `precision` (`f16`, `bf16`, or `tf32`)
 * and accumulating in `f32`.
 *
 * @param ctx       GPU execution context.
 * @param precision Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @param trans_a   Transpose operation on `A`.
 * @param trans_b   Transpose operation on `B`.
 * @param alpha     Scalar multiplier `α`.
 * @param a         Left `f32` dense matrix `A`.
 * @param b         Right `f32` dense matrix `B`.
 * @param beta      Scalar multiplier `β`.
 * @param c         Input/output `f32` dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH` (inputs must be `f32`),
 *         `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_gemm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    ls_transpose_t      trans_b,
    float               alpha,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    float               beta,
    ls_dense_t*         c
);

/**
 * Mixed-precision Tensor Core sparse-dense matrix multiplication `C ← α op(A) B + β C` on
 * `f32` matrices with on-the-fly low-precision tiles and `f32` accumulation.
 *
 * @param ctx       GPU execution context.
 * @param precision Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @param trans_a   Transpose operation on `A`.
 * @param alpha     Scalar multiplier `α`.
 * @param a         Input `f32` CSR matrix `A`.
 * @param b         Input `f32` dense matrix `B`.
 * @param beta      Scalar multiplier `β`.
 * @param c         Input/output `f32` dense matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_spmm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    float               alpha,
    const ls_csr_t*     a,
    const ls_dense_t*   b,
    float               beta,
    ls_dense_t*         c
);

/**
 * Mixed-precision Tensor Core Sampled Dense-Dense Matrix Multiplication (`SDDMM`):
 * `C ← α (op(A) op(B)) ⊙ spy(C) + β C` on `f32` matrices with low-precision inner tiles.
 *
 * @param ctx       GPU execution context.
 * @param precision Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
 * @param trans_a   Transpose operation on `A`.
 * @param trans_b   Transpose operation on `B`.
 * @param alpha     Scalar multiplier `α`.
 * @param a         Left `f32` dense matrix `A`.
 * @param b         Right `f32` dense matrix `B`.
 * @param beta      Scalar multiplier `β`.
 * @param c         Input/output `f32` CSR matrix `C`.
 * @return `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_csr_sddmm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    ls_transpose_t      trans_b,
    float               alpha,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    float               beta,
    ls_csr_t*           c
);

/* Optional Tensor Core Supernodal Low-Precision Hooks on Sparse Direct Solvers */

/**
 * Enable or disable low-precision Tensor Core acceleration (`f16`, `bf16`, `tf32`, or
 * `LS_LOWP_NONE`) for dense supernodal Schur-complement updates inside an `f32` sparse
 * Cholesky solver handle.
 *
 * @param solver    Analyzed `f32` sparse Cholesky solver handle.
 * @param precision Target low-precision mode (`LS_LOWP_NONE` restores standard `f32`).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.
 */
LS_API ls_status_t ls_sparse_cholesky_set_low_precision(ls_sparse_cholesky_t* solver, ls_low_precision_t precision);

/**
 * Enable or disable low-precision Tensor Core acceleration (`f16`, `bf16`, `tf32`, or
 * `LS_LOWP_NONE`) for dense supernodal updates inside an `f32` sparse LU solver handle.
 *
 * @param solver    Analyzed `f32` sparse LU solver handle.
 * @param precision Target low-precision mode (`LS_LOWP_NONE` restores standard `f32`).
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.
 */
LS_API ls_status_t ls_sparse_lu_set_low_precision(ls_sparse_lu_t* solver, ls_low_precision_t precision);

/* Low-Precision Mixed-Precision Iterative Refinement (f16 / bf16 / tf32 -> f32 / f64) */

/**
 * Solve a dense SPD linear system `A x = b` (`f32` or `f64`) by factorizing `A` via
 * low-precision Tensor Core Cholesky (`f16`/`bf16`/`tf32`) and recovering full working
 * precision via `GMRES-IR` or classical iterative refinement (Carson & Higham 2018).
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD dense matrix `A` (`f32` or `f64`).
 * @param b          Right-hand side vector `b` matching `a`'s dtype.
 * @param x          Output solution vector `x` matching `a`'s dtype.
 * @param config     Optional low-precision refinement config (`NULL` selects default for `a`'s dtype).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_dense_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

/**
 * Solve a general dense linear system `A x = b` (`f32` or `f64`) using low-precision Tensor
 * Core LU factorization (`f16`/`bf16`/`tf32`) accelerated to full working precision via
 * `GMRES-IR` or classical iterative refinement (Carson & Higham 2018).
 *
 * @param ctx        GPU execution context.
 * @param a          Square general dense matrix `A` (`f32` or `f64`).
 * @param b          Right-hand side vector `b`.
 * @param x          Output solution vector `x`.
 * @param config     Optional low-precision refinement config (`NULL` selects default).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_dense_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

/**
 * Solve a sparse SPD linear system `A x = b` (`f32` or `f64`) using a Tensor Core low-precision
 * `f32` sparse Cholesky factorization `solver_f32` coupled with `GMRES-IR` / classical
 * iterative refinement to recover full working precision.
 *
 * @param ctx        GPU execution context.
 * @param a          Square SPD CSR matrix `A` (`f32` or `f64`).
 * @param solver_f32 Analyzed `f32` sparse Cholesky solver handle (configured and factorized internally).
 * @param b          Right-hand side vector `b` matching `a`'s dtype.
 * @param x          Output solution vector `x` matching `a`'s dtype.
 * @param config     Optional low-precision refinement config (`NULL` selects default).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_cholesky_t*              solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

/**
 * Solve a general sparse linear system `A x = b` (`f32` or `f64`) using a Tensor Core
 * low-precision `f32` sparse LU factorization `solver_f32` coupled with `GMRES-IR` /
 * classical iterative refinement.
 *
 * @param ctx        GPU execution context.
 * @param a          Square general CSR matrix `A` (`f32` or `f64`).
 * @param solver_f32 Analyzed `f32` sparse LU solver handle.
 * @param b          Right-hand side vector `b` matching `a`'s dtype.
 * @param x          Output solution vector `x` matching `a`'s dtype.
 * @param config     Optional low-precision refinement config (`NULL` selects default).
 * @param out_report Optional refinement report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mixed_precision_sparse_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_lu_t*                    solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

/* ============================================================================
 * Multi-GPU & Distributed Linear Algebra (cuDSS MG / cuSPARSE Mg Parity)
 * ============================================================================ */

/** Opaque handle to a multi-GPU execution context spanning multiple CUDA or WebGPU devices. */
typedef struct ls_mg_context         ls_mg_context_t;
/** Opaque handle to a multi-GPU nested-dissection / multifrontal sparse Cholesky solver. */
typedef struct ls_mg_sparse_cholesky ls_mg_sparse_cholesky_t;
/** Opaque handle to a multi-GPU symmetric indefinite sparse `L D Lᵀ` solver. */
typedef struct ls_mg_sparse_ldlt     ls_mg_sparse_ldlt_t;
/** Opaque handle to a multi-GPU general nonsymmetric sparse LU solver. */
typedef struct ls_mg_sparse_lu       ls_mg_sparse_lu_t;

/** Distributed / multi-GPU preconditioner selector for `ls_mg_*_solve` Krylov solvers. */
typedef int32_t ls_dist_precond_t;
/** No preconditioning (`M = I`). */
#define LS_DIST_PRECOND_IDENTITY              ((ls_dist_precond_t)0)
/** Distributed diagonal Jacobi preconditioning. */
#define LS_DIST_PRECOND_JACOBI                ((ls_dist_precond_t)1)
/** Block-Jacobi with per-GPU local `IC(0)` incomplete Cholesky factorizations. */
#define LS_DIST_PRECOND_BLOCK_JACOBI_IC0      ((ls_dist_precond_t)2)
/** Block-Jacobi with per-GPU local `ILU(0)` incomplete LU factorizations. */
#define LS_DIST_PRECOND_BLOCK_JACOBI_ILU0     ((ls_dist_precond_t)3)
/** Block-Jacobi with per-GPU exact sparse Cholesky subdomain solves. */
#define LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY ((ls_dist_precond_t)4)
/** Block-Jacobi with per-GPU exact sparse LU subdomain solves. */
#define LS_DIST_PRECOND_BLOCK_JACOBI_LU       ((ls_dist_precond_t)5)
/** Distributed overlapping Restricted Additive Schwarz (`RAS`) across GPU partitions. */
#define LS_DIST_PRECOND_RAS                   ((ls_dist_precond_t)6)

/* Topology & MPI Discovery */

/**
 * Query the number of CUDA-capable GPUs visible to the current process.
 *
 * @param out_count Receives the CUDA device count (`0` if CUDA is unavailable or unbuilt).
 * @return `LS_OK` on success or `LS_ERR_NULL_POINTER`.
 */
LS_API ls_status_t ls_cuda_device_count(size_t* out_count);

/**
 * Query whether this build of `libresparse` was compiled with MPI distributed-memory support.
 *
 * @return `1` if MPI support is enabled, `0` otherwise.
 */
LS_API int         ls_mpi_is_available(void);

/* Multi-GPU Context Lifecycle */

/**
 * Create a multi-GPU context targeting a specific list of CUDA device ordinals,
 * automatically enabling peer-to-peer (`P2P` / NVLink) access where supported.
 *
 * @param ordinals    Host array of `num_devices` CUDA GPU ordinals (e.g., `{0, 1, 2, 3}`).
 * @param num_devices Number of GPUs (`>= 1`).
 * @param out_ctx     Receives newly allocated multi-GPU context handle (caller frees via
 *                    ::ls_mg_context_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_UNSUPPORTED`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_context_create_cuda(
    const size_t*     ordinals,
    size_t            num_devices,
    ls_mg_context_t** out_ctx
);

/**
 * Create a multi-GPU context spanning all visible CUDA GPUs in the node.
 *
 * @param out_ctx Receives newly allocated multi-GPU context handle (caller frees via
 *                ::ls_mg_context_destroy()).
 * @return `LS_OK` on success, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_context_create_all_cuda(ls_mg_context_t** out_ctx);

/**
 * Create a multi-GPU AMD HIP / ROCm context spanning the specified HIP device ordinals.
 *
 * @param ordinals    Array of `num_devices` 0-based AMD HIP device ordinals.
 * @param num_devices Number of GPUs (`>= 1`).
 * @param out_ctx     Receives newly allocated multi-GPU context handle (caller frees via
 *                    ::ls_mg_context_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_BACKEND_UNAVAILABLE`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_context_create_hip(
    const size_t*     ordinals,
    size_t            num_devices,
    ls_mg_context_t** out_ctx
);

/**
 * Create a multi-GPU / multi-partition context backed by `num_devices` WebGPU device
 * partitions.
 *
 * @param num_devices Number of logical GPU partitions (`>= 1`).
 * @param out_ctx     Receives newly allocated multi-GPU context handle (caller frees via
 *                    ::ls_mg_context_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_context_create_wgpu(size_t num_devices, ls_mg_context_t** out_ctx);

/**
 * Create a multi-GPU context with automatic backend selection (preferring CUDA when
 * available, falling back to WebGPU).
 *
 * @param num_devices Requested number of devices (`0` uses all available devices).
 * @param out_ctx     Receives newly allocated multi-GPU context handle (caller frees via
 *                    ::ls_mg_context_destroy()).
 * @return `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_context_create_auto(size_t num_devices, ls_mg_context_t** out_ctx);

/**
 * Query the number of devices managed by a multi-GPU context.
 *
 * @param ctx Multi-GPU context handle (`NULL` returns `0`).
 * @return Number of devices in `ctx`.
 */
LS_API size_t      ls_mg_context_num_devices(const ls_mg_context_t* ctx);

/**
 * Query whether CUDA peer-to-peer (`P2P` / NVLink) transfers are active between GPUs in `ctx`.
 *
 * @param ctx Multi-GPU context handle (`NULL` returns `0`).
 * @return `1` if CUDA P2P is enabled, `0` otherwise.
 */
LS_API int         ls_mg_context_cuda_p2p_enabled(const ls_mg_context_t* ctx);

/**
 * Destroy a multi-GPU context and release all device resources.
 *
 * @param ctx Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void        ls_mg_context_destroy(ls_mg_context_t* ctx);

/* Multi-GPU Multifrontal Sparse Cholesky (cuDSS MG Parity) */

/**
 * Perform multi-GPU nested-dissection symbolic analysis for sparse Cholesky factorization
 * `P A Pᵀ = L Lᵀ`, partitioning independent subtrees across the GPUs in `mg_ctx` and
 * identifying the top-level Schur separator (cuDSS MG parity).
 *
 * @param mg_ctx     Multi-GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension `n`.
 * @param row_ptr    Host CSR row-pointer array of length `n + 1`.
 * @param col_idx    Host CSR column-index array of length `row_ptr[n]`.
 * @param ordering   Fill-reducing ordering strategy for local subdomains.
 * @param out_solver Receives newly allocated multi-GPU Cholesky solver handle (caller frees
 *                   via ::ls_mg_sparse_cholesky_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_cholesky_analyze(
    const ls_mg_context_t*    mg_ctx,
    ls_dtype_t                dtype,
    size_t                    n,
    const int32_t*            row_ptr,
    const int32_t*            col_idx,
    ls_ordering_t             ordering,
    ls_mg_sparse_cholesky_t** out_solver
);

/**
 * Numerically factorize `A` across all GPUs in `mg_ctx` using the analyzed multi-GPU
 * Cholesky plan.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Analyzed multi-GPU Cholesky handle.
 * @param nnz    Number of stored nonzeros matching the analyzed CSR structure.
 * @param values Host array of `nnz` numerical values (`const float*` for `LS_DTYPE_F32`,
 *               `const double*` for `LS_DTYPE_F64`).
 * @return `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`,
 *         or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_cholesky_factorize(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nnz,
    const void*              values
);

/**
 * Solve `A x = b` for a single right-hand side using a factorized multi-GPU sparse Cholesky
 * solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU Cholesky handle.
 * @param b      Host array of `n` right-hand side entries (`const float*` or `const double*`
 *               matching the solver's `dtype`).
 * @param x      Pre-allocated host array of `n` entries receiving the solution `x` (`float*`
 *               or `double*` matching `dtype`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_cholesky_solve(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    const void*              b,
    void*                    x
);

/**
 * Solve `A X = B` for `nrhs` dense column-major right-hand sides using a factorized
 * multi-GPU sparse Cholesky solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU Cholesky handle.
 * @param nrhs   Number of right-hand side columns (`>= 1`).
 * @param b      Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
 * @param x      Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_cholesky_solve_mat(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nrhs,
    const void*              b,
    void*                    x
);

/**
 * Query the size (number of DOFs) of the top-level nested-dissection Schur separator in an
 * analyzed multi-GPU sparse Cholesky solver.
 *
 * @param solver Multi-GPU Cholesky handle (`NULL` returns `0`).
 * @return Number of separator degrees of freedom.
 */
LS_API size_t ls_mg_sparse_cholesky_separator_size(const ls_mg_sparse_cholesky_t* solver);

/**
 * Destroy a multi-GPU sparse Cholesky solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void   ls_mg_sparse_cholesky_destroy(ls_mg_sparse_cholesky_t* solver);

/* Multi-GPU Symmetric Indefinite Sparse LDL^T with Exact Global Inertia */

/**
 * Perform multi-GPU nested-dissection symbolic analysis for symmetric indefinite sparse
 * `L D Lᵀ` factorization across all GPUs in `mg_ctx`.
 *
 * @param mg_ctx     Multi-GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension `n`.
 * @param row_ptr    Host CSR row-pointer array of length `n + 1`.
 * @param col_idx    Host CSR column-index array of length `row_ptr[n]`.
 * @param ordering   Fill-reducing ordering strategy for local subdomains.
 * @param config     Optional `LDLᵀ` config (`NULL` uses ::ls_ldlt_config_default()).
 * @param out_solver Receives newly allocated multi-GPU `LDLᵀ` solver handle (caller frees
 *                   via ::ls_mg_sparse_ldlt_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_ldlt_analyze(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    ls_ordering_t          ordering,
    const ls_ldlt_config_t* config,
    ls_mg_sparse_ldlt_t**  out_solver
);

/**
 * Numerically factorize a symmetric indefinite matrix `A` across all GPUs in `mg_ctx` and
 * accumulate exact global inertia across subdomains and the Schur separator.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Analyzed multi-GPU `LDLᵀ` handle.
 * @param nnz    Number of stored nonzeros.
 * @param values Host array of `nnz` values (`const float*` or `const double*` matching `dtype`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_ldlt_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nnz,
    const void*            values
);

/**
 * Solve `A x = b` for a single right-hand side using a factorized multi-GPU `L D Lᵀ` solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU `LDLᵀ` handle.
 * @param b      Host array of `n` RHS entries (`const float*` or `const double*` matching `dtype`).
 * @param x      Pre-allocated host array of `n` entries receiving solution `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_ldlt_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    const void*            b,
    void*                  x
);

/**
 * Solve `A X = B` for `nrhs` dense column-major right-hand sides using a factorized
 * multi-GPU `L D Lᵀ` solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU `LDLᵀ` handle.
 * @param nrhs   Number of right-hand side columns (`>= 1`).
 * @param b      Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
 * @param x      Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_ldlt_solve_mat(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);

/**
 * Retrieve the exact global matrix inertia `(n_pos, n_neg, n_zero)` summed across all
 * subdomain blocks and the separator of a factorized multi-GPU `L D Lᵀ` solver.
 *
 * @param solver      Factorized multi-GPU `LDLᵀ` handle.
 * @param out_inertia Output struct receiving global inertia.
 * @return `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.
 */
LS_API ls_status_t ls_mg_sparse_ldlt_inertia(
    const ls_mg_sparse_ldlt_t* solver,
    ls_inertia_t*              out_inertia
);

/**
 * Destroy a multi-GPU sparse `L D Lᵀ` solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void ls_mg_sparse_ldlt_destroy(ls_mg_sparse_ldlt_t* solver);

/* Multi-GPU General Non-Symmetric Sparse LU */

/**
 * Perform multi-GPU symbolic analysis for general nonsymmetric sparse LU factorization
 * across all GPUs in `mg_ctx`.
 *
 * @param mg_ctx     Multi-GPU execution context.
 * @param dtype      Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n          Matrix dimension `n`.
 * @param row_ptr    Host CSR row-pointer array of length `n + 1`.
 * @param col_idx    Host CSR column-index array of length `row_ptr[n]`.
 * @param config     Optional sparse LU config (`NULL` uses ::ls_sparse_lu_config_default()).
 * @param out_solver Receives newly allocated multi-GPU LU solver handle (caller frees via
 *                   ::ls_mg_sparse_lu_destroy()).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_lu_analyze(
    const ls_mg_context_t*      mg_ctx,
    ls_dtype_t                  dtype,
    size_t                      n,
    const int32_t*              row_ptr,
    const int32_t*              col_idx,
    const ls_sparse_lu_config_t* config,
    ls_mg_sparse_lu_t**         out_solver
);

/**
 * Numerically factorize a general nonsymmetric sparse matrix `A` across all GPUs in `mg_ctx`.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Analyzed multi-GPU LU handle.
 * @param nnz    Number of stored nonzeros.
 * @param values Host array of `nnz` values (`const float*` or `const double*` matching `dtype`).
 * @return `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_lu_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    size_t                 nnz,
    const void*            values
);

/**
 * Solve `A x = b` for a single right-hand side using a factorized multi-GPU sparse LU solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU LU handle.
 * @param b      Host array of `n` RHS entries (`const float*` or `const double*` matching `dtype`).
 * @param x      Pre-allocated host array of `n` entries receiving solution `x`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_lu_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    const void*            b,
    void*                  x
);

/**
 * Solve `op(A) X = B` (`A X = B` or `Aᵀ X = B`) for `nrhs` dense column-major right-hand
 * sides using a factorized multi-GPU sparse LU solver.
 *
 * @param mg_ctx Multi-GPU execution context.
 * @param solver Factorized multi-GPU LU handle.
 * @param trans  Transpose flag (`LS_NO_TRANS` or `LS_TRANS`).
 * @param nrhs   Number of right-hand side columns (`>= 1`).
 * @param b      Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
 * @param x      Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_sparse_lu_solve_mat_op(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    ls_transpose_t         trans,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);

/**
 * Destroy a multi-GPU sparse LU solver handle.
 *
 * @param solver Handle to destroy (`NULL` is a safe no-op).
 */
LS_API void ls_mg_sparse_lu_destroy(ls_mg_sparse_lu_t* solver);

/* Multi-GPU Distributed SpMV, SpMM & Krylov Solvers (cuSPARSE Mg Parity) */

/**
 * Compute a row-partitioned multi-GPU sparse matrix-vector product `y ← α A x + β y`
 * across all devices in `mg_ctx` (cuSPARSE Mg parity).
 *
 * @param mg_ctx  Multi-GPU execution context.
 * @param dtype   Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n       Square matrix dimension `n`.
 * @param row_ptr Host CSR row-pointer array of length `n + 1`.
 * @param col_idx Host CSR column-index array of length `row_ptr[n]`.
 * @param values  Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
 * @param alpha   Scalar multiplier `α`.
 * @param x       Host input vector of length `n` (`const float*` or `const double*`).
 * @param beta    Scalar multiplier `β`.
 * @param y       Host input/output vector of length `n` (`float*` or `double*`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_csr_spmv(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    double                 alpha,
    const void*            x,
    double                 beta,
    void*                  y
);

/**
 * Compute a row-partitioned multi-GPU sparse matrix-dense matrix product `C ← α A B + β C`
 * across all devices in `mg_ctx`.
 *
 * @param mg_ctx  Multi-GPU execution context.
 * @param dtype   Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param n       Square matrix dimension `n`.
 * @param nrhs    Number of columns in dense matrices `B` and `C`.
 * @param row_ptr Host CSR row-pointer array of length `n + 1`.
 * @param col_idx Host CSR column-index array of length `row_ptr[n]`.
 * @param values  Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
 * @param alpha   Scalar multiplier `α`.
 * @param b       Host column-major dense input `B` (`n * nrhs` elements, matching `dtype`).
 * @param beta    Scalar multiplier `β`.
 * @param c_out   Host column-major dense input/output `C` (`n * nrhs` elements, matching `dtype`).
 * @return `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_csr_spmm(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    size_t                 nrhs,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    double                 alpha,
    const void*            b,
    double                 beta,
    void*                  c_out
);

/**
 * Solve a distributed SPD sparse system `A x = b` across all GPUs in `mg_ctx` using
 * Multi-GPU Preconditioned Conjugate Gradient (`PCG`) with halo exchanges and a distributed
 * preconditioner (`LS_DIST_PRECOND_*`).
 *
 * @param mg_ctx       Multi-GPU execution context.
 * @param dtype        Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param precond_kind Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
 * @param n            Matrix dimension `n`.
 * @param row_ptr      Host CSR row-pointer array of length `n + 1`.
 * @param col_idx      Host CSR column-index array of length `row_ptr[n]`.
 * @param values       Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
 * @param b            Host RHS vector of length `n` (`const float*` or `const double*`).
 * @param x            Host initial guess on entry, overwritten with solution `x` on exit.
 * @param config       Optional iterative config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report   Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_pcg_solve(
    const ls_mg_context_t*     mg_ctx,
    ls_dtype_t                 dtype,
    ls_dist_precond_t          precond_kind,
    size_t                     n,
    const int32_t*             row_ptr,
    const int32_t*             col_idx,
    const void*                values,
    const void*                b,
    void*                      x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*         out_report
);

/**
 * Solve a general nonsymmetric sparse system `A x = b` across all GPUs in `mg_ctx` using
 * Multi-GPU restarted right-preconditioned `GMRES(m)`.
 *
 * @param mg_ctx       Multi-GPU execution context.
 * @param dtype        Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param precond_kind Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
 * @param n            Matrix dimension `n`.
 * @param row_ptr      Host CSR row-pointer array of length `n + 1`.
 * @param col_idx      Host CSR column-index array of length `row_ptr[n]`.
 * @param values       Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
 * @param b            Host RHS vector of length `n` (`const float*` or `const double*`).
 * @param x            Host initial guess on entry, overwritten with solution `x` on exit.
 * @param config       Optional GMRES config (`NULL` uses ::ls_gmres_config_default()).
 * @param out_report   Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_gmres_solve(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    ls_dist_precond_t      precond_kind,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    const void*            b,
    void*                  x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*     out_report
);

/**
 * Solve a general nonsymmetric sparse system `A x = b` across all GPUs in `mg_ctx` using
 * Multi-GPU preconditioned `BiCGSTAB`.
 *
 * @param mg_ctx       Multi-GPU execution context.
 * @param dtype        Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
 * @param precond_kind Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
 * @param n            Matrix dimension `n`.
 * @param row_ptr      Host CSR row-pointer array of length `n + 1`.
 * @param col_idx      Host CSR column-index array of length `row_ptr[n]`.
 * @param values       Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
 * @param b            Host RHS vector of length `n` (`const float*` or `const double*`).
 * @param x            Host initial guess on entry, overwritten with solution `x` on exit.
 * @param config       Optional iterative config (`NULL` uses ::ls_iterative_config_default()).
 * @param out_report   Optional convergence report (`NULL` ignored).
 * @return `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or
 *         `LS_ERR_DEVICE_ERROR`.
 */
LS_API ls_status_t ls_mg_bicgstab_solve(
    const ls_mg_context_t*     mg_ctx,
    ls_dtype_t                 dtype,
    ls_dist_precond_t          precond_kind,
    size_t                     n,
    const int32_t*             row_ptr,
    const int32_t*             col_idx,
    const void*                values,
    const void*                b,
    void*                      x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*         out_report
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBRESPARSE_H */
