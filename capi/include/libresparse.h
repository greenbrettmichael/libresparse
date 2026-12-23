/**
 * @file libresparse.h
 * @brief C99 / C++11 ABI for libresparse — portable GPU dense and sparse linear algebra.
 *
 * Supported GPU backends (selected at runtime via ::ls_backend_t):
 *   - CUDA (`LS_BACKEND_CUDA`, f32 + f64)
 *   - Vulkan / WGPU-SPIRV (`LS_BACKEND_WGPU_SPIRV`, f32 + f64)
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

typedef int32_t ls_status_t;

#define LS_OK                           ((ls_status_t)0)
#define LS_ERR_NULL_POINTER             ((ls_status_t)-1)
#define LS_ERR_INVALID_ARG              ((ls_status_t)-2)
#define LS_ERR_DIMENSION_MISMATCH       ((ls_status_t)-3)
#define LS_ERR_BACKEND_UNAVAILABLE      ((ls_status_t)-4)
#define LS_ERR_BACKEND_MISMATCH         ((ls_status_t)-5)
#define LS_ERR_DTYPE_MISMATCH           ((ls_status_t)-6)
#define LS_ERR_UNSUPPORTED_PRECISION    ((ls_status_t)-7)
#define LS_ERR_NOT_FACTORIZED           ((ls_status_t)-8)
#define LS_ERR_NOT_POSITIVE_DEFINITE    ((ls_status_t)-9)
#define LS_ERR_SINGULAR_MATRIX          ((ls_status_t)-10)
#define LS_ERR_NON_CONVERGENCE          ((ls_status_t)-11)
#define LS_ERR_NUMERICAL_BREAKDOWN      ((ls_status_t)-12)
#define LS_ERR_INVALID_CSR              ((ls_status_t)-13)
#define LS_ERR_INVALID_MATRIX           ((ls_status_t)-14)
#define LS_ERR_DEVICE_ERROR             ((ls_status_t)-15)
#define LS_ERR_CALLBACK_FAILED          ((ls_status_t)-16)
#define LS_ERR_PANIC                    ((ls_status_t)-99)

LS_API const char* ls_version(void);
LS_API uint32_t    ls_version_major(void);
LS_API uint32_t    ls_version_minor(void);
LS_API uint32_t    ls_version_patch(void);

/**
 * Return a NUL-terminated UTF-8 string describing the most recent error on the
 * calling thread, or `""` if the last call succeeded. Pointer remains valid
 * until the next libresparse call on the same thread.
 */
LS_API const char* ls_last_error_message(void);
LS_API void        ls_clear_last_error(void);
LS_API const char* ls_status_name(ls_status_t status);

/* ============================================================================
 * Fixed-Width Descriptor Enums
 * ============================================================================ */

typedef int32_t ls_backend_t;
#define LS_BACKEND_AUTO        ((ls_backend_t)0)
#define LS_BACKEND_CUDA        ((ls_backend_t)1)
#define LS_BACKEND_WGPU        ((ls_backend_t)2)
#define LS_BACKEND_WGPU_SPIRV  ((ls_backend_t)3)

typedef int32_t ls_dtype_t;
#define LS_DTYPE_F32           ((ls_dtype_t)0)
#define LS_DTYPE_F64           ((ls_dtype_t)1)

typedef int32_t ls_transpose_t;
#define LS_NO_TRANS            ((ls_transpose_t)0)
#define LS_TRANS               ((ls_transpose_t)1)

typedef int32_t ls_uplo_t;
#define LS_LOWER               ((ls_uplo_t)0)
#define LS_UPPER               ((ls_uplo_t)1)

typedef int32_t ls_diag_t;
#define LS_NON_UNIT            ((ls_diag_t)0)
#define LS_UNIT                ((ls_diag_t)1)

typedef int32_t ls_side_t;
#define LS_LEFT                ((ls_side_t)0)
#define LS_RIGHT               ((ls_side_t)1)

typedef int32_t ls_ordering_t;
#define LS_ORDERING_AMD                ((ls_ordering_t)0)
#define LS_ORDERING_NATURAL            ((ls_ordering_t)1)
#define LS_ORDERING_NESTED_DISSECTION  ((ls_ordering_t)2)
#define LS_ORDERING_COLAMD             ((ls_ordering_t)3)
#define LS_ORDERING_RCM                ((ls_ordering_t)4)

typedef int32_t ls_eig_job_t;
#define LS_EIG_VALUES_ONLY         ((ls_eig_job_t)0)
#define LS_EIG_VALUES_AND_VECTORS  ((ls_eig_job_t)1)

typedef int32_t ls_gen_eig_type_t;
#define LS_GEN_EIG_AX_LAMBDA_BX    ((ls_gen_eig_type_t)1)
#define LS_GEN_EIG_ABX_LAMBDA_X    ((ls_gen_eig_type_t)2)
#define LS_GEN_EIG_BAX_LAMBDA_X    ((ls_gen_eig_type_t)3)

typedef int32_t ls_svd_job_t;
#define LS_SVD_VALUES_ONLY         ((ls_svd_job_t)0)
#define LS_SVD_THIN_VECTORS        ((ls_svd_job_t)1)

/* ============================================================================
 * Opaque Handle Forward Declarations
 * ============================================================================ */

typedef struct ls_context           ls_context_t;
typedef struct ls_vec               ls_vec_t;
typedef struct ls_dense             ls_dense_t;
typedef struct ls_csr               ls_csr_t;
typedef struct ls_batched           ls_batched_t;
typedef struct ls_batched_lu_pivots ls_batched_lu_pivots_t;
typedef struct ls_dense_lu          ls_dense_lu_t;
typedef struct ls_sparse_cholesky   ls_sparse_cholesky_t;
typedef struct ls_sparse_ldlt       ls_sparse_ldlt_t;
typedef struct ls_sparse_lu         ls_sparse_lu_t;
typedef struct ls_sparse_qr         ls_sparse_qr_t;
typedef struct ls_precond           ls_precond_t;
typedef struct ls_csr_transpose_pair ls_csr_transpose_pair_t;

/* ============================================================================
 * POD Configuration & Report Structs
 * ============================================================================ */

typedef struct ls_iterative_config {
    size_t max_iters;
    double rtol;
    double atol;
    size_t check_interval;
} ls_iterative_config_t;

LS_API ls_iterative_config_t ls_iterative_config_default(void);

typedef struct ls_gmres_config {
    size_t max_iters;
    size_t restart;
    double rtol;
    double atol;
    int    reorthogonalize;
} ls_gmres_config_t;

LS_API ls_gmres_config_t ls_gmres_config_default(void);

typedef struct ls_solve_report {
    size_t iterations;
    double residual_norm;
    double relative_residual;
    int    converged;
} ls_solve_report_t;

typedef struct ls_refinement_config {
    size_t max_iters;
    double rtol;
    double atol;
} ls_refinement_config_t;

LS_API ls_refinement_config_t ls_refinement_config_default(void);

typedef struct ls_refinement_report {
    size_t iterations;
    double residual_norm;
    double relative_residual;
    int    converged;
} ls_refinement_report_t;

typedef struct ls_ldlt_config {
    double pivot_threshold;
    double static_reg;
} ls_ldlt_config_t;

LS_API ls_ldlt_config_t ls_ldlt_config_default(void);

typedef struct ls_inertia {
    size_t positive;
    size_t negative;
    size_t zero;
} ls_inertia_t;

typedef struct ls_sparse_lu_config {
    ls_ordering_t ordering;
    int           use_matching;
    double        pivot_perturbation;
} ls_sparse_lu_config_t;

LS_API ls_sparse_lu_config_t ls_sparse_lu_config_default(void);

/**
 * Callback signature for custom matrix-free linear operators (`y <- A * x`) and
 * preconditioners (`z <- M^{-1} * r`).
 *
 * The `ctx`, `x`, and `y` handles are borrowed for the duration of the callback;
 * do NOT call `ls_context_destroy` or `ls_vec_destroy` on them, and do NOT retain
 * pointers to them after returning. Return `LS_OK` (`0`) on success.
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

/** Returns `1` if `backend` was compiled into this binary, `0` otherwise. */
LS_API int          ls_backend_is_available(ls_backend_t backend);

LS_API ls_status_t  ls_context_create(ls_backend_t backend, size_t device_index, ls_context_t** out_ctx);
LS_API void         ls_context_destroy(ls_context_t* ctx);
LS_API ls_backend_t ls_context_backend(const ls_context_t* ctx);
LS_API int          ls_context_supports_f64(const ls_context_t* ctx);
LS_API ls_status_t  ls_context_sync(const ls_context_t* ctx);
LS_API ls_status_t  ls_context_flush(const ls_context_t* ctx);
LS_API ls_status_t  ls_context_memory_cleanup(const ls_context_t* ctx);

/* ============================================================================
 * GPU Vector (`ls_vec_*`)
 * ============================================================================ */

LS_API ls_status_t ls_vec_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_vec_t** out_vec);
LS_API ls_status_t ls_vec_from_f64(const ls_context_t* ctx, const double* data, size_t len, ls_vec_t** out_vec);
LS_API ls_status_t ls_vec_from_f32(const ls_context_t* ctx, const float* data, size_t len, ls_vec_t** out_vec);
LS_API ls_status_t ls_vec_write_f64(const ls_context_t* ctx, ls_vec_t* vec, const double* data, size_t len);
LS_API ls_status_t ls_vec_write_f32(const ls_context_t* ctx, ls_vec_t* vec, const float* data, size_t len);
LS_API ls_status_t ls_vec_to_f64(const ls_context_t* ctx, const ls_vec_t* vec, double* out_data, size_t len);
LS_API ls_status_t ls_vec_to_f32(const ls_context_t* ctx, const ls_vec_t* vec, float* out_data, size_t len);
LS_API ls_status_t ls_vec_copy(const ls_context_t* ctx, const ls_vec_t* src, ls_vec_t* dst);
LS_API ls_status_t ls_vec_cast(const ls_context_t* ctx, const ls_vec_t* src, ls_dtype_t dst_dtype, ls_vec_t** out_vec);
LS_API size_t      ls_vec_len(const ls_vec_t* vec);
LS_API ls_dtype_t  ls_vec_dtype(const ls_vec_t* vec);
LS_API void        ls_vec_destroy(ls_vec_t* vec);

/* ============================================================================
 * Dense Matrix (`ls_dense_*`, column-major on GPU)
 * ============================================================================ */

LS_API ls_status_t ls_dense_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_from_col_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_from_col_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_from_row_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_from_row_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_write_col_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);
LS_API ls_status_t ls_dense_write_col_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);
LS_API ls_status_t ls_dense_write_row_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);
LS_API ls_status_t ls_dense_write_row_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);
LS_API ls_status_t ls_dense_to_col_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);
LS_API ls_status_t ls_dense_to_col_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);
LS_API ls_status_t ls_dense_to_row_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);
LS_API ls_status_t ls_dense_to_row_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);
LS_API ls_status_t ls_dense_copy(const ls_context_t* ctx, const ls_dense_t* src, ls_dense_t* dst);
LS_API ls_status_t ls_dense_cast(const ls_context_t* ctx, const ls_dense_t* src, ls_dtype_t dst_dtype, ls_dense_t** out_mat);
/** Add `lambda * diag_vec[i]` (or `lambda` if `diag_vec == NULL`) to the diagonal of `mat`. */
LS_API ls_status_t ls_dense_add_diagonal(const ls_context_t* ctx, ls_dense_t* mat, double lambda, const ls_vec_t* diag_vec);
LS_API size_t      ls_dense_nrows(const ls_dense_t* mat);
LS_API size_t      ls_dense_ncols(const ls_dense_t* mat);
LS_API ls_dtype_t  ls_dense_dtype(const ls_dense_t* mat);
LS_API void        ls_dense_destroy(ls_dense_t* mat);

/* ============================================================================
 * Sparse CSR Matrix (`ls_csr_*`, 0-based `int32_t` indices)
 * ============================================================================ */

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
 * Construct a full symmetric CSR matrix from a single stored triangle (`LS_LOWER` or
 * `LS_UPPER`), mirroring off-diagonal entries on the host before uploading.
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

/** Assemble a sorted CSR matrix from COO triplets (duplicate `(row, col)` entries are summed). */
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

/** Update numeric values in-place while preserving sparsity pattern ID (zero-allocation). */
LS_API ls_status_t ls_csr_update_values_f64(const ls_context_t* ctx, ls_csr_t* csr, const double* values, size_t nnz);
LS_API ls_status_t ls_csr_update_values_f32(const ls_context_t* ctx, ls_csr_t* csr, const float* values, size_t nnz);
LS_API ls_status_t ls_csr_update_values_device(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* values);

LS_API ls_status_t ls_csr_to_host_f64(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, double* out_values);
LS_API ls_status_t ls_csr_to_host_f32(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, float* out_values);

LS_API ls_status_t ls_csr_sort_indices(const ls_context_t* ctx, ls_csr_t* csr);
LS_API ls_status_t ls_csr_cast(const ls_context_t* ctx, const ls_csr_t* src, ls_dtype_t dst_dtype, ls_csr_t** out_csr);
LS_API ls_status_t ls_csr_extract_diagonal(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t** out_diag);
/** Add `lambda * diag_vec[i]` (or `lambda` if `diag_vec == NULL`) to existing diagonal entries. */
LS_API ls_status_t ls_csr_add_diagonal(const ls_context_t* ctx, ls_csr_t* csr, double lambda, const ls_vec_t* diag_vec);
/** Right-scale columns in-place: `A[:, j] *= scales[j]`. */
LS_API ls_status_t ls_csr_scale_cols(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* scales);
/** Compute squared Euclidean norm of each row into `out_norms_sq` (length `nrows`). */
LS_API ls_status_t ls_csr_row_norms_sq(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t* out_norms_sq);

LS_API size_t      ls_csr_nrows(const ls_csr_t* csr);
LS_API size_t      ls_csr_ncols(const ls_csr_t* csr);
LS_API size_t      ls_csr_nnz(const ls_csr_t* csr);
LS_API ls_dtype_t  ls_csr_dtype(const ls_csr_t* csr);
LS_API void        ls_csr_destroy(ls_csr_t* csr);

/* ============================================================================
 * Strided-Batched Dense Matrix (`ls_batched_*`, column-major per slice)
 * ============================================================================ */

LS_API ls_status_t ls_batched_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t batch_count, size_t nrows, size_t ncols, ls_batched_t** out_batched);
LS_API ls_status_t ls_batched_from_col_major_f64(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const double* data, ls_batched_t** out_batched);
LS_API ls_status_t ls_batched_from_col_major_f32(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const float* data, ls_batched_t** out_batched);
LS_API ls_status_t ls_batched_to_col_major_f64(const ls_context_t* ctx, const ls_batched_t* batched, double* out_data, size_t len);
LS_API ls_status_t ls_batched_to_col_major_f32(const ls_context_t* ctx, const ls_batched_t* batched, float* out_data, size_t len);
LS_API size_t      ls_batched_batch_count(const ls_batched_t* batched);
LS_API size_t      ls_batched_nrows(const ls_batched_t* batched);
LS_API size_t      ls_batched_ncols(const ls_batched_t* batched);
LS_API ls_dtype_t  ls_batched_dtype(const ls_batched_t* batched);
LS_API void        ls_batched_destroy(ls_batched_t* batched);

/* ============================================================================
 * BLAS Level 1 / 2 / 3 & Sparse Algebra
 * ============================================================================ */

LS_API ls_status_t ls_scal(const ls_context_t* ctx, double alpha, ls_vec_t* x);
LS_API ls_status_t ls_axpy(const ls_context_t* ctx, double alpha, const ls_vec_t* x, ls_vec_t* y);
LS_API ls_status_t ls_axpby(const ls_context_t* ctx, double alpha, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_dot(const ls_context_t* ctx, const ls_vec_t* x, const ls_vec_t* y, double* out_val);
LS_API ls_status_t ls_nrm2(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);
LS_API ls_status_t ls_inf_norm(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);
LS_API ls_status_t ls_iamax(const ls_context_t* ctx, const ls_vec_t* x, size_t* out_index, double* out_abs_val);

LS_API ls_status_t ls_gemv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_dense_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_trsv(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, const ls_dense_t* a, ls_vec_t* x);

LS_API ls_status_t ls_gemm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
LS_API ls_status_t ls_syrk(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_dense_t* a, double beta, ls_dense_t* c);
LS_API ls_status_t ls_trsm(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_dense_t* a, ls_dense_t* b);

LS_API ls_status_t ls_csr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_csr_spmm(const ls_context_t* ctx, ls_transpose_t trans_a, double alpha, const ls_csr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
LS_API ls_status_t ls_csr_transpose(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_at);
LS_API ls_status_t ls_csr_geam(const ls_context_t* ctx, double alpha, const ls_csr_t* a, double beta, const ls_csr_t* b, ls_csr_t** out_c);
LS_API ls_status_t ls_csr_spgemm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, ls_csr_t** out_c);
LS_API ls_status_t ls_csr_gram(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_ata);

/* ============================================================================
 * Dense Direct Solvers, Eigensolvers & SVD
 * ============================================================================ */

LS_API ls_status_t ls_potrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* a);
LS_API ls_status_t ls_potrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_dense_t* b);
LS_API ls_status_t ls_potrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_vec_t* x);

LS_API ls_status_t ls_geqrf(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t** out_tau);
LS_API ls_status_t ls_ormqr(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_dense_t* c);
LS_API ls_status_t ls_ormqr_vec(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_vec_t* x);
LS_API ls_status_t ls_qr_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t** out_x);
LS_API ls_status_t ls_qr_solve_mat(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_x);

LS_API ls_status_t ls_lu_solve(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t* x);
LS_API ls_status_t ls_lu_solve_mat(const ls_context_t* ctx, ls_dense_t* a, ls_dense_t* b);

LS_API ls_status_t ls_dense_lu_create(const ls_context_t* ctx, ls_dtype_t dtype, ls_dense_lu_t** out_lu);
LS_API ls_status_t ls_dense_lu_factorize(const ls_context_t* ctx, ls_dense_lu_t* lu, const ls_dense_t* a);
LS_API ls_status_t ls_dense_lu_solve(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_dense_lu_solve_mat(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);
LS_API size_t      ls_dense_lu_dim(const ls_dense_lu_t* lu);
LS_API int         ls_dense_lu_is_factorized(const ls_dense_lu_t* lu);
LS_API void        ls_dense_lu_destroy(ls_dense_lu_t* lu);

/**
 * Symmetric eigensolver `A * V = V * diag(eigenvalues)`.
 * `out_eigenvectors` may be `NULL` when `job == LS_EIG_VALUES_ONLY`.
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
 * Generalized symmetric-definite eigensolver (`A*x = lambda*B*x`, etc., with `B` SPD).
 * `out_eigenvectors` may be `NULL` when `job == LS_EIG_VALUES_ONLY`.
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
 * Thin singular value decomposition `A = U * diag(s) * V^T`.
 * `out_u` and `out_vt` may be `NULL` when `job == LS_SVD_VALUES_ONLY`.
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

LS_API ls_status_t ls_gemm_strided_batched(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_batched_t* a, const ls_batched_t* b, double beta, ls_batched_t* c);
LS_API ls_status_t ls_syrk_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_batched_t* a, double beta, ls_batched_t* c);
LS_API ls_status_t ls_trsm_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_batched_t* a, ls_batched_t* b);

LS_API ls_status_t ls_potrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a);
LS_API ls_status_t ls_potrs_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, ls_batched_t* b);
LS_API ls_status_t ls_potrs_vec_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, const ls_vec_t* r, ls_vec_t* z);

LS_API ls_status_t ls_getrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_batched_lu_pivots_t** out_pivots);
LS_API ls_status_t ls_getrs_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, ls_batched_t* b);
LS_API ls_status_t ls_getrs_vec_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, const ls_vec_t* r, ls_vec_t* z);
LS_API void        ls_batched_lu_pivots_destroy(ls_batched_lu_pivots_t* pivots);

LS_API ls_status_t ls_geqrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_vec_t** out_tau);
LS_API ls_status_t ls_ormqr_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_transpose_t trans, const ls_batched_t* qr, const ls_vec_t* tau, ls_batched_t* c);
LS_API ls_status_t ls_qr_solve_strided_batched(const ls_context_t* ctx, ls_batched_t* a, const ls_batched_t* b, ls_batched_t** out_x);

/* ============================================================================
 * Sparse Direct Solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`)
 * ============================================================================ */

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
 * Analyze a GPU CSR matrix's sparsity pattern for SparseCholesky.
 * `solver_dtype` may differ from `a`'s dtype (e.g., pass `LS_DTYPE_F32` with an `f64`
 * matrix `a` to prepare for ::ls_mixed_precision_sparse_cholesky_solve()).
 */
LS_API ls_status_t ls_sparse_cholesky_analyze_csr(
    const ls_context_t*    ctx,
    ls_dtype_t             solver_dtype,
    const ls_csr_t*        a,
    ls_ordering_t          ordering,
    ls_sparse_cholesky_t** out_solver
);

LS_API ls_status_t ls_sparse_cholesky_factorize(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a);
LS_API ls_status_t ls_sparse_cholesky_solve(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_sparse_cholesky_solve_mat(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_dense_t* b, ls_dense_t* x);
LS_API size_t      ls_sparse_cholesky_dim(const ls_sparse_cholesky_t* solver);
LS_API ls_dtype_t  ls_sparse_cholesky_dtype(const ls_sparse_cholesky_t* solver);
LS_API int         ls_sparse_cholesky_is_factorized(const ls_sparse_cholesky_t* solver);
LS_API size_t      ls_sparse_cholesky_nnz_l(const ls_sparse_cholesky_t* solver);
LS_API void        ls_sparse_cholesky_destroy(ls_sparse_cholesky_t* solver);

/** Pass `config == NULL` to use ::ls_ldlt_config_default(). */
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

LS_API ls_status_t ls_sparse_ldlt_analyze_csr(
    const ls_context_t*     ctx,
    ls_dtype_t              solver_dtype,
    const ls_csr_t*         a,
    ls_ordering_t           ordering,
    const ls_ldlt_config_t* config,
    ls_sparse_ldlt_t**      out_solver
);

/** `out_inertia` may be `NULL` if inertia counts are not needed. */
LS_API ls_status_t ls_sparse_ldlt_factorize(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, ls_inertia_t* out_inertia);
LS_API ls_status_t ls_sparse_ldlt_solve(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_sparse_ldlt_solve_mat(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_dense_t* b, ls_dense_t* x);
LS_API ls_status_t ls_sparse_ldlt_inertia(const ls_sparse_ldlt_t* solver, ls_inertia_t* out_inertia);
LS_API size_t      ls_sparse_ldlt_dim(const ls_sparse_ldlt_t* solver);
LS_API ls_dtype_t  ls_sparse_ldlt_dtype(const ls_sparse_ldlt_t* solver);
LS_API int         ls_sparse_ldlt_is_factorized(const ls_sparse_ldlt_t* solver);
LS_API void        ls_sparse_ldlt_destroy(ls_sparse_ldlt_t* solver);

/** Pass `config == NULL` to use ::ls_sparse_lu_config_default(). */
LS_API ls_status_t ls_sparse_lu_analyze(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       n,
    const int32_t*               row_ptr,
    const int32_t*               col_ind,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);

LS_API ls_status_t ls_sparse_lu_analyze_csr(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);

LS_API ls_status_t ls_sparse_lu_factorize(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a);
LS_API ls_status_t ls_sparse_lu_solve(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_sparse_lu_solve_mat(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);
LS_API size_t      ls_sparse_lu_dim(const ls_sparse_lu_t* solver);
LS_API ls_dtype_t  ls_sparse_lu_dtype(const ls_sparse_lu_t* solver);
LS_API int         ls_sparse_lu_is_factorized(const ls_sparse_lu_t* solver);
LS_API size_t      ls_sparse_lu_nnz_lu(const ls_sparse_lu_t* solver);
LS_API void        ls_sparse_lu_destroy(ls_sparse_lu_t* solver);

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

LS_API ls_status_t ls_sparse_qr_analyze_csr(
    const ls_context_t* ctx,
    const ls_csr_t*     a,
    ls_ordering_t       ordering,
    ls_sparse_qr_t**    out_solver
);

LS_API ls_status_t ls_sparse_qr_factorize(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_csr_t* a);
LS_API ls_status_t ls_sparse_qr_solve_ls(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_sparse_qr_solve_ls_mat(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_dense_t* b, ls_dense_t* x);
LS_API size_t      ls_sparse_qr_nrows(const ls_sparse_qr_t* solver);
LS_API size_t      ls_sparse_qr_ncols(const ls_sparse_qr_t* solver);
LS_API ls_dtype_t  ls_sparse_qr_dtype(const ls_sparse_qr_t* solver);
LS_API int         ls_sparse_qr_is_factorized(const ls_sparse_qr_t* solver);
LS_API void        ls_sparse_qr_destroy(ls_sparse_qr_t* solver);

/* ============================================================================
 * Mixed-Precision Iterative Refinement (f32 Factorization + f64 Accuracy)
 * ============================================================================ */

LS_API ls_status_t ls_mixed_precision_dense_cholesky_solve(
    const ls_context_t*           ctx,
    const ls_dense_t*             a_f64,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);

/**
 * Casts `a_f64` to `f32`, factorizes into `solver_f32` (`LS_DTYPE_F32`), and solves
 * `A * x = b` to `f64` precision via iterative refinement.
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

/** Refine `A * x = b` in `f64` reusing an already-factorized `f32` `SparseCholesky`. */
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

LS_API ls_status_t ls_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_jacobi_from_diag(const ls_context_t* ctx, const ls_vec_t* diag, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_ic0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_ilu0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_block_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_from_callback(const ls_context_t* ctx, ls_dtype_t dtype, ls_apply_fn apply_fn, void* user_data, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_refactorize(const ls_context_t* ctx, ls_precond_t* precond, const ls_csr_t* a);
LS_API ls_status_t ls_precond_apply(const ls_context_t* ctx, const ls_precond_t* precond, const ls_vec_t* r, ls_vec_t* z);
LS_API void        ls_precond_destroy(ls_precond_t* precond);

LS_API ls_status_t ls_csr_transpose_pair_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_transpose_pair_t** out_pair);
LS_API ls_status_t ls_csr_transpose_pair_update_values_f64(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const double* values, size_t nnz);
LS_API ls_status_t ls_csr_transpose_pair_update_values_f32(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const float* values, size_t nnz);
LS_API ls_status_t ls_csr_transpose_pair_update_values_device(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const ls_vec_t* values);
LS_API void        ls_csr_transpose_pair_destroy(ls_csr_transpose_pair_t* pair);

/**
 * In all iterative solves below:
 *   - `precond == NULL` uses the identity preconditioner.
 *   - `config == NULL` uses default solver tolerances/iterations.
 *   - `out_report == NULL` discards the convergence report.
 *   - `x` provides the initial guess on entry and holds the solution on exit.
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

/** Solve damped normal equations `(A^T A + diag(d)^2) x = A^T b` (`diag_damping` may be `NULL`). */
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

LS_API ls_status_t ls_bicgstab_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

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

LS_API ls_status_t ls_gmres_solve(
    const ls_context_t*      ctx,
    const ls_csr_t*          a,
    const ls_precond_t*      precond,
    const ls_vec_t*          b,
    ls_vec_t*                x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*       out_report
);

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

LS_API ls_status_t ls_minres_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);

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
 * Tiers 7-13: Additional Enums, Opaque Handles & POD Structs
 * ============================================================================ */

typedef int32_t ls_amg_method_t;
#define LS_AMG_SMOOTHED_AGGREGATION ((ls_amg_method_t)0)
#define LS_AMG_CLASSICAL            ((ls_amg_method_t)1)

typedef int32_t ls_amg_cycle_t;
#define LS_AMG_CYCLE_V              ((ls_amg_cycle_t)0)
#define LS_AMG_CYCLE_W              ((ls_amg_cycle_t)1)
#define LS_AMG_CYCLE_K              ((ls_amg_cycle_t)2)

typedef int32_t ls_eigen_target_t;
#define LS_EIG_SMALLEST_ALGEBRAIC   ((ls_eigen_target_t)0)
#define LS_EIG_LARGEST_ALGEBRAIC    ((ls_eigen_target_t)1)
#define LS_EIG_LARGEST_MAGNITUDE    ((ls_eigen_target_t)2)
#define LS_EIG_SMALLEST_MAGNITUDE   ((ls_eigen_target_t)3)

typedef int32_t ls_nonsym_eigen_target_t;
#define LS_NSEIG_LARGEST_MAGNITUDE  ((ls_nonsym_eigen_target_t)0)
#define LS_NSEIG_SMALLEST_MAGNITUDE ((ls_nonsym_eigen_target_t)1)
#define LS_NSEIG_LARGEST_REAL       ((ls_nonsym_eigen_target_t)2)
#define LS_NSEIG_SMALLEST_REAL      ((ls_nonsym_eigen_target_t)3)
#define LS_NSEIG_LARGEST_IMAG       ((ls_nonsym_eigen_target_t)4)

typedef int32_t ls_equil_method_t;
#define LS_EQUIL_NONE               ((ls_equil_method_t)0)
#define LS_EQUIL_RUIZ_INF           ((ls_equil_method_t)1)
#define LS_EQUIL_RUIZ_L2            ((ls_equil_method_t)2)
#define LS_EQUIL_SINKHORN_L1        ((ls_equil_method_t)3)
#define LS_EQUIL_MC64               ((ls_equil_method_t)4)

typedef int32_t ls_schur_job_t;
#define LS_SCHUR_ONLY               ((ls_schur_job_t)0)
#define LS_SCHUR_AND_VECTORS        ((ls_schur_job_t)1)

typedef int32_t ls_geev_job_t;
#define LS_GEEV_NONE                ((ls_geev_job_t)0)
#define LS_GEEV_COMPUTE             ((ls_geev_job_t)1)

typedef int32_t ls_update_sign_t;
#define LS_UPDATE_ADD               ((ls_update_sign_t)0)
#define LS_UPDATE_SUB               ((ls_update_sign_t)1)

typedef int32_t ls_complex_op_t;
#define LS_COMPLEX_NO_TRANS         ((ls_complex_op_t)0)
#define LS_COMPLEX_TRANS            ((ls_complex_op_t)1)
#define LS_COMPLEX_CONJ_TRANS       ((ls_complex_op_t)2)

typedef int32_t ls_complex_symmetry_t;
#define LS_COMPLEX_HERMITIAN        ((ls_complex_symmetry_t)0)
#define LS_COMPLEX_SYMMETRIC        ((ls_complex_symmetry_t)1)

typedef int32_t ls_gpu_memory_kind_t;
#define LS_GPU_MEM_CUDA_PTR         ((ls_gpu_memory_kind_t)0)
#define LS_GPU_MEM_WGPU_BUFFER      ((ls_gpu_memory_kind_t)1)
#define LS_GPU_MEM_VULKAN_BUFFER    ((ls_gpu_memory_kind_t)2)

typedef struct ls_complex64 {
    double re;
    double im;
} ls_complex64_t;

typedef struct ls_bsr                     ls_bsr_t;
typedef struct ls_dense_ldlt              ls_dense_ldlt_t;
typedef struct ls_complex_vec             ls_complex_vec_t;
typedef struct ls_complex_dense           ls_complex_dense_t;
typedef struct ls_complex_csr             ls_complex_csr_t;
typedef struct ls_complex_sparse_cholesky ls_complex_sparse_cholesky_t;
typedef struct ls_complex_sparse_ldlt     ls_complex_sparse_ldlt_t;
typedef struct ls_complex_sparse_lu       ls_complex_sparse_lu_t;
typedef struct ls_complex_sparse_qr       ls_complex_sparse_qr_t;
typedef struct ls_complex_precond         ls_complex_precond_t;
typedef struct ls_csr64                   ls_csr64_t;
typedef struct ls_tri_analysis64          ls_tri_analysis64_t;
typedef struct ls_sparse_cholesky64       ls_sparse_cholesky64_t;
typedef struct ls_sparse_ldlt64           ls_sparse_ldlt64_t;
typedef struct ls_sparse_lu64             ls_sparse_lu64_t;
typedef struct ls_sparse_qr64             ls_sparse_qr64_t;
typedef struct ls_gpu_buf_view            ls_gpu_buf_view_t;
typedef struct ls_sparse_vec              ls_sparse_vec_t;
typedef struct ls_csc                     ls_csc_t;
typedef struct ls_coo                     ls_coo_t;
typedef struct ls_complex_csc             ls_complex_csc_t;
typedef struct ls_complex_bsr             ls_complex_bsr_t;
typedef struct ls_complex_csr64           ls_complex_csr64_t;
typedef struct ls_sparse_schur            ls_sparse_schur_t;
typedef struct ls_batched_sparse_cholesky ls_batched_sparse_cholesky_t;
typedef struct ls_batched_sparse_ldlt     ls_batched_sparse_ldlt_t;
typedef struct ls_batched_sparse_lu       ls_batched_sparse_lu_t;
typedef struct ls_hybrid_sparse_cholesky  ls_hybrid_sparse_cholesky_t;
typedef struct ls_sellcs                  ls_sellcs_t;
typedef struct ls_blocked_ell             ls_blocked_ell_t;
typedef struct ls_anderson                ls_anderson_t;
typedef struct ls_admm_qp                 ls_admm_qp_t;

typedef struct ls_amg_config {
    ls_amg_method_t method;
    ls_amg_cycle_t  cycle;
    size_t          pre_sweeps;
    size_t          post_sweeps;
    double          strength_threshold;
    size_t          chebyshev_degree;
} ls_amg_config_t;

typedef struct ls_fcg_config {
    size_t max_iters;
    size_t truncation;
    double rtol;
    double atol;
} ls_fcg_config_t;

typedef struct ls_idrs_config {
    size_t max_iters;
    size_t s;
    double rtol;
    double atol;
    double angle;
} ls_idrs_config_t;

typedef struct ls_lobpcg_config {
    size_t            num_eigenvalues;
    size_t            block_size;
    ls_eigen_target_t target;
    double            tol;
    size_t            max_iter;
    uint64_t          seed;
} ls_lobpcg_config_t;

typedef struct ls_lanczos_config {
    size_t            num_eigenvalues;
    ls_eigen_target_t target;
    size_t            ncv;
    double            tol;
    size_t            max_restarts;
    uint64_t          seed;
} ls_lanczos_config_t;

typedef struct ls_arnoldi_config {
    size_t                   num_eigenvalues;
    ls_nonsym_eigen_target_t target;
    size_t                   ncv;
    double                   tol;
    size_t                   max_restarts;
    uint64_t                 seed;
} ls_arnoldi_config_t;

typedef struct ls_rsvd_config {
    size_t   rank;
    size_t   oversampling;
    size_t   power_iters;
    uint64_t seed;
} ls_rsvd_config_t;

typedef struct ls_iluk_config {
    size_t        fill_level;
    ls_ordering_t ordering;
    int           use_par_factor;
    size_t        par_sweeps;
    double        diag_shift;
} ls_iluk_config_t;

typedef struct ls_ilut_config {
    double            drop_tol;
    size_t            max_fill_per_row;
    double            pivot_tol;
    ls_ordering_t     ordering;
    ls_equil_method_t equilibration;
} ls_ilut_config_t;

typedef struct ls_par_ilu_config {
    size_t        sweeps;
    size_t        jacobi_apply_sweeps;
    double        diag_shift;
    ls_ordering_t ordering;
} ls_par_ilu_config_t;

typedef struct ls_spai_config {
    size_t power_of_a;
    double regularization;
} ls_spai_config_t;

typedef struct ls_ainv_config {
    double        drop_tol;
    size_t        max_nnz_per_col;
    int           symmetric;
    ls_ordering_t ordering;
} ls_ainv_config_t;

typedef struct ls_equilibration_config {
    ls_equil_method_t method;
    size_t            max_iters;
    double            tol;
    int               symmetric;
} ls_equilibration_config_t;

typedef struct ls_sqrtm_config {
    size_t max_iters;
    double tol;
    int    determinantal_scaling;
} ls_sqrtm_config_t;

typedef struct ls_polar_config {
    size_t max_iters;
    double tol;
    double initial_lower_bound;
} ls_polar_config_t;

typedef struct ls_expmv_config {
    size_t krylov_dim;
    double tol;
    size_t max_substeps;
    double norm_hint;
} ls_expmv_config_t;

typedef struct ls_expmv_report {
    size_t substeps;
    size_t matvecs;
    double error_estimate;
    int    converged;
} ls_expmv_report_t;

typedef struct ls_gpu_buffer_desc {
    ls_gpu_memory_kind_t kind;
    int32_t              device_id;
    uint64_t             handle;
    uint64_t             offset_bytes;
    uint64_t             size_bytes;
} ls_gpu_buffer_desc_t;

typedef int32_t ls_care_method_t;
#define LS_CARE_AUTO          ((ls_care_method_t)0)
#define LS_CARE_SCHUR         ((ls_care_method_t)1)
#define LS_CARE_SIGN_FUNCTION ((ls_care_method_t)2)

typedef struct ls_riccati_config {
    ls_care_method_t care_method;
    double           tol;
    size_t           max_iters;
    size_t           newton_polish_steps;
} ls_riccati_config_t;

typedef struct ls_riccati_report {
    double residual_norm;
    size_t iterations;
    int    converged;
} ls_riccati_report_t;

typedef struct ls_logm_config {
    size_t max_sqrt_steps;
    double theta;
    double sqrt_tol;
    size_t sqrt_max_iters;
} ls_logm_config_t;

typedef struct ls_eksm_config {
    double        tol;
    size_t        max_iters;
    double        trunc_tol;
    size_t        max_rank;
    int           symmetric_negative_definite;
    ls_ordering_t ordering;
} ls_eksm_config_t;

typedef struct ls_adi_config {
    double        tol;
    size_t        max_iters;
    size_t        num_auto_shifts;
    double        trunc_tol;
    size_t        max_rank;
    int           symmetric_negative_definite;
    ls_ordering_t ordering;
} ls_adi_config_t;

typedef struct ls_low_rank_report {
    double residual_norm;
    size_t iterations;
    size_t rank;
    int    converged;
} ls_low_rank_report_t;

LS_API ls_amg_config_t           ls_amg_config_default(void);
LS_API ls_fcg_config_t           ls_fcg_config_default(void);
LS_API ls_idrs_config_t          ls_idrs_config_default(void);
LS_API ls_lobpcg_config_t        ls_lobpcg_config_default(size_t num_eigenvalues);
LS_API ls_lanczos_config_t       ls_lanczos_config_default(size_t num_eigenvalues);
LS_API ls_arnoldi_config_t       ls_arnoldi_config_default(size_t num_eigenvalues);
LS_API ls_rsvd_config_t          ls_rsvd_config_default(size_t rank);
LS_API ls_iluk_config_t          ls_iluk_config_default(void);
LS_API ls_ilut_config_t          ls_ilut_config_default(void);
LS_API ls_par_ilu_config_t       ls_par_ilu_config_default(void);
LS_API ls_spai_config_t          ls_spai_config_default(void);
LS_API ls_ainv_config_t          ls_ainv_config_default(void);
LS_API ls_equilibration_config_t ls_equilibration_config_default(void);
LS_API ls_sqrtm_config_t         ls_sqrtm_config_default(void);
LS_API ls_polar_config_t         ls_polar_config_default(void);
LS_API ls_expmv_config_t         ls_expmv_config_default(void);
LS_API ls_riccati_config_t       ls_riccati_config_default(void);
LS_API ls_logm_config_t          ls_logm_config_default(void);
LS_API ls_eksm_config_t          ls_eksm_config_default(void);
LS_API ls_adi_config_t           ls_adi_config_default(void);

typedef int32_t ls_schur_factor_kind_t;
#define LS_SCHUR_CHOLESKY ((ls_schur_factor_kind_t)0)
#define LS_SCHUR_LDLT     ((ls_schur_factor_kind_t)1)
#define LS_SCHUR_LU       ((ls_schur_factor_kind_t)2)

typedef struct ls_memory_estimate {
    size_t host_bytes;
    size_t device_bytes;
    size_t factor_bytes;
    size_t workspace_bytes;
} ls_memory_estimate_t;

typedef struct ls_logdet_result {
    double sign;
    double log_abs_det;
} ls_logdet_result_t;

typedef struct ls_ir_config {
    size_t max_steps;
    double rtol;
} ls_ir_config_t;

typedef struct ls_ir_report {
    size_t steps;
    double initial_rel_residual;
    double final_rel_residual;
    int    converged;
} ls_ir_report_t;

typedef struct ls_hybrid_memory_config {
    size_t device_memory_limit_bytes;
    int    enable_hybrid_mode;
} ls_hybrid_memory_config_t;

typedef struct ls_hybrid_stats {
    int    used_hybrid_mode;
    size_t num_slabs;
    size_t peak_device_bytes;
    size_t host_staged_bytes;
} ls_hybrid_stats_t;

LS_API ls_ir_config_t            ls_ir_config_default(void);
LS_API ls_hybrid_memory_config_t ls_hybrid_memory_config_default(void);

/* ============================================================================
 * Tiers 7-11: BSR, QRCP/GELSD, Advanced Preconditioners, Krylov, Eigensolvers,
 *             Equilibration/RCM, Schur/GEEV, Dense LDL^T & Rank-1 Updates
 * ============================================================================ */

LS_API ls_status_t ls_bsr_create_f32(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* values, ls_bsr_t** out_bsr);
LS_API ls_status_t ls_bsr_create_f64(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* values, ls_bsr_t** out_bsr);
LS_API void        ls_bsr_destroy(ls_bsr_t* a);
LS_API ls_status_t ls_bsr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_bsr_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

LS_API ls_status_t ls_geqp3(const ls_context_t* ctx, ls_dense_t* a, size_t* out_jpvt, size_t jpvt_len, ls_vec_t** out_tau);
LS_API ls_status_t ls_gelsd(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, double rcond, ls_vec_t** out_x, ls_vec_t** out_s, size_t* out_rank);
LS_API ls_status_t ls_mixed_precision_dense_lu_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_refinement_config_t* config, ls_refinement_report_t* out_report);

LS_API ls_status_t ls_precond_amg(const ls_context_t* ctx, const ls_csr_t* a, const ls_amg_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_iluk(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_ick(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_ilut(const ls_context_t* ctx, const ls_csr_t* a, const ls_ilut_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_par_ilu0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_par_ic0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_spai(const ls_context_t* ctx, const ls_csr_t* a, const ls_spai_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_ainv(const ls_context_t* ctx, const ls_csr_t* a, const ls_ainv_config_t* config, ls_precond_t** out_precond);

LS_API ls_status_t ls_fgmres_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_fcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_fcg_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_idrs_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_idrs_config_t* config, ls_solve_report_t* out_report);

LS_API ls_status_t ls_lobpcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_lobpcg_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);
LS_API ls_status_t ls_lanczos_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_lanczos_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);
LS_API ls_status_t ls_arnoldi_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_arnoldi_config_t* config, double* out_re, double* out_im, size_t cap, size_t* out_count, ls_dense_t** out_eigenvectors, int* out_converged);
LS_API ls_status_t ls_rsvd_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);
LS_API ls_status_t ls_rsvd_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);

LS_API ls_status_t ls_equilibrate_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_equilibration_config_t* config, ls_vec_t** out_row_scale, ls_vec_t** out_col_scale);
LS_API ls_status_t ls_rcm_order_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t* out_perm);

LS_API ls_status_t ls_gehrd(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_h, ls_vec_t** out_tau);
LS_API ls_status_t ls_gees(const ls_context_t* ctx, const ls_dense_t* a, ls_schur_job_t job, ls_dense_t** out_t, ls_dense_t** out_q, ls_vec_t** out_re, ls_vec_t** out_im);
LS_API ls_status_t ls_geev(const ls_context_t* ctx, const ls_dense_t* a, ls_geev_job_t job_vl, ls_geev_job_t job_vr, ls_vec_t** out_re, ls_vec_t** out_im, ls_dense_t** out_vl, ls_dense_t** out_vr);
LS_API ls_status_t ls_dense_ldlt_factor(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* a, ls_dense_ldlt_t** out_solver);
LS_API ls_status_t ls_dense_ldlt_solve(const ls_context_t* ctx, ls_dense_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_dense_ldlt_inertia(const ls_dense_ldlt_t* solver, ls_inertia_t* out_inertia);
LS_API void        ls_dense_ldlt_destroy(ls_dense_ldlt_t* solver);
LS_API ls_status_t ls_cholupdate(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* factor, const ls_vec_t* x, ls_update_sign_t sign);
LS_API ls_status_t ls_qrupdate_rank1(const ls_context_t* ctx, ls_dense_t* q, ls_dense_t* r, const ls_vec_t* u, const ls_vec_t* v);
LS_API ls_status_t ls_syevd_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_batched_t* a, ls_batched_t** out_w, ls_batched_t** out_q);
LS_API ls_status_t ls_gesvd_strided_batched(const ls_context_t* ctx, ls_svd_job_t job, const ls_batched_t* a, ls_batched_t** out_u, ls_batched_t** out_s, ls_batched_t** out_vt);

/* ============================================================================
 * Tier 12: Complex Arithmetic, Dense/Spectral, Sparse Direct & Krylov Solvers
 * ============================================================================ */

LS_API ls_status_t ls_complex_vec_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_complex_vec_t** out_vec);
LS_API ls_status_t ls_complex_vec_create_f32(const ls_context_t* ctx, const float* re, const float* im, size_t len, ls_complex_vec_t** out_vec);
LS_API ls_status_t ls_complex_vec_create_f64(const ls_context_t* ctx, const double* re, const double* im, size_t len, ls_complex_vec_t** out_vec);
LS_API ls_status_t ls_complex_vec_download_f32(const ls_context_t* ctx, const ls_complex_vec_t* v, float* out_re, float* out_im, size_t len);
LS_API ls_status_t ls_complex_vec_download_f64(const ls_context_t* ctx, const ls_complex_vec_t* v, double* out_re, double* out_im, size_t len);
LS_API void        ls_complex_vec_destroy(ls_complex_vec_t* v);

LS_API ls_status_t ls_complex_dense_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_complex_dense_t** out_mat);
LS_API ls_status_t ls_complex_dense_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* re_col_major, const float* im_col_major, ls_complex_dense_t** out_mat);
LS_API ls_status_t ls_complex_dense_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* re_col_major, const double* im_col_major, ls_complex_dense_t** out_mat);
LS_API ls_status_t ls_complex_dense_download_f32(const ls_context_t* ctx, const ls_complex_dense_t* m, float* out_re, float* out_im, size_t len);
LS_API ls_status_t ls_complex_dense_download_f64(const ls_context_t* ctx, const ls_complex_dense_t* m, double* out_re, double* out_im, size_t len);
LS_API void        ls_complex_dense_destroy(ls_complex_dense_t* m);

LS_API ls_status_t ls_complex_csr_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_csr_t** out_csr);
LS_API ls_status_t ls_complex_csr_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_csr_t** out_csr);
LS_API ls_status_t ls_complex_csr_update_values_f32(const ls_context_t* ctx, ls_complex_csr_t* a, const float* re, const float* im, size_t nnz);
LS_API ls_status_t ls_complex_csr_update_values_f64(const ls_context_t* ctx, ls_complex_csr_t* a, const double* re, const double* im, size_t nnz);
LS_API void        ls_complex_csr_destroy(ls_complex_csr_t* a);

LS_API ls_status_t ls_zdotc(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);
LS_API ls_status_t ls_zdotu(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);
LS_API ls_status_t ls_znrm2(const ls_context_t* ctx, const ls_complex_vec_t* x, double* out_val);
LS_API ls_status_t ls_zaxpy(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_vec_t* x, ls_complex_vec_t* y);
LS_API ls_status_t ls_zscal(const ls_context_t* ctx, ls_complex64_t alpha, ls_complex_vec_t* x);
LS_API ls_status_t ls_zgemv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
LS_API ls_status_t ls_zgemm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
LS_API ls_status_t ls_zcsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
LS_API ls_status_t ls_zcsr_spmm(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

LS_API ls_status_t ls_zpotrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_complex_dense_t* a);
LS_API ls_status_t ls_zpotrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_dense_t* b);
LS_API ls_status_t ls_zpotrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_vec_t* x);
LS_API ls_status_t ls_zlu_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);
LS_API ls_status_t ls_zqr_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);
LS_API ls_status_t ls_zheevd(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, ls_vec_t** out_w, ls_complex_dense_t** out_q);
LS_API ls_status_t ls_zhegvd(const ls_context_t* ctx, ls_gen_eig_type_t itype, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_vec_t** out_w, ls_complex_dense_t** out_q);
LS_API ls_status_t ls_zgesvd(const ls_context_t* ctx, ls_svd_job_t job, const ls_complex_dense_t* a, ls_complex_dense_t** out_u, ls_vec_t** out_s, ls_complex_dense_t** out_vh);

LS_API ls_status_t ls_complex_sparse_cholesky_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_cholesky_t** out_solver);
LS_API ls_status_t ls_complex_sparse_cholesky_factorize(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_csr_t* a);
LS_API ls_status_t ls_complex_sparse_cholesky_solve(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
LS_API void        ls_complex_sparse_cholesky_destroy(ls_complex_sparse_cholesky_t* s);

LS_API ls_status_t ls_complex_sparse_ldlt_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_symmetry_t symmetry, const ls_ldlt_config_t* config, ls_complex_sparse_ldlt_t** out_solver);
LS_API ls_status_t ls_complex_sparse_ldlt_factorize(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_csr_t* a, ls_inertia_t* out_inertia);
LS_API ls_status_t ls_complex_sparse_ldlt_solve(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
LS_API void        ls_complex_sparse_ldlt_destroy(ls_complex_sparse_ldlt_t* s);

LS_API ls_status_t ls_complex_sparse_lu_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_sparse_lu_config_t* config, ls_complex_sparse_lu_t** out_solver);
LS_API ls_status_t ls_complex_sparse_lu_factorize(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, const ls_complex_csr_t* a);
LS_API ls_status_t ls_complex_sparse_lu_solve(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, ls_complex_op_t op, const ls_complex_vec_t* b, ls_complex_vec_t* x);
LS_API void        ls_complex_sparse_lu_destroy(ls_complex_sparse_lu_t* s);

LS_API ls_status_t ls_complex_sparse_qr_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_qr_t** out_solver);
LS_API ls_status_t ls_complex_sparse_qr_factorize(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_csr_t* a);
LS_API ls_status_t ls_complex_sparse_qr_solve(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
LS_API void        ls_complex_sparse_qr_destroy(ls_complex_sparse_qr_t* s);

LS_API ls_status_t ls_complex_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_complex_precond_t** out_p);
LS_API ls_status_t ls_complex_precond_jacobi_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
LS_API ls_status_t ls_complex_precond_ic0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
LS_API ls_status_t ls_complex_precond_ilu0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
LS_API void        ls_complex_precond_destroy(ls_complex_precond_t* p);

LS_API ls_status_t ls_zpcg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_zbicgstab_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_zminres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_zcocg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_zgmres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_zcsym_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);

/* ============================================================================
 * Tier 13: Matrix Functions, 64-Bit Index CSR Pipeline & Zero-Copy GPU Interop
 * ============================================================================ */

LS_API ls_status_t ls_expm(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_exp);
LS_API ls_status_t ls_zexpm(const ls_context_t* ctx, const ls_complex_dense_t* a, ls_complex_dense_t** out_exp);
LS_API ls_status_t ls_sqrtm(const ls_context_t* ctx, const ls_dense_t* a, const ls_sqrtm_config_t* config, ls_dense_t** out_sqrt, ls_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);
LS_API ls_status_t ls_zsqrtm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_sqrtm_config_t* config, ls_complex_dense_t** out_sqrt, ls_complex_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);
LS_API ls_status_t ls_polar(const ls_context_t* ctx, const ls_dense_t* a, const ls_polar_config_t* config, ls_dense_t** out_u, ls_dense_t** out_h, size_t* out_iters, double* out_orth_err, double* out_recon_err, int* out_converged);
LS_API ls_status_t ls_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);
LS_API ls_status_t ls_expmv_symmetric_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);
LS_API ls_status_t ls_zexpmv_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex64_t t, const ls_complex_vec_t* v, const ls_expmv_config_t* config, ls_complex_vec_t** out_w, ls_expmv_report_t* out_report);

LS_API ls_status_t ls_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const float* values, ls_csr64_t** out_csr);
LS_API ls_status_t ls_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const double* values, ls_csr64_t** out_csr);
LS_API ls_status_t ls_csr64_update_values_f32(const ls_context_t* ctx, ls_csr64_t* csr, const float* values, size_t nnz);
LS_API ls_status_t ls_csr64_update_values_f64(const ls_context_t* ctx, ls_csr64_t* csr, const double* values, size_t nnz);
LS_API size_t      ls_csr64_nrows(const ls_csr64_t* csr);
LS_API size_t      ls_csr64_ncols(const ls_csr64_t* csr);
LS_API size_t      ls_csr64_nnz(const ls_csr64_t* csr);
LS_API void        ls_csr64_destroy(ls_csr64_t* csr);

LS_API ls_status_t ls_csr64_spmv(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_csr64_spmm(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
LS_API ls_status_t ls_csr64_transpose(const ls_context_t* ctx, const ls_csr64_t* a, ls_csr64_t** out_at);
LS_API ls_status_t ls_csr64_geam(const ls_context_t* ctx, double alpha, const ls_csr64_t* a, double beta, const ls_csr64_t* b, ls_csr64_t** out_c);
LS_API ls_status_t ls_csr64_spgemm(const ls_context_t* ctx, const ls_csr64_t* a, const ls_csr64_t* b, ls_csr64_t** out_c);
LS_API ls_status_t ls_tri_analysis64_create(const ls_context_t* ctx, const ls_csr64_t* a, ls_uplo_t uplo, ls_tri_analysis64_t** out_analysis);
LS_API void        ls_tri_analysis64_destroy(ls_tri_analysis64_t* analysis);
LS_API ls_status_t ls_csr64_sptrsv(const ls_context_t* ctx, const ls_csr64_t* a, const ls_tri_analysis64_t* analysis, ls_diag_t diag, const ls_vec_t* b, ls_vec_t* x);

LS_API ls_status_t ls_sparse_cholesky64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_cholesky64_t** out_solver);
LS_API ls_status_t ls_sparse_cholesky64_factorize(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_csr64_t* a);
LS_API ls_status_t ls_sparse_cholesky64_solve(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API void        ls_sparse_cholesky64_destroy(ls_sparse_cholesky64_t* solver);

LS_API ls_status_t ls_sparse_ldlt64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_sparse_ldlt64_t** out_solver);
LS_API ls_status_t ls_sparse_ldlt64_factorize(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_csr64_t* a, ls_inertia_t* out_inertia);
LS_API ls_status_t ls_sparse_ldlt64_solve(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API void        ls_sparse_ldlt64_destroy(ls_sparse_ldlt64_t* solver);

LS_API ls_status_t ls_sparse_lu64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, const ls_sparse_lu_config_t* config, ls_sparse_lu64_t** out_solver);
LS_API ls_status_t ls_sparse_lu64_factorize(const ls_context_t* ctx, ls_sparse_lu64_t* solver, const ls_csr64_t* a);
LS_API ls_status_t ls_sparse_lu64_solve(const ls_context_t* ctx, ls_sparse_lu64_t* solver, ls_transpose_t op, const ls_vec_t* b, ls_vec_t* x);
LS_API void        ls_sparse_lu64_destroy(ls_sparse_lu64_t* solver);

LS_API ls_status_t ls_sparse_qr64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_qr64_t** out_solver);
LS_API ls_status_t ls_sparse_qr64_factorize(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_csr64_t* a);
LS_API ls_status_t ls_sparse_qr64_solve(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API void        ls_sparse_qr64_destroy(ls_sparse_qr64_t* solver);

LS_API ls_status_t ls_vec_export_gpu_buf(const ls_context_t* ctx, const ls_vec_t* v, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
LS_API ls_status_t ls_dense_export_gpu_buf(const ls_context_t* ctx, const ls_dense_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
LS_API ls_status_t ls_csr_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
LS_API ls_status_t ls_csr64_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr64_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
LS_API ls_status_t ls_gpu_buf_view_desc(const ls_gpu_buf_view_t* view, ls_gpu_buffer_desc_t* out_desc);
LS_API void        ls_gpu_buf_view_destroy(ls_gpu_buf_view_t* view);

LS_API ls_status_t ls_vec_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t len, ls_vec_t** out_vec);
LS_API ls_status_t ls_vec_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_vec_t* v, uint64_t dst_cu_device_ptr);
LS_API ls_status_t ls_dense_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t nrows, size_t ncols, ls_dense_t** out_mat);
LS_API ls_status_t ls_dense_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_dense_t* a, uint64_t dst_cu_device_ptr);
LS_API ls_status_t ls_csr_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr_t* a, uint64_t src_cu_device_ptr);
LS_API ls_status_t ls_csr64_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr64_t* a, uint64_t src_cu_device_ptr);

/* ============================================================================
 * Tier 14: Control Theory, Matrix Equations & Extended Matrix Functions
 * ============================================================================ */

LS_API ls_status_t ls_sylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);
LS_API ls_status_t ls_dsylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);
LS_API ls_status_t ls_lyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);
LS_API ls_status_t ls_lyap_chol(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_r);
LS_API ls_status_t ls_dlyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);

LS_API ls_status_t ls_care(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);
LS_API ls_status_t ls_dare(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);

LS_API ls_status_t ls_logm(const ls_context_t* ctx, const ls_dense_t* a, const ls_logm_config_t* config, ls_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);
LS_API ls_status_t ls_zlogm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_logm_config_t* config, ls_complex_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);
LS_API ls_status_t ls_powm(const ls_context_t* ctx, const ls_dense_t* a, double p, const ls_logm_config_t* config, ls_dense_t** out_pow, size_t* out_sqrt_steps);
LS_API ls_status_t ls_zpowm(const ls_context_t* ctx, const ls_complex_dense_t* a, double p, const ls_logm_config_t* config, ls_complex_dense_t** out_pow, size_t* out_sqrt_steps);
LS_API ls_status_t ls_expm_frechet(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* e, ls_dense_t** out_expm, ls_dense_t** out_frechet, uint32_t* out_squarings);

LS_API ls_status_t ls_lyap_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const ls_eksm_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);
LS_API ls_status_t ls_lyap_low_rank_adi(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const double* shifts, size_t num_shifts, const ls_adi_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);
LS_API ls_status_t ls_sylvester_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, const ls_dense_t* e, const ls_dense_t* f, const ls_eksm_config_t* config, ls_dense_t** out_za, ls_dense_t** out_y, ls_dense_t** out_zb, ls_low_rank_report_t* out_report);

/* ============================================================================
 * Tier 15: Complete cuSPARSE 12.x & cuDSS 0.7.x Drop-In Parity
 * ============================================================================ */

/* Pillar 1: SparseVec, Multi-RHS SpSM & SDDMM */
LS_API ls_status_t ls_sparse_vec_create_f32(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const float* values, ls_sparse_vec_t** out_vec);
LS_API ls_status_t ls_sparse_vec_create_f64(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const double* values, ls_sparse_vec_t** out_vec);
LS_API void        ls_sparse_vec_destroy(ls_sparse_vec_t* vec);
LS_API ls_status_t ls_gather_vec(const ls_context_t* ctx, const ls_vec_t* y, ls_sparse_vec_t* x);
LS_API ls_status_t ls_scatter_vec(const ls_context_t* ctx, const ls_sparse_vec_t* x, ls_vec_t* y);
LS_API ls_status_t ls_spvv(const ls_context_t* ctx, const ls_sparse_vec_t* x, const ls_vec_t* y, double* out_val);
LS_API ls_status_t ls_spvec_axpby(const ls_context_t* ctx, double alpha, const ls_sparse_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_spvec_rot(const ls_context_t* ctx, ls_sparse_vec_t* x, ls_vec_t* y, double c, double s);

LS_API ls_status_t ls_csr_spsm_op(const ls_context_t* ctx, const ls_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_transpose_t trans, double alpha, const ls_dense_t* b, ls_dense_t* x);
LS_API ls_status_t ls_zcsr_spsm(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_complex64_t alpha, const ls_complex_dense_t* b, ls_complex_dense_t* x);
LS_API ls_status_t ls_csr_sddmm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_csr_t* c);
LS_API ls_status_t ls_zcsr_sddmm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_csr_t* c);

/* Pillar 2: Format Ecosystem (CSC / COO / Dense / Prune / Sort) & Complex Parity */
LS_API ls_status_t ls_csr_to_csc(const ls_context_t* ctx, const ls_csr_t* a, ls_csc_t** out_csc);
LS_API ls_status_t ls_csc_to_csr(const ls_context_t* ctx, const ls_csc_t* a, ls_csr_t** out_csr);
LS_API void        ls_csc_destroy(ls_csc_t* a);
LS_API ls_status_t ls_csc_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_csc_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

LS_API ls_status_t ls_csr_to_coo(const ls_context_t* ctx, const ls_csr_t* a, ls_coo_t** out_coo);
LS_API ls_status_t ls_coo_to_csr(const ls_context_t* ctx, const ls_coo_t* a, ls_csr_t** out_csr);
LS_API void        ls_coo_destroy(ls_coo_t* a);
LS_API ls_status_t ls_coo_spmv(const ls_context_t* ctx, double alpha, const ls_coo_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);

LS_API ls_status_t ls_csr_to_dense(const ls_context_t* ctx, const ls_csr_t* a, ls_dense_t** out_dense);
LS_API ls_status_t ls_dense_to_csr(const ls_context_t* ctx, const ls_dense_t* a, double tol, ls_csr_t** out_csr);
LS_API ls_status_t ls_zcsr_to_dense(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_dense_t** out_dense);
LS_API ls_status_t ls_zdense_to_csr(const ls_context_t* ctx, const ls_complex_dense_t* a, double tol, ls_complex_csr_t** out_csr);
LS_API ls_status_t ls_csr_prune(const ls_context_t* ctx, const ls_csr_t* a, double tol, ls_csr_t** out_csr);
LS_API ls_status_t ls_csr_sorted_copy(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_csr);

LS_API ls_status_t ls_zcsr_transpose(const ls_context_t* ctx, const ls_complex_csr_t* a, int conj, ls_complex_csr_t** out_at);
LS_API ls_status_t ls_zcsr_geam(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, ls_complex64_t beta, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);
LS_API ls_status_t ls_zcsr_spgemm(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);

LS_API ls_status_t ls_complex_csc_from_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_csc_t** out_csc);
LS_API void        ls_complex_csc_destroy(ls_complex_csc_t* a);
LS_API ls_status_t ls_zcsc_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
LS_API ls_status_t ls_zcsc_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

LS_API ls_status_t ls_complex_bsr_create_f32(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_bsr_t** out_bsr);
LS_API ls_status_t ls_complex_bsr_create_f64(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_bsr_t** out_bsr);
LS_API void        ls_complex_bsr_destroy(ls_complex_bsr_t* a);
LS_API ls_status_t ls_zbsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
LS_API ls_status_t ls_zbsr_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

LS_API ls_status_t ls_complex_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const float* re, const float* im, ls_complex_csr64_t** out_csr);
LS_API ls_status_t ls_complex_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const double* re, const double* im, ls_complex_csr64_t** out_csr);
LS_API void        ls_complex_csr64_destroy(ls_complex_csr64_t* a);
LS_API ls_status_t ls_zcsr64_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
LS_API ls_status_t ls_zcsr64_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);

/* Pillar 3: GPU Banded Direct Solvers (Tridiagonal & Pentadiagonal) */
LS_API ls_status_t ls_gtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);
LS_API ls_status_t ls_gtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);
LS_API ls_status_t ls_gtsv2(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);
LS_API ls_status_t ls_gtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);
LS_API ls_status_t ls_zgtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);
LS_API ls_status_t ls_zgtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);
LS_API ls_status_t ls_zgtsv2(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);
LS_API ls_status_t ls_zgtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);
LS_API ls_status_t ls_gpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* ds, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, const ls_vec_t* dw, ls_vec_t* x, size_t batch_count, size_t batch_stride);
LS_API ls_status_t ls_zgpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* ds, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, const ls_complex_vec_t* dw, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);

/* Pillar 4: cuDSS Diagnostics, Shifted Refactor, Built-in IR & Takahashi Selected Inv */
LS_API ls_status_t ls_sparse_cholesky_memory_estimates(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_memory_estimate_t* out_est);
LS_API ls_status_t ls_sparse_cholesky_factor_nnz(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, size_t* out_nnz);
LS_API ls_status_t ls_sparse_cholesky_extract_diag(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag);
LS_API ls_status_t ls_sparse_cholesky_logdet(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_logdet_result_t* out_logdet);
LS_API ls_status_t ls_sparse_cholesky_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag_inv);
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, double sigma);
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted_diag(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* d_shift);
LS_API ls_status_t ls_sparse_cholesky_solve_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);
LS_API ls_status_t ls_sparse_cholesky_solve_mat_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_dense_t* b, ls_dense_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

LS_API ls_status_t ls_sparse_ldlt_memory_estimates(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_memory_estimate_t* out_est);
LS_API ls_status_t ls_sparse_ldlt_factor_nnz(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, size_t* out_nnz);
LS_API ls_status_t ls_sparse_ldlt_logdet(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_logdet_result_t* out_logdet);
LS_API ls_status_t ls_sparse_ldlt_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_vec_t** out_diag_inv);
LS_API ls_status_t ls_sparse_ldlt_factorize_shifted(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, double sigma, ls_inertia_t* out_inertia);
LS_API ls_status_t ls_sparse_ldlt_solve_refined(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

LS_API ls_status_t ls_sparse_lu_memory_estimates(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_memory_estimate_t* out_est);
LS_API ls_status_t ls_sparse_lu_factor_nnz(const ls_context_t* ctx, const ls_sparse_lu_t* solver, size_t* out_nnz);
LS_API ls_status_t ls_sparse_lu_extract_diag(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_vec_t** out_diag);
LS_API ls_status_t ls_sparse_lu_logdet(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_logdet_result_t* out_logdet);
LS_API ls_status_t ls_sparse_lu_factorize_shifted(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, double sigma);
LS_API ls_status_t ls_sparse_lu_solve_refined(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);

/* Pillar 5: Schur Complement, Batched Direct Solvers & Hybrid Out-of-Core */
LS_API ls_status_t ls_sparse_schur_analyze(const ls_context_t* ctx, const ls_csr_t* a, const size_t* schur_indices, size_t num_schur, ls_schur_factor_kind_t kind, ls_ordering_t ordering, ls_sparse_schur_t** out_solver);
LS_API ls_status_t ls_sparse_schur_factorize(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_csr_t* a);
LS_API ls_status_t ls_sparse_schur_complement_dense(const ls_context_t* ctx, const ls_sparse_schur_t* solver, ls_dense_t** out_schur);
LS_API ls_status_t ls_sparse_schur_complement_csr(const ls_context_t* ctx, const ls_sparse_schur_t* solver, double tol, ls_csr_t** out_schur);
LS_API ls_status_t ls_sparse_schur_forward_eliminate(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, ls_vec_t** out_rhs_s);
LS_API ls_status_t ls_sparse_schur_back_substitute(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, const ls_vec_t* x_s, ls_vec_t* x_full);
LS_API void        ls_sparse_schur_destroy(ls_sparse_schur_t* solver);

LS_API ls_status_t ls_batched_sparse_cholesky_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, ls_batched_sparse_cholesky_t** out_solver);
LS_API ls_status_t ls_batched_sparse_cholesky_is_gpu_uniform(const ls_context_t* ctx, const ls_batched_sparse_cholesky_t* solver, int* out_flag);
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_values);
LS_API ls_status_t ls_batched_sparse_cholesky_solve_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_b, ls_vec_t* packed_x);
LS_API ls_status_t ls_batched_sparse_cholesky_solve_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
LS_API void        ls_batched_sparse_cholesky_destroy(ls_batched_sparse_cholesky_t* solver);

LS_API ls_status_t ls_batched_sparse_ldlt_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_batched_sparse_ldlt_t** out_solver);
LS_API ls_status_t ls_batched_sparse_ldlt_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
LS_API ls_status_t ls_batched_sparse_ldlt_solve_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
LS_API void        ls_batched_sparse_ldlt_destroy(ls_batched_sparse_ldlt_t* solver);

LS_API ls_status_t ls_batched_sparse_lu_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, const ls_sparse_lu_config_t* config, ls_batched_sparse_lu_t** out_solver);
LS_API ls_status_t ls_batched_sparse_lu_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
LS_API ls_status_t ls_batched_sparse_lu_solve_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
LS_API void        ls_batched_sparse_lu_destroy(ls_batched_sparse_lu_t* solver);

LS_API ls_status_t ls_hybrid_sparse_cholesky_analyze(const ls_context_t* ctx, const ls_csr_t* a, ls_ordering_t ordering, const ls_hybrid_memory_config_t* config, ls_hybrid_sparse_cholesky_t** out_solver);
LS_API ls_status_t ls_hybrid_sparse_cholesky_factorize(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_csr_t* a);
LS_API ls_status_t ls_hybrid_sparse_cholesky_solve(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);
LS_API ls_status_t ls_hybrid_sparse_cholesky_stats(const ls_context_t* ctx, const ls_hybrid_sparse_cholesky_t* solver, ls_hybrid_stats_t* out_stats);
LS_API void        ls_hybrid_sparse_cholesky_destroy(ls_hybrid_sparse_cholesky_t* solver);

/* ============================================================================
 * Tier 16: Specialized GPU Sparse Formats (SELL-C-sigma, Blocked-ELL) &
 *          Overlapping Domain Decomposition (Additive Schwarz)
 * ============================================================================ */

typedef struct ls_sellcs_config {
    size_t slice_size;
    size_t sigma;
} ls_sellcs_config_t;

typedef int32_t ls_schwarz_variant_t;
#define LS_SCHWARZ_RESTRICTED      ((ls_schwarz_variant_t)0)
#define LS_SCHWARZ_ADDITIVE        ((ls_schwarz_variant_t)1)
#define LS_SCHWARZ_SCALED_ADDITIVE ((ls_schwarz_variant_t)2)

typedef int32_t ls_local_solver_kind_t;
#define LS_LOCAL_SOLVER_AUTO       ((ls_local_solver_kind_t)0)
#define LS_LOCAL_SOLVER_CHOLESKY   ((ls_local_solver_kind_t)1)
#define LS_LOCAL_SOLVER_LU         ((ls_local_solver_kind_t)2)

typedef int32_t ls_coarse_space_kind_t;
#define LS_COARSE_NONE             ((ls_coarse_space_kind_t)0)
#define LS_COARSE_NICOLAIDES       ((ls_coarse_space_kind_t)1)
#define LS_COARSE_SPECTRAL         ((ls_coarse_space_kind_t)2)
#define LS_COARSE_SCHUR_INTERFACE  ((ls_coarse_space_kind_t)3)

typedef struct ls_schwarz_config {
    size_t                 num_subdomains;
    size_t                 overlap;
    ls_schwarz_variant_t   variant;
    ls_local_solver_kind_t local_solver;
    ls_coarse_space_kind_t coarse_space;
    size_t                 coarse_modes_per_subdomain;
    int                    multiplicative_coarse;
    int                    use_gpu_batched;
} ls_schwarz_config_t;

LS_API ls_sellcs_config_t  ls_sellcs_config_default(void);
LS_API ls_schwarz_config_t ls_schwarz_config_default(void);

/* SELL-C-sigma */
LS_API ls_status_t ls_csr_to_sellcs(const ls_context_t* ctx, const ls_csr_t* a, const ls_sellcs_config_t* config, ls_sellcs_t** out_sell);
LS_API ls_status_t ls_sellcs_to_csr(const ls_context_t* ctx, const ls_sellcs_t* sell, ls_csr_t** out_csr);
LS_API ls_status_t ls_sellcs_info(const ls_context_t* ctx, const ls_sellcs_t* sell, size_t* out_nrows, size_t* out_ncols, size_t* out_nnz, double* out_fill_ratio);
LS_API void        ls_sellcs_destroy(ls_sellcs_t* sell);
LS_API ls_status_t ls_sellcs_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_sellcs_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_sellcs_spmm(const ls_context_t* ctx, double alpha, const ls_sellcs_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/* Blocked-ELL */
LS_API ls_status_t ls_csr_to_blocked_ell(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_blocked_ell_t** out_bell);
LS_API ls_status_t ls_bsr_to_blocked_ell(const ls_context_t* ctx, const ls_bsr_t* a, ls_blocked_ell_t** out_bell);
LS_API ls_status_t ls_blocked_ell_to_csr(const ls_context_t* ctx, const ls_blocked_ell_t* bell, ls_csr_t** out_csr);
LS_API ls_status_t ls_blocked_ell_info(const ls_context_t* ctx, const ls_blocked_ell_t* bell, size_t* out_nrows, size_t* out_ncols, size_t* out_block_size, size_t* out_ell_cols);
LS_API void        ls_blocked_ell_destroy(ls_blocked_ell_t* bell);
LS_API ls_status_t ls_blocked_ell_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_blocked_ell_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
LS_API ls_status_t ls_blocked_ell_spmm(const ls_context_t* ctx, double alpha, const ls_blocked_ell_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);

/* Multilevel k-Way Partitioning & Overlapping Additive Schwarz Preconditioner */
LS_API ls_status_t ls_k_way_partition_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t k, size_t* out_part);
LS_API ls_status_t ls_precond_schwarz(const ls_context_t* ctx, const ls_csr_t* a, const ls_schwarz_config_t* config, ls_precond_t** out_p);

/* ============================================================================
 * Tier 17: GPU Optimization & Nonlinear Solvers
 *          (Levenberg-Marquardt, Dogleg, JFNK, Anderson Acceleration, ADMM QP)
 * ============================================================================ */

typedef int32_t ls_robust_loss_kind_t;
#define LS_LOSS_TRIVIAL                  ((ls_robust_loss_kind_t)0)
#define LS_LOSS_HUBER                    ((ls_robust_loss_kind_t)1)
#define LS_LOSS_CAUCHY                   ((ls_robust_loss_kind_t)2)
#define LS_LOSS_SOFT_L1                  ((ls_robust_loss_kind_t)3)
#define LS_LOSS_ARCTAN                   ((ls_robust_loss_kind_t)4)
#define LS_LOSS_TUKEY                    ((ls_robust_loss_kind_t)5)

typedef int32_t ls_nlls_linear_solver_t;
#define LS_NLLS_LINEAR_AUTO              ((ls_nlls_linear_solver_t)0)
#define LS_NLLS_LINEAR_DENSE_CHOLESKY    ((ls_nlls_linear_solver_t)1)
#define LS_NLLS_LINEAR_DENSE_QR          ((ls_nlls_linear_solver_t)2)
#define LS_NLLS_LINEAR_SPARSE_CHOLESKY   ((ls_nlls_linear_solver_t)3)
#define LS_NLLS_LINEAR_SPARSE_QR         ((ls_nlls_linear_solver_t)4)
#define LS_NLLS_LINEAR_LSQR              ((ls_nlls_linear_solver_t)5)
#define LS_NLLS_LINEAR_LSMR              ((ls_nlls_linear_solver_t)6)

typedef int32_t ls_nlls_termination_t;
#define LS_NLLS_TERM_GRAD_TOL            ((ls_nlls_termination_t)0)
#define LS_NLLS_TERM_STEP_TOL            ((ls_nlls_termination_t)1)
#define LS_NLLS_TERM_COST_TOL            ((ls_nlls_termination_t)2)
#define LS_NLLS_TERM_MAX_ITERS           ((ls_nlls_termination_t)3)
#define LS_NLLS_TERM_NUMERICAL_FAILURE   ((ls_nlls_termination_t)4)

typedef struct ls_lm_config {
    size_t                  max_iters;
    double                  grad_tol;
    double                  step_tol;
    double                  cost_tol;
    double                  initial_lambda;
    double                  min_lambda;
    double                  max_lambda;
    size_t                  max_inner_rejections;
    int                     jacobi_scaling;
    double                  min_diagonal;
    double                  max_diagonal;
    ls_robust_loss_kind_t   loss_kind;
    double                  loss_delta;
    ls_nlls_linear_solver_t linear_solver;
    ls_ordering_t           ordering;
    double                  linear_rtol;
    size_t                  linear_max_iters;
} ls_lm_config_t;

typedef struct ls_dogleg_config {
    size_t                  max_iters;
    double                  grad_tol;
    double                  step_tol;
    double                  cost_tol;
    double                  initial_radius;
    double                  min_radius;
    double                  max_radius;
    double                  eta;
    size_t                  max_inner_rejections;
    double                  gn_reg;
    int                     jacobi_scaling;
    double                  min_diagonal;
    double                  max_diagonal;
    ls_robust_loss_kind_t   loss_kind;
    double                  loss_delta;
    ls_nlls_linear_solver_t linear_solver;
    ls_ordering_t           ordering;
    double                  linear_rtol;
    size_t                  linear_max_iters;
} ls_dogleg_config_t;

typedef struct ls_nlls_report {
    int                   converged;
    ls_nlls_termination_t termination;
    size_t                iterations;
    size_t                residual_evals;
    size_t                jacobian_evals;
    size_t                linear_solves;
    double                initial_cost;
    double                final_cost;
    double                grad_norm;
    double                final_trust_param;
} ls_nlls_report_t;

typedef int32_t ls_forcing_strategy_t;
#define LS_FORCING_FIXED                 ((ls_forcing_strategy_t)0)
#define LS_FORCING_CHOICE1               ((ls_forcing_strategy_t)1)
#define LS_FORCING_CHOICE2               ((ls_forcing_strategy_t)2)

typedef int32_t ls_jfnk_krylov_t;
#define LS_JFNK_GMRES                    ((ls_jfnk_krylov_t)0)
#define LS_JFNK_FGMRES                   ((ls_jfnk_krylov_t)1)
#define LS_JFNK_BICGSTAB                 ((ls_jfnk_krylov_t)2)

typedef int32_t ls_fd_scheme_t;
#define LS_FD_FORWARD                    ((ls_fd_scheme_t)0)
#define LS_FD_CENTRAL                    ((ls_fd_scheme_t)1)

typedef struct ls_jfnk_config {
    size_t                max_iters;
    double                atol;
    double                rtol;
    double                step_tol;
    ls_forcing_strategy_t forcing_strategy;
    double                forcing_eta_0;
    double                forcing_eta_max;
    double                forcing_gamma;
    double                forcing_alpha;
    ls_jfnk_krylov_t      krylov_method;
    size_t                krylov_restart;
    size_t                max_krylov_iters;
    ls_fd_scheme_t        fd_scheme;
    double                fd_eps;
    size_t                max_line_search_steps;
    double                armijo_c1;
    double                min_alpha;
    size_t                precond_refresh_interval;
} ls_jfnk_config_t;

typedef struct ls_jfnk_report {
    int    converged;
    size_t iterations;
    size_t function_evals;
    size_t jvp_evals;
    size_t linear_iters;
    double initial_residual;
    double final_residual;
    double final_step_norm;
} ls_jfnk_report_t;

typedef struct ls_anderson_config {
    size_t history;
    double beta;
    double reg;
    double max_cond;
    double safeguard_factor;
    size_t restart_interval;
    size_t max_iters;
    double atol;
    double rtol;
} ls_anderson_config_t;

typedef struct ls_anderson_report {
    int    converged;
    size_t iterations;
    double initial_residual;
    double final_residual;
    size_t restarts;
    size_t safeguard_fallbacks;
} ls_anderson_report_t;

typedef int32_t ls_qp_status_t;
#define LS_QP_SOLVED                     ((ls_qp_status_t)0)
#define LS_QP_SOLVED_INACCURATE          ((ls_qp_status_t)1)
#define LS_QP_PRIMAL_INFEASIBLE          ((ls_qp_status_t)2)
#define LS_QP_DUAL_INFEASIBLE            ((ls_qp_status_t)3)
#define LS_QP_MAX_ITERS_REACHED          ((ls_qp_status_t)4)

typedef struct ls_admm_qp_config {
    size_t        max_iters;
    double        eps_abs;
    double        eps_rel;
    double        eps_prim_inf;
    double        eps_dual_inf;
    double        alpha;
    double        rho;
    double        rho_min;
    double        rho_max;
    double        sigma;
    int           adaptive_rho;
    double        adaptive_rho_tolerance;
    size_t        check_interval;
    size_t        scaling_iters;
    int           polish;
    double        polish_delta;
    size_t        polish_refine_iter;
    ls_ordering_t ordering;
} ls_admm_qp_config_t;

typedef struct ls_admm_qp_report {
    ls_qp_status_t status;
    size_t         iterations;
    size_t         rho_updates;
    double         obj_val;
    double         prim_res;
    double         dual_res;
    int            polished;
} ls_admm_qp_report_t;

/* Callback signatures for NLLS Jacobians and JFNK analytic JVPs */
typedef ls_status_t (*ls_nlls_dense_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_dense_t**        out_jac,
    void*               user_data
);

typedef ls_status_t (*ls_nlls_csr_jac_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_csr_t**          out_jac,
    void*               user_data
);

typedef ls_status_t (*ls_jfnk_jvp_fn)(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    const ls_vec_t*     v,
    ls_vec_t*           jv,
    void*               user_data
);

LS_API ls_lm_config_t       ls_lm_config_default(void);
LS_API ls_dogleg_config_t   ls_dogleg_config_default(void);
LS_API ls_jfnk_config_t     ls_jfnk_config_default(void);
LS_API ls_anderson_config_t ls_anderson_config_default(void);
LS_API ls_admm_qp_config_t  ls_admm_qp_config_default(void);

/* Pillar 1: GPU Nonlinear Least-Squares */
LS_API ls_status_t ls_eval_robust_loss_and_weights(const ls_context_t* ctx, const ls_vec_t* residual, size_t block_size, ls_robust_loss_kind_t loss_kind, double loss_delta, ls_vec_t* out_sqrt_weights, double* out_cost);
LS_API ls_status_t ls_nlls_lm_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);
LS_API ls_status_t ls_nlls_lm_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);
LS_API ls_status_t ls_nlls_dogleg_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);
LS_API ls_status_t ls_nlls_dogleg_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);

/* Pillar 2: JFNK & GPU Anderson Acceleration */
LS_API ls_status_t ls_jfnk_solve(const ls_context_t* ctx, size_t dim, ls_apply_fn eval_residual, ls_jfnk_jvp_fn eval_jvp, const ls_precond_t* precond, void* user_data, ls_vec_t* x, const ls_jfnk_config_t* config, ls_jfnk_report_t* out_report);
LS_API ls_status_t ls_anderson_create(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, const ls_anderson_config_t* config, ls_anderson_t** out_handle);
LS_API ls_status_t ls_anderson_reset(ls_anderson_t* handle);
LS_API ls_status_t ls_anderson_depth(const ls_anderson_t* handle, size_t* out_depth);
LS_API ls_status_t ls_anderson_step(const ls_context_t* ctx, ls_anderson_t* handle, const ls_vec_t* x, const ls_vec_t* g_x, ls_vec_t* x_next, double* out_residual);
LS_API ls_status_t ls_anderson_solve(const ls_context_t* ctx, ls_anderson_t* handle, ls_apply_fn eval_g, void* user_data, ls_vec_t* x, ls_anderson_report_t* out_report);
LS_API void        ls_anderson_destroy(ls_anderson_t* handle);

/* Pillar 3: GPU ADMM Quadratic Programming Solver */
LS_API ls_status_t ls_admm_qp_setup(const ls_context_t* ctx, const ls_csr_t* p, const ls_vec_t* q, const ls_csr_t* a, const ls_vec_t* l, const ls_vec_t* u, const ls_admm_qp_config_t* config, ls_admm_qp_t** out_handle);
LS_API ls_status_t ls_admm_qp_solve(const ls_context_t* ctx, ls_admm_qp_t* handle, ls_vec_t** out_x, ls_vec_t** out_z, ls_vec_t** out_y, ls_admm_qp_report_t* out_report);
LS_API ls_status_t ls_admm_qp_warm_start(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* x0, const ls_vec_t* y0);
LS_API ls_status_t ls_admm_qp_reset_state(const ls_context_t* ctx, ls_admm_qp_t* handle);
LS_API ls_status_t ls_admm_qp_update_q(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_q);
LS_API ls_status_t ls_admm_qp_update_bounds(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_l, const ls_vec_t* new_u);
LS_API void        ls_admm_qp_destroy(ls_admm_qp_t* handle);

/* ============================================================================
 * Randomized Nystrom Approximation & Nystrom-PCG Preconditioner
 * ========================================================================== */

typedef int32_t ls_nystrom_sketch_t;
#define LS_NYSTROM_GAUSSIAN ((ls_nystrom_sketch_t)0)
#define LS_NYSTROM_SRHT     ((ls_nystrom_sketch_t)1)

typedef struct ls_nystrom_config {
    size_t              rank;
    size_t              oversampling;
    double              shift;       /* < 0.0 selects adaptive machine-precision shift */
    size_t              power_iters;
    ls_nystrom_sketch_t sketch;
    uint64_t            seed;
} ls_nystrom_config_t;

LS_API ls_nystrom_config_t ls_nystrom_config_default(size_t rank);

LS_API ls_status_t ls_nystrom_approx_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);
LS_API ls_status_t ls_nystrom_approx_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);
LS_API ls_status_t ls_nystrom_approx_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);

LS_API ls_status_t ls_precond_nystrom_from_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_nystrom_from_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_nystrom_from_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
LS_API ls_status_t ls_precond_nystrom_update_regularization(const ls_context_t* ctx, ls_precond_t* precond, double new_mu);

LS_API ls_status_t ls_nystrom_pcg_solve_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);
LS_API ls_status_t ls_nystrom_pcg_solve_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);

/* ============================================================================
 * GPU Tensor Decompositions (DenseTensor, Tucker/HOSVD/HOOI, CP-ALS, TT-SVD)
 * ========================================================================== */

typedef struct ls_tensor ls_tensor_t;
typedef struct ls_tucker ls_tucker_t;
typedef struct ls_cp     ls_cp_t;
typedef struct ls_tt     ls_tt_t;

typedef struct ls_tucker_config {
    double   rel_tol;      /* < 0.0 uses explicit ranks; >= 0.0 enables adaptive truncation */
    size_t   max_iters;
    double   tol;
    int      use_rsvd;
    size_t   oversampling;
    size_t   power_iters;
    uint64_t seed;
} ls_tucker_config_t;

LS_API ls_tucker_config_t ls_tucker_config_default(void);

typedef int32_t ls_cp_init_t;
#define LS_CP_INIT_HOSVD  ((ls_cp_init_t)0)
#define LS_CP_INIT_RANDOM ((ls_cp_init_t)1)

typedef struct ls_cp_config {
    size_t       rank;
    size_t       max_iters;
    double       tol;
    ls_cp_init_t init;
    double       regularization;
    uint64_t     seed;
} ls_cp_config_t;

LS_API ls_cp_config_t ls_cp_config_default(size_t rank);

typedef struct ls_tt_config {
    double   rel_tol;
    size_t   max_rank;     /* 0 = uncapped */
    int      use_rsvd;
    size_t   oversampling;
    size_t   power_iters;
    uint64_t seed;
} ls_tt_config_t;

LS_API ls_tt_config_t ls_tt_config_default(double rel_tol);

/* DenseTensor container, unfolding/folding, TTM, and norms */
LS_API ls_status_t ls_tensor_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_from_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_from_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_from_row_major_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_from_row_major_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_to_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);
LS_API ls_status_t ls_tensor_to_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);
LS_API ls_status_t ls_tensor_to_row_major_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);
LS_API ls_status_t ls_tensor_to_row_major_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);
LS_API ls_status_t ls_tensor_ndim(const ls_tensor_t* tensor, size_t* out_ndim);
LS_API ls_status_t ls_tensor_shape(const ls_tensor_t* tensor, size_t* out_shape, size_t ndim);
LS_API ls_status_t ls_tensor_numel(const ls_tensor_t* tensor, size_t* out_numel);
LS_API ls_status_t ls_tensor_unfold(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, ls_dense_t** out_mat);
LS_API ls_status_t ls_tensor_fold(const ls_context_t* ctx, const ls_dense_t* mat, size_t mode, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_ttm(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, const ls_dense_t* mat, ls_transpose_t trans, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tensor_frobenius_norm(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_norm);
LS_API ls_status_t ls_tensor_relative_error(const ls_context_t* ctx, const ls_tensor_t* a, const ls_tensor_t* b, double* out_err);
LS_API void        ls_tensor_destroy(ls_tensor_t* tensor);

/* Tucker / ST-HOSVD / HOOI */
LS_API ls_status_t ls_hosvd(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);
LS_API ls_status_t ls_tucker_hooi(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);
LS_API ls_status_t ls_tucker_reconstruct(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tucker_core(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_core);
LS_API ls_status_t ls_tucker_factor(const ls_context_t* ctx, const ls_tucker_t* tucker, size_t mode, ls_dense_t** out_factor);
LS_API ls_status_t ls_tucker_ranks(const ls_tucker_t* tucker, size_t* out_ranks, size_t ndim);
LS_API ls_status_t ls_tucker_info(const ls_tucker_t* tucker, size_t* out_iterations, int* out_converged, double* out_compression_ratio);
LS_API void        ls_tucker_destroy(ls_tucker_t* tucker);

/* CP-ALS & MTTKRP */
LS_API ls_status_t ls_mttkrp(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_dense_t* const* factors, size_t num_factors, size_t mode, ls_dense_t** out_mat);
LS_API ls_status_t ls_cp_als(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_cp_config_t* config, ls_cp_t** out_cp);
LS_API ls_status_t ls_cp_reconstruct(const ls_context_t* ctx, const ls_cp_t* cp, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_cp_weights(const ls_context_t* ctx, const ls_cp_t* cp, ls_vec_t** out_weights);
LS_API ls_status_t ls_cp_factor(const ls_context_t* ctx, const ls_cp_t* cp, size_t mode, ls_dense_t** out_factor);
LS_API ls_status_t ls_cp_info(const ls_cp_t* cp, size_t* out_rank, size_t* out_iterations, int* out_converged, double* out_fit);
LS_API void        ls_cp_destroy(ls_cp_t* cp);

/* Tensor-Train SVD & Rounding */
LS_API ls_status_t ls_tt_svd(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_tt_config_t* config, ls_tt_t** out_tt);
LS_API ls_status_t ls_tt_round(const ls_context_t* ctx, const ls_tt_t* tt, const ls_tt_config_t* config, ls_tt_t** out_tt);
LS_API ls_status_t ls_tt_reconstruct(const ls_context_t* ctx, const ls_tt_t* tt, ls_tensor_t** out_tensor);
LS_API ls_status_t ls_tt_frobenius_norm(const ls_context_t* ctx, const ls_tt_t* tt, double* out_norm);
LS_API ls_status_t ls_tt_dot(const ls_context_t* ctx, const ls_tt_t* a, const ls_tt_t* b, double* out_dot);
LS_API ls_status_t ls_tt_core(const ls_context_t* ctx, const ls_tt_t* tt, size_t mode, ls_tensor_t** out_core);
LS_API ls_status_t ls_tt_ranks(const ls_tt_t* tt, size_t* out_ranks, size_t len);
LS_API ls_status_t ls_tt_info(const ls_tt_t* tt, size_t* out_ndim, size_t* out_max_rank, double* out_compression_ratio);
LS_API void        ls_tt_destroy(ls_tt_t* tt);

/* ============================================================================
 * GPU Interpolative Decomposition (ID) & CUR Matrix Factorizations
 * ========================================================================== */

typedef struct ls_id  ls_id_t;
typedef struct ls_cur ls_cur_t;

typedef int32_t ls_id_side_t;
#define LS_ID_COLUMN ((ls_id_side_t)0)
#define LS_ID_ROW    ((ls_id_side_t)1)

typedef int32_t ls_id_method_t;
#define LS_ID_DIRECT     ((ls_id_method_t)0)
#define LS_ID_RANDOMIZED ((ls_id_method_t)1)

typedef int32_t ls_cur_core_method_t;
#define LS_CUR_LEAST_SQUARES ((ls_cur_core_method_t)0)
#define LS_CUR_INTERSECTION  ((ls_cur_core_method_t)1)

typedef struct ls_id_config {
    size_t         rank;
    ls_id_side_t   side;
    ls_id_method_t method;
    size_t         oversampling;
    size_t         power_iters;
    double         tol;   /* < 0.0 disables adaptive tolerance (uses fixed rank) */
    uint64_t       seed;
} ls_id_config_t;

LS_API ls_id_config_t ls_id_config_default(size_t rank);

typedef struct ls_cur_config {
    size_t               col_rank;
    size_t               row_rank; /* 0 defaults to col_rank */
    ls_id_method_t       method;
    ls_cur_core_method_t core_method;
    size_t               oversampling;
    size_t               power_iters;
    double               tol;   /* < 0.0 disables adaptive tolerance */
    double               rcond; /* < 0.0 uses default max(k_c, k_r) * eps */
    uint64_t             seed;
} ls_cur_config_t;

LS_API ls_cur_config_t ls_cur_config_default(size_t rank);

/* Interpolative Decomposition */
LS_API ls_status_t ls_interpolative_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_id_config_t* config, ls_id_t** out_id);
LS_API ls_status_t ls_id_info(const ls_id_t* id, ls_id_side_t* out_side, size_t* out_nrows, size_t* out_ncols, size_t* out_rank, size_t* out_numerical_rank);
LS_API ls_status_t ls_id_indices(const ls_id_t* id, size_t* out_indices, size_t len);
LS_API ls_status_t ls_id_skeleton(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
LS_API ls_status_t ls_id_interp(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
LS_API ls_status_t ls_id_reconstruct(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
LS_API ls_status_t ls_id_apply(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);
LS_API ls_status_t ls_id_apply_transpose(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);
LS_API void        ls_id_destroy(ls_id_t* id);

/* CUR Decomposition */
LS_API ls_status_t ls_cur_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_cur_config_t* config, ls_cur_t** out_cur);
LS_API ls_status_t ls_cur_info(const ls_cur_t* cur, size_t* out_nrows, size_t* out_ncols, size_t* out_col_rank, size_t* out_row_rank);
LS_API ls_status_t ls_cur_col_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);
LS_API ls_status_t ls_cur_row_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);
LS_API ls_status_t ls_cur_c(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_c);
LS_API ls_status_t ls_cur_u(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_u);
LS_API ls_status_t ls_cur_r(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_r);
LS_API ls_status_t ls_cur_reconstruct(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_mat);
LS_API ls_status_t ls_cur_apply(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);
LS_API ls_status_t ls_cur_apply_transpose(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);
LS_API void        ls_cur_destroy(ls_cur_t* cur);

/* ============================================================================
 * GPU Stochastic Trace & Diagonal Estimation (Hutch++ / SLQ / XTrace / XDiag)
 * ========================================================================== */

typedef int32_t ls_probe_dist_t;
#define LS_PROBE_RADEMACHER ((ls_probe_dist_t)0)
#define LS_PROBE_GAUSSIAN   ((ls_probe_dist_t)1)
#define LS_PROBE_SPHERE     ((ls_probe_dist_t)2)

typedef int32_t ls_matfun_kind_t;
#define LS_MATFUN_LOG     ((ls_matfun_kind_t)0)
#define LS_MATFUN_EXP     ((ls_matfun_kind_t)1)
#define LS_MATFUN_INV     ((ls_matfun_kind_t)2)
#define LS_MATFUN_SQRT    ((ls_matfun_kind_t)3)
#define LS_MATFUN_POW     ((ls_matfun_kind_t)4)
#define LS_MATFUN_ENTROPY ((ls_matfun_kind_t)5)

typedef struct ls_hutchpp_config {
    size_t          sketch_dim;
    size_t          num_probes;
    size_t          power_iters;
    ls_probe_dist_t distribution;
    uint64_t        seed;
} ls_hutchpp_config_t;

LS_API ls_hutchpp_config_t ls_hutchpp_config_default(size_t total_matvecs);

typedef struct ls_matfun_trace_config {
    ls_hutchpp_config_t hutchpp;
    size_t              lanczos_steps;
    int                 sketch_function; /* <0 auto, 0 sketch A*S, >0 sketch f(A)*S */
} ls_matfun_trace_config_t;

LS_API ls_matfun_trace_config_t ls_matfun_trace_config_default(size_t sketch_dim, size_t num_probes, size_t lanczos_steps);

typedef struct ls_xtrace_config {
    size_t          num_samples;
    ls_probe_dist_t distribution;
    uint64_t        seed;
} ls_xtrace_config_t;

LS_API ls_xtrace_config_t ls_xtrace_config_default(size_t num_samples);
LS_API ls_xtrace_config_t ls_xdiag_config_default(size_t num_samples);

typedef struct ls_trace_result {
    double trace;
    double std_error;
    double low_rank_trace;
    double residual_trace;
    size_t matvecs;
    size_t sketch_rank;
} ls_trace_result_t;

/* Hutch++ explicit trace estimation */
LS_API ls_status_t ls_hutchpp_trace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_hutchpp_trace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_hutchpp_trace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);

/* Hutch++ implicit matrix-function trace estimation (SLQ & Expokit expmv) */
LS_API ls_status_t ls_hutchpp_trace_fun_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_hutchpp_trace_fun_dense(const ls_context_t* ctx, const ls_dense_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_hutchpp_trace_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_hutchpp_trace_expmv_dense(const ls_context_t* ctx, const ls_dense_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);

/* XTrace & XDiag exchangeability-based trace and diagonal estimation */
LS_API ls_status_t ls_xtrace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_xtrace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);
LS_API ls_status_t ls_xtrace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);

LS_API ls_status_t ls_xtrace_diag_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
LS_API ls_status_t ls_xtrace_diag_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
LS_API ls_status_t ls_xtrace_diag_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
LS_API ls_status_t ls_xtrace_diag_nonsym_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
LS_API ls_status_t ls_xtrace_diag_nonsym_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);

/* ============================================================================
 * Hardware Tensor Core & Low-Precision Mixed-Precision (f16 / bf16 / tf32)
 * ========================================================================== */

typedef int32_t ls_low_precision_t;
#define LS_LOWP_NONE ((ls_low_precision_t)-1)
#define LS_LOWP_F16  ((ls_low_precision_t)0)
#define LS_LOWP_BF16 ((ls_low_precision_t)1)
#define LS_LOWP_TF32 ((ls_low_precision_t)2)

typedef int32_t ls_refinement_strategy_t;
#define LS_REFINEMENT_CLASSICAL ((ls_refinement_strategy_t)0)
#define LS_REFINEMENT_GMRES_IR  ((ls_refinement_strategy_t)1)

typedef struct ls_tensor_core_capabilities {
    int f16_f32;
    int bf16_f32;
    int tf32_f32;
    int f16_f16;
} ls_tensor_core_capabilities_t;

typedef struct ls_lowp_refinement_config {
    ls_low_precision_t       precision;
    ls_refinement_strategy_t strategy;
    int                      equilibrate;
    size_t                   max_iters;
    size_t                   gmres_restart;
    double                   rtol;
    double                   atol;
} ls_lowp_refinement_config_t;

LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f64(ls_low_precision_t precision);
LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f32(ls_low_precision_t precision);

/* Hardware capability queries */
LS_API ls_status_t ls_tensor_core_capabilities(const ls_context_t* ctx, ls_tensor_core_capabilities_t* out_caps);
LS_API int         ls_supports_tensor_core(const ls_context_t* ctx, ls_low_precision_t precision);

/* Mixed-precision Tensor Core GEMM / SpMM / SDDMM (f32 matrices, on-the-fly low-precision tiles) */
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

/* Optional Tensor Core Schur-complement low-precision hook on f32 sparse direct solvers */
LS_API ls_status_t ls_sparse_cholesky_set_low_precision(ls_sparse_cholesky_t* solver, ls_low_precision_t precision);
LS_API ls_status_t ls_sparse_lu_set_low_precision(ls_sparse_lu_t* solver, ls_low_precision_t precision);

/* Low-precision mixed-precision iterative refinement (f16 / bf16 / tf32 -> f32 or f64) */
LS_API ls_status_t ls_mixed_precision_dense_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

LS_API ls_status_t ls_mixed_precision_dense_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

LS_API ls_status_t ls_mixed_precision_sparse_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_cholesky_t*              solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

LS_API ls_status_t ls_mixed_precision_sparse_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_lu_t*                    solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);

/* ========================================================================= */
/* Multi-GPU & Distributed Linear Algebra (cuDSS MG / cuSPARSE Mg Parity)    */
/* ========================================================================= */

typedef struct ls_mg_context         ls_mg_context_t;
typedef struct ls_mg_sparse_cholesky ls_mg_sparse_cholesky_t;
typedef struct ls_mg_sparse_ldlt     ls_mg_sparse_ldlt_t;
typedef struct ls_mg_sparse_lu       ls_mg_sparse_lu_t;

typedef int32_t ls_dist_precond_t;
#define LS_DIST_PRECOND_IDENTITY              ((ls_dist_precond_t)0)
#define LS_DIST_PRECOND_JACOBI                ((ls_dist_precond_t)1)
#define LS_DIST_PRECOND_BLOCK_JACOBI_IC0      ((ls_dist_precond_t)2)
#define LS_DIST_PRECOND_BLOCK_JACOBI_ILU0     ((ls_dist_precond_t)3)
#define LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY ((ls_dist_precond_t)4)
#define LS_DIST_PRECOND_BLOCK_JACOBI_LU       ((ls_dist_precond_t)5)
#define LS_DIST_PRECOND_RAS                   ((ls_dist_precond_t)6)

/* Topology & MPI discovery */
LS_API ls_status_t ls_cuda_device_count(size_t* out_count);
LS_API int         ls_mpi_is_available(void);

/* Multi-GPU context lifecycle */
LS_API ls_status_t ls_mg_context_create_cuda(
    const size_t*     ordinals,
    size_t            num_devices,
    ls_mg_context_t** out_ctx
);
LS_API ls_status_t ls_mg_context_create_all_cuda(ls_mg_context_t** out_ctx);
LS_API ls_status_t ls_mg_context_create_wgpu(size_t num_devices, ls_mg_context_t** out_ctx);
LS_API ls_status_t ls_mg_context_create_auto(size_t num_devices, ls_mg_context_t** out_ctx);
LS_API size_t      ls_mg_context_num_devices(const ls_mg_context_t* ctx);
LS_API int         ls_mg_context_cuda_p2p_enabled(const ls_mg_context_t* ctx);
LS_API void        ls_mg_context_destroy(ls_mg_context_t* ctx);

/* Multi-GPU multifrontal sparse Cholesky (cuDSS MG parity) */
LS_API ls_status_t ls_mg_sparse_cholesky_analyze(
    const ls_mg_context_t*    mg_ctx,
    ls_dtype_t                dtype,
    size_t                    n,
    const int32_t*            row_ptr,
    const int32_t*            col_idx,
    ls_ordering_t             ordering,
    ls_mg_sparse_cholesky_t** out_solver
);
LS_API ls_status_t ls_mg_sparse_cholesky_factorize(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nnz,
    const void*              values
);
LS_API ls_status_t ls_mg_sparse_cholesky_solve(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    const void*              b,
    void*                    x
);
LS_API ls_status_t ls_mg_sparse_cholesky_solve_mat(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nrhs,
    const void*              b,
    void*                    x
);
LS_API size_t ls_mg_sparse_cholesky_separator_size(const ls_mg_sparse_cholesky_t* solver);
LS_API void   ls_mg_sparse_cholesky_destroy(ls_mg_sparse_cholesky_t* solver);

/* Multi-GPU symmetric indefinite sparse LDL^T with exact global inertia */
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
LS_API ls_status_t ls_mg_sparse_ldlt_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nnz,
    const void*            values
);
LS_API ls_status_t ls_mg_sparse_ldlt_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    const void*            b,
    void*                  x
);
LS_API ls_status_t ls_mg_sparse_ldlt_solve_mat(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);
LS_API ls_status_t ls_mg_sparse_ldlt_inertia(
    const ls_mg_sparse_ldlt_t* solver,
    ls_inertia_t*              out_inertia
);
LS_API void ls_mg_sparse_ldlt_destroy(ls_mg_sparse_ldlt_t* solver);

/* Multi-GPU general non-symmetric sparse LU */
LS_API ls_status_t ls_mg_sparse_lu_analyze(
    const ls_mg_context_t*      mg_ctx,
    ls_dtype_t                  dtype,
    size_t                      n,
    const int32_t*              row_ptr,
    const int32_t*              col_idx,
    const ls_sparse_lu_config_t* config,
    ls_mg_sparse_lu_t**         out_solver
);
LS_API ls_status_t ls_mg_sparse_lu_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    size_t                 nnz,
    const void*            values
);
LS_API ls_status_t ls_mg_sparse_lu_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    const void*            b,
    void*                  x
);
LS_API ls_status_t ls_mg_sparse_lu_solve_mat_op(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    ls_transpose_t         trans,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);
LS_API void ls_mg_sparse_lu_destroy(ls_mg_sparse_lu_t* solver);

/* Multi-GPU distributed SpMV, SpMM & Krylov (cuSPARSE Mg parity) */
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
