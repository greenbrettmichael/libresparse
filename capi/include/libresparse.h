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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBRESPARSE_H */
