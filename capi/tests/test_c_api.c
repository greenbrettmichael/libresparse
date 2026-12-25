/*
 * Comprehensive C99 end-to-end test suite for libresparse C ABI.
 * Compile strictly with: gcc -std=c99 -Wall -Wextra -Werror -pedantic
 */

#include "libresparse.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_OK(expr)                                                          \
    do {                                                                        \
        ls_status_t _st = (expr);                                               \
        if (_st != LS_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %s (%d): %s\n",          \
                    __FILE__, __LINE__, #expr, ls_status_name(_st), (int)_st,   \
                    ls_last_error_message());                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define CHECK_STATUS(expr, expected)                                            \
    do {                                                                        \
        ls_status_t _st = (expr);                                               \
        if (_st != (expected)) {                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %s (%d), expected %s (%d): %s\n", \
                    __FILE__, __LINE__, #expr, ls_status_name(_st), (int)_st,   \
                    ls_status_name((expected)), (int)(expected),                \
                    ls_last_error_message());                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define CHECK_TRUE(cond)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: assertion failed: %s\n",             \
                    __FILE__, __LINE__, #cond);                                 \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                   \
    do {                                                                        \
        double _a = (double)(a);                                                \
        double _b = (double)(b);                                                \
        if (fabs(_a - _b) > (tol)) {                                            \
            fprintf(stderr, "FAIL [%s:%d]: |%g - %g| = %g > %g\n",              \
                    __FILE__, __LINE__, _a, _b, fabs(_a - _b), (double)(tol));  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* ============================================================================
 * Callback helpers for matrix-free iterative tests
 * ============================================================================ */

typedef struct {
    const ls_csr_t* mat;
    int             fail_on_call;
    int             calls;
} csr_cb_state_t;

static ls_status_t csr_op_callback(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
) {
    csr_cb_state_t* st = (csr_cb_state_t*)user_data;
    st->calls++;
    if (st->fail_on_call) {
        return LS_ERR_INVALID_ARG;
    }
    return ls_csr_spmv(ctx, LS_NO_TRANS, 1.0, st->mat, x, 0.0, y);
}

static ls_status_t csr_t_op_callback(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
) {
    csr_cb_state_t* st = (csr_cb_state_t*)user_data;
    st->calls++;
    return ls_csr_spmv(ctx, LS_TRANS, 1.0, st->mat, x, 0.0, y);
}

typedef struct {
    const ls_precond_t* inner;
    int                 calls;
} precond_cb_state_t;

static ls_status_t precond_callback(
    const ls_context_t* ctx,
    const ls_vec_t*     r,
    ls_vec_t*           z,
    void*               user_data
) {
    precond_cb_state_t* st = (precond_cb_state_t*)user_data;
    st->calls++;
    return ls_precond_apply(ctx, st->inner, r, z);
}

/* ============================================================================
 * Test Groups (f64)
 * ============================================================================ */

static void test_errors_and_diagnostics(const ls_context_t* ctx) {
    ls_vec_t* v32 = NULL;
    ls_vec_t* v64 = NULL;
    double out = 0.0;

    /* Null-safe destructors */
    ls_context_destroy(NULL);
    ls_vec_destroy(NULL);
    ls_dense_destroy(NULL);
    ls_csr_destroy(NULL);
    ls_batched_destroy(NULL);
    ls_batched_lu_pivots_destroy(NULL);
    ls_dense_lu_destroy(NULL);
    ls_sparse_cholesky_destroy(NULL);
    ls_sparse_ldlt_destroy(NULL);
    ls_sparse_lu_destroy(NULL);
    ls_sparse_qr_destroy(NULL);
    ls_precond_destroy(NULL);
    ls_csr_transpose_pair_destroy(NULL);

    /* Null pointer & invalid enum checks */
    CHECK_STATUS(ls_vec_create_zeros(NULL, LS_DTYPE_F32, 4, &v32), LS_ERR_NULL_POINTER);
    CHECK_TRUE(strlen(ls_last_error_message()) > 0);
    ls_clear_last_error();
    CHECK_TRUE(strlen(ls_last_error_message()) == 0);

    CHECK_STATUS(ls_vec_create_zeros(ctx, 99, 4, &v32), LS_ERR_INVALID_ARG);
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F32, 4, &v32));

    if (ls_context_supports_f64(ctx)) {
        CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &v64));
        CHECK_STATUS(ls_dot(ctx, v32, v64, &out), LS_ERR_DTYPE_MISMATCH);
        ls_vec_destroy(v64);
    } else {
        CHECK_STATUS(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &v64), LS_ERR_UNSUPPORTED_PRECISION);
    }

    ls_vec_destroy(v32);
}

static void test_blas_and_containers_f32(const ls_context_t* ctx) {
    float xh[4] = {1.0f, -2.0f, 3.0f, -4.0f};
    float yh[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float outh[4] = {0};
    ls_vec_t* x = NULL;
    ls_vec_t* y = NULL;
    double val = 0.0;
    size_t idx = 0;

    CHECK_OK(ls_vec_from_f32(ctx, xh, 4, &x));
    CHECK_OK(ls_vec_from_f32(ctx, yh, 4, &y));
    CHECK_TRUE(ls_vec_len(x) == 4);
    CHECK_TRUE(ls_vec_dtype(x) == LS_DTYPE_F32);

    CHECK_OK(ls_dot(ctx, x, y, &val));
    CHECK_NEAR(val, 1.0*5.0 - 2.0*6.0 + 3.0*7.0 - 4.0*8.0, 1e-4);

    CHECK_OK(ls_nrm2(ctx, x, &val));
    CHECK_NEAR(val, sqrt(30.0), 1e-4);

    CHECK_OK(ls_inf_norm(ctx, x, &val));
    CHECK_NEAR(val, 4.0, 1e-4);

    CHECK_OK(ls_iamax(ctx, x, &idx, &val));
    CHECK_TRUE(idx == 3);
    CHECK_NEAR(val, 4.0, 1e-4);

    CHECK_OK(ls_axpy(ctx, 2.0, x, y));
    CHECK_OK(ls_vec_to_f32(ctx, y, outh, 4));
    CHECK_NEAR(outh[0], 7.0, 1e-4);
    CHECK_NEAR(outh[1], 2.0, 1e-4);
    CHECK_NEAR(outh[2], 13.0, 1e-4);
    CHECK_NEAR(outh[3], 0.0, 1e-4);

    CHECK_OK(ls_scal(ctx, 0.5, y));
    CHECK_OK(ls_axpby(ctx, 1.0, x, 2.0, y));
    CHECK_OK(ls_vec_to_f32(ctx, y, outh, 4));
    CHECK_NEAR(outh[0], 8.0, 1e-4);

    ls_vec_destroy(x);
    ls_vec_destroy(y);
}

static void test_dense_blas_and_solvers_f64(const ls_context_t* ctx) {
    /* 3x3 SPD matrix A = [[4,1,0],[1,4,1],[0,1,4]] (row-major == col-major) */
    double a_host[9] = {
        4.0, 1.0, 0.0,
        1.0, 4.0, 1.0,
        0.0, 1.0, 4.0
    };
    double b_host[3] = {5.0, 6.0, 5.0}; /* true x = [1, 1, 1] */
    double x_host[3] = {0};

    ls_dense_t* a = NULL;
    ls_dense_t* a_copy = NULL;
    ls_dense_t* c = NULL;
    ls_vec_t* b = NULL;
    ls_vec_t* x = NULL;

    CHECK_OK(ls_dense_from_row_major_f64(ctx, 3, 3, a_host, &a));
    CHECK_TRUE(ls_dense_nrows(a) == 3 && ls_dense_ncols(a) == 3);
    CHECK_TRUE(ls_dense_dtype(a) == LS_DTYPE_F64);

    CHECK_OK(ls_vec_from_f64(ctx, b_host, 3, &b));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 3, &x));

    /* GEMV */
    CHECK_OK(ls_gemv(ctx, LS_NO_TRANS, 1.0, a, b, 0.0, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 3));
    CHECK_NEAR(x_host[0], 26.0, 1e-10);
    CHECK_NEAR(x_host[1], 34.0, 1e-10);
    CHECK_NEAR(x_host[2], 26.0, 1e-10);

    /* GEMM & SYRK */
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F64, 3, 3, &c));
    CHECK_OK(ls_gemm(ctx, LS_NO_TRANS, LS_NO_TRANS, 1.0, a, a, 0.0, c));
    double c_host[9] = {0};
    CHECK_OK(ls_dense_to_col_major_f64(ctx, c, c_host, 9));
    CHECK_NEAR(c_host[0], 17.0, 1e-10);
    CHECK_NEAR(c_host[4], 18.0, 1e-10);

    CHECK_OK(ls_syrk(ctx, LS_LOWER, LS_NO_TRANS, 1.0, a, 0.0, c));

    /* Dense Cholesky (Lower) + TRSV + TRSM */
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F64, 3, 3, &a_copy));
    CHECK_OK(ls_dense_copy(ctx, a, a_copy));
    CHECK_OK(ls_potrf(ctx, LS_LOWER, a_copy));
    CHECK_OK(ls_vec_copy(ctx, b, x));
    CHECK_OK(ls_potrs_vec(ctx, LS_LOWER, a_copy, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 3));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[1], 1.0, 1e-11);
    CHECK_NEAR(x_host[2], 1.0, 1e-11);

    /* Dense Cholesky (Upper) */
    CHECK_OK(ls_dense_copy(ctx, a, a_copy));
    CHECK_OK(ls_potrf(ctx, LS_UPPER, a_copy));
    CHECK_OK(ls_vec_copy(ctx, b, x));
    CHECK_OK(ls_potrs_vec(ctx, LS_UPPER, a_copy, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 3));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);

    /* Non-SPD error check */
    double neg_host[4] = {-1.0, 0.0, 0.0, 1.0};
    ls_dense_t* neg = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, neg_host, &neg));
    CHECK_STATUS(ls_potrf(ctx, LS_LOWER, neg), LS_ERR_NOT_POSITIVE_DEFINITE);
    ls_dense_destroy(neg);

    /* Dense QR solve (overdetermined 4x2) */
    double qr_a[8] = {
        1.0, 1.0, 1.0, 1.0,
        0.0, 1.0, 2.0, 3.0
    };
    double qr_b[4] = {1.0, 3.0, 5.0, 7.0}; /* exact: 1 + 2*t */
    ls_dense_t* qm = NULL;
    ls_vec_t* qb = NULL;
    ls_vec_t* qx = NULL;
    double qx_host[2] = {0};
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 4, 2, qr_a, &qm));
    CHECK_OK(ls_vec_from_f64(ctx, qr_b, 4, &qb));
    CHECK_OK(ls_qr_solve(ctx, qm, qb, &qx));
    CHECK_OK(ls_vec_to_f64(ctx, qx, qx_host, 2));
    CHECK_NEAR(qx_host[0], 1.0, 1e-11);
    CHECK_NEAR(qx_host[1], 2.0, 1e-11);
    ls_dense_destroy(qm);
    ls_vec_destroy(qb);
    ls_vec_destroy(qx);

    /* Stateful DenseLu (unsymmetric + Trans) */
    double u_host[9] = {
        2.0, 1.0, 0.0,
        3.0, 4.0, 1.0,
        0.0, 2.0, 5.0
    }; /* col-major: rows are [2,3,0], [1,4,2], [0,1,5] */
    ls_dense_t* um = NULL;
    ls_dense_lu_t* dlu = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 3, 3, u_host, &um));
    CHECK_OK(ls_dense_lu_create(ctx, LS_DTYPE_F64, &dlu));
    CHECK_TRUE(ls_dense_lu_is_factorized(dlu) == 0);
    CHECK_STATUS(ls_dense_lu_solve(ctx, dlu, LS_NO_TRANS, b, x), LS_ERR_NOT_FACTORIZED);
    CHECK_OK(ls_dense_lu_factorize(ctx, dlu, um));
    CHECK_TRUE(ls_dense_lu_is_factorized(dlu) == 1);
    CHECK_TRUE(ls_dense_lu_dim(dlu) == 3);
    /* b = A*[1,1,1] = [5, 7, 6] */
    double ub_host[3] = {5.0, 7.0, 6.0};
    CHECK_OK(ls_vec_write_f64(ctx, b, ub_host, 3));
    CHECK_OK(ls_dense_lu_solve(ctx, dlu, LS_NO_TRANS, b, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 3));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[1], 1.0, 1e-11);
    CHECK_NEAR(x_host[2], 1.0, 1e-11);
    ls_dense_lu_destroy(dlu);
    ls_dense_destroy(um);

    /* Symmetric eigensolver syevd + generalized sygvd + thin SVD gesvd */
    ls_vec_t* evals = NULL;
    ls_dense_t* evecs = NULL;
    double ev_host[3] = {0};
    CHECK_OK(ls_syevd(ctx, LS_EIG_VALUES_AND_VECTORS, LS_LOWER, a, &evals, &evecs));
    CHECK_OK(ls_vec_to_f64(ctx, evals, ev_host, 3));
    /* Eigenvalues of tridiag(1,4,1) are 4 - sqrt(2), 4, 4 + sqrt(2) */
    CHECK_NEAR(ev_host[0], 4.0 - sqrt(2.0), 1e-10);
    CHECK_NEAR(ev_host[1], 4.0, 1e-10);
    CHECK_NEAR(ev_host[2], 4.0 + sqrt(2.0), 1e-10);
    ls_vec_destroy(evals);
    ls_dense_destroy(evecs);

    /* sygvd: A*x = lambda * (2*I) * x -> eigenvalues halved */
    double b2_host[9] = {2.0,0.0,0.0, 0.0,2.0,0.0, 0.0,0.0,2.0};
    ls_dense_t* b2 = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 3, 3, b2_host, &b2));
    CHECK_OK(ls_sygvd(ctx, LS_GEN_EIG_AX_LAMBDA_BX, LS_EIG_VALUES_ONLY, LS_LOWER, a, b2, &evals, NULL));
    CHECK_OK(ls_vec_to_f64(ctx, evals, ev_host, 3));
    CHECK_NEAR(ev_host[0], (4.0 - sqrt(2.0)) * 0.5, 1e-10);
    CHECK_NEAR(ev_host[1], 2.0, 1e-10);
    CHECK_NEAR(ev_host[2], (4.0 + sqrt(2.0)) * 0.5, 1e-10);
    ls_vec_destroy(evals);
    ls_dense_destroy(b2);

    /* gesvd */
    ls_vec_t* sv = NULL;
    ls_dense_t* su = NULL;
    ls_dense_t* svt = NULL;
    CHECK_OK(ls_gesvd(ctx, LS_SVD_THIN_VECTORS, a, &sv, &su, &svt));
    CHECK_OK(ls_vec_to_f64(ctx, sv, ev_host, 3));
    CHECK_NEAR(ev_host[0], 4.0 + sqrt(2.0), 1e-10);
    CHECK_NEAR(ev_host[1], 4.0, 1e-10);
    CHECK_NEAR(ev_host[2], 4.0 - sqrt(2.0), 1e-10);
    ls_vec_destroy(sv);
    ls_dense_destroy(su);
    ls_dense_destroy(svt);

    /* Mixed-precision dense Cholesky refinement */
    CHECK_OK(ls_vec_write_f64(ctx, b, b_host, 3));
    ls_refinement_report_t mp_rep;
    CHECK_OK(ls_mixed_precision_dense_cholesky_solve(ctx, a, b, x, NULL, &mp_rep));
    CHECK_TRUE(mp_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 3));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[1], 1.0, 1e-11);
    CHECK_NEAR(x_host[2], 1.0, 1e-11);

    ls_dense_destroy(a);
    ls_dense_destroy(a_copy);
    ls_dense_destroy(c);
    ls_vec_destroy(b);
    ls_vec_destroy(x);
}

static void test_batched_solvers_f64(const ls_context_t* ctx) {
    /* 2 batches of 2x2 matrices */
    double a_data[8] = {
        4.0, 1.0, 1.0, 3.0,   /* batch 0: [[4,1],[1,3]] */
        5.0, 2.0, 2.0, 6.0    /* batch 1: [[5,2],[2,6]] */
    };
    double b_data[4] = {
        5.0, 4.0,             /* batch 0 rhs -> x = [1, 1] */
        7.0, 8.0              /* batch 1 rhs -> x = [1, 1] */
    };
    double out[4] = {0};

    ls_batched_t* ba = NULL;
    ls_batched_t* bb = NULL;
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 2, a_data, &ba));
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 1, b_data, &bb));
    CHECK_TRUE(ls_batched_batch_count(ba) == 2);
    CHECK_TRUE(ls_batched_nrows(ba) == 2 && ls_batched_ncols(ba) == 2);

    /* Batched Cholesky */
    CHECK_OK(ls_potrf_strided_batched(ctx, ba));
    CHECK_OK(ls_potrs_strided_batched(ctx, ba, bb));
    CHECK_OK(ls_batched_to_col_major_f64(ctx, bb, out, 4));
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(out[i], 1.0, 1e-11);
    }
    ls_batched_destroy(ba);
    ls_batched_destroy(bb);

    /* Batched LU */
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 2, a_data, &ba));
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 1, b_data, &bb));
    ls_batched_lu_pivots_t* piv = NULL;
    CHECK_OK(ls_getrf_strided_batched(ctx, ba, &piv));
    CHECK_OK(ls_getrs_strided_batched(ctx, LS_NO_TRANS, ba, piv, bb));
    CHECK_OK(ls_batched_to_col_major_f64(ctx, bb, out, 4));
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(out[i], 1.0, 1e-11);
    }
    ls_batched_lu_pivots_destroy(piv);
    ls_batched_destroy(ba);
    ls_batched_destroy(bb);

    /* Batched QR solve */
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 2, a_data, &ba));
    CHECK_OK(ls_batched_from_col_major_f64(ctx, 2, 2, 1, b_data, &bb));
    ls_batched_t* bx = NULL;
    CHECK_OK(ls_qr_solve_strided_batched(ctx, ba, bb, &bx));
    CHECK_OK(ls_batched_to_col_major_f64(ctx, bx, out, 4));
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(out[i], 1.0, 1e-11);
    }
    ls_batched_destroy(ba);
    ls_batched_destroy(bb);
    ls_batched_destroy(bx);
}

static void test_sparse_direct_and_refinement_f64(const ls_context_t* ctx) {
    /* 4x4 SPD tridiagonal built from UPPER triangle only (Ceres-style normal equations) */
    const int32_t tri_rp[5] = {0, 2, 4, 6, 7};
    const int32_t tri_ci[7] = {0, 1,  1, 2,  2, 3,  3};
    const double  tri_v[7]  = {4.0, -1.0,  4.0, -1.0,  4.0, -1.0,  4.0};

    ls_csr_t* a = NULL;
    CHECK_OK(ls_csr_from_symmetric_triangle_f64(ctx, 4, LS_UPPER, tri_rp, tri_ci, tri_v, 7, &a));
    CHECK_TRUE(ls_csr_nrows(a) == 4 && ls_csr_ncols(a) == 4 && ls_csr_nnz(a) == 10);

    /* b = A * [1, 2, 3, 4] = [2, 4, 6, 13] */
    double b_host[4] = {2.0, 4.0, 6.0, 13.0};
    double x_host[4] = {0};
    ls_vec_t* b = NULL;
    ls_vec_t* x = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, b_host, 4, &b));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &x));

    /* SparseCholesky: analyze_csr -> factorize -> solve -> add_diagonal -> refactorize -> solve */
    ls_sparse_cholesky_t* chol = NULL;
    CHECK_OK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F64, a, LS_ORDERING_AMD, &chol));
    CHECK_TRUE(ls_sparse_cholesky_dim(chol) == 4);
    CHECK_TRUE(ls_sparse_cholesky_dtype(chol) == LS_DTYPE_F64);
    CHECK_TRUE(ls_sparse_cholesky_is_factorized(chol) == 0);
    CHECK_STATUS(ls_sparse_cholesky_solve(ctx, chol, b, x), LS_ERR_NOT_FACTORIZED);

    CHECK_OK(ls_sparse_cholesky_factorize(ctx, chol, a));
    CHECK_TRUE(ls_sparse_cholesky_is_factorized(chol) == 1);
    CHECK_TRUE(ls_sparse_cholesky_nnz_l(chol) >= 4);
    CHECK_OK(ls_sparse_cholesky_solve(ctx, chol, b, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[1], 2.0, 1e-11);
    CHECK_NEAR(x_host[2], 3.0, 1e-11);
    CHECK_NEAR(x_host[3], 4.0, 1e-11);

    /* Mixed-precision sparse Cholesky: analyze f64 CSR into f32 solver, solve + refine to f64 */
    ls_sparse_cholesky_t* chol_f32 = NULL;
    ls_refinement_report_t mp_rep;
    CHECK_OK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F32, a, LS_ORDERING_AMD, &chol_f32));
    CHECK_OK(ls_mixed_precision_sparse_cholesky_solve(ctx, a, chol_f32, b, x, NULL, &mp_rep));
    CHECK_TRUE(mp_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[3], 4.0, 1e-11);

    /* Reuse f32 factor with a new RHS via refine */
    double b2_host[4] = {3.0, 2.0, 2.0, 3.0}; /* A * [1, 1, 1, 1] */
    CHECK_OK(ls_vec_write_f64(ctx, b, b2_host, 4));
    CHECK_OK(ls_mixed_precision_sparse_cholesky_refine(ctx, a, chol_f32, b, x, NULL, &mp_rep));
    CHECK_TRUE(mp_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-11);
    CHECK_NEAR(x_host[2], 1.0, 1e-11);
    ls_sparse_cholesky_destroy(chol_f32);

    /* SparseLdlt on symmetric indefinite KKT matrix [[2,0,1],[0,2,1],[1,1,0]] */
    const int32_t kkt_rp[4] = {0, 2, 4, 6};
    const int32_t kkt_ci[6] = {0, 2,  1, 2,  0, 1};
    const double  kkt_v[6]  = {2.0, 1.0,  2.0, 1.0,  1.0, 1.0};
    ls_csr_t* kkt = NULL;
    ls_sparse_ldlt_t* ldlt = NULL;
    ls_inertia_t inertia = {0, 0, 0};
    CHECK_OK(ls_csr_from_host_f64(ctx, 3, 3, kkt_rp, kkt_ci, kkt_v, 6, &kkt));
    CHECK_OK(ls_sparse_ldlt_analyze_csr(ctx, LS_DTYPE_F64, kkt, LS_ORDERING_AMD, NULL, &ldlt));
    CHECK_OK(ls_sparse_ldlt_factorize(ctx, ldlt, kkt, &inertia));
    CHECK_TRUE(inertia.positive == 2 && inertia.negative == 1 && inertia.zero == 0);
    double kb_host[3] = {3.0, 3.0, 2.0}; /* KKT * [1, 1, 1] */
    double kx_host[3] = {0};
    ls_vec_t* kb = NULL;
    ls_vec_t* kx = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, kb_host, 3, &kb));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 3, &kx));
    CHECK_OK(ls_sparse_ldlt_solve(ctx, ldlt, kb, kx));
    CHECK_OK(ls_vec_to_f64(ctx, kx, kx_host, 3));
    CHECK_NEAR(kx_host[0], 1.0, 1e-10);
    CHECK_NEAR(kx_host[1], 1.0, 1e-10);
    CHECK_NEAR(kx_host[2], 1.0, 1e-10);
    ls_sparse_ldlt_destroy(ldlt);
    ls_csr_destroy(kkt);
    ls_vec_destroy(kb);
    ls_vec_destroy(kx);

    /* SparseLu on unsymmetric matrix [[3,1,0],[2,4,1],[0,3,5]] */
    const int32_t lu_rp[4] = {0, 2, 5, 7};
    const int32_t lu_ci[7] = {0, 1,  0, 1, 2,  1, 2};
    const double  lu_v[7]  = {3.0, 1.0,  2.0, 4.0, 1.0,  3.0, 5.0};
    ls_csr_t* lum = NULL;
    ls_sparse_lu_t* splu = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, 3, 3, lu_rp, lu_ci, lu_v, 7, &lum));
    ls_sparse_lu_config_t lucfg = ls_sparse_lu_config_default();
    CHECK_OK(ls_sparse_lu_analyze_csr(ctx, lum, &lucfg, &splu));
    CHECK_OK(ls_sparse_lu_factorize(ctx, splu, lum));
    CHECK_TRUE(ls_sparse_lu_is_factorized(splu) == 1 && ls_sparse_lu_dim(splu) == 3);
    /* A * [1, 2, 3] = [5, 13, 21] */
    double lub_host[3] = {5.0, 13.0, 21.0};
    double lux_host[3] = {0};
    ls_vec_t* lub = NULL;
    ls_vec_t* lux = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, lub_host, 3, &lub));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 3, &lux));
    CHECK_OK(ls_sparse_lu_solve(ctx, splu, LS_NO_TRANS, lub, lux));
    CHECK_OK(ls_vec_to_f64(ctx, lux, lux_host, 3));
    CHECK_NEAR(lux_host[0], 1.0, 1e-10);
    CHECK_NEAR(lux_host[1], 2.0, 1e-10);
    CHECK_NEAR(lux_host[2], 3.0, 1e-10);
    /* Transpose solve: A^T * [1, 1, 1] = [5, 8, 6] */
    double lubt_host[3] = {5.0, 8.0, 6.0};
    CHECK_OK(ls_vec_write_f64(ctx, lub, lubt_host, 3));
    CHECK_OK(ls_sparse_lu_solve(ctx, splu, LS_TRANS, lub, lux));
    CHECK_OK(ls_vec_to_f64(ctx, lux, lux_host, 3));
    CHECK_NEAR(lux_host[0], 1.0, 1e-10);
    CHECK_NEAR(lux_host[1], 1.0, 1e-10);
    CHECK_NEAR(lux_host[2], 1.0, 1e-10);
    ls_sparse_lu_destroy(splu);
    ls_csr_destroy(lum);
    ls_vec_destroy(lub);
    ls_vec_destroy(lux);

    /* SparseQr on overdetermined 4x2 least-squares system */
    const int32_t qr_rp[5] = {0, 1, 3, 5, 7};
    const int32_t qr_ci[7] = {0,  0, 1,  0, 1,  0, 1};
    const double  qr_v[7]  = {1.0,  1.0, 1.0,  1.0, 2.0,  1.0, 3.0};
    ls_csr_t* qrm = NULL;
    ls_sparse_qr_t* spqr = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, 4, 2, qr_rp, qr_ci, qr_v, 7, &qrm));
    CHECK_OK(ls_sparse_qr_analyze_csr(ctx, qrm, LS_ORDERING_COLAMD, &spqr));
    CHECK_OK(ls_sparse_qr_factorize(ctx, spqr, qrm));
    CHECK_TRUE(ls_sparse_qr_nrows(spqr) == 4 && ls_sparse_qr_ncols(spqr) == 2);
    double qrb_host[4] = {1.0, 3.0, 5.0, 7.0};
    double qrx_host[2] = {0};
    ls_vec_t* qrb = NULL;
    ls_vec_t* qrx = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, qrb_host, 4, &qrb));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 2, &qrx));
    CHECK_OK(ls_sparse_qr_solve_ls(ctx, spqr, qrb, qrx));
    CHECK_OK(ls_vec_to_f64(ctx, qrx, qrx_host, 2));
    CHECK_NEAR(qrx_host[0], 1.0, 1e-10);
    CHECK_NEAR(qrx_host[1], 2.0, 1e-10);
    ls_sparse_qr_destroy(spqr);
    ls_csr_destroy(qrm);
    ls_vec_destroy(qrb);
    ls_vec_destroy(qrx);

    /* Sparse algebra: transpose, geam, spgemm, gram, COO w/ duplicates */
    ls_csr_t* at = NULL;
    ls_csr_t* sum = NULL;
    ls_csr_t* prod = NULL;
    ls_csr_t* gram = NULL;
    CHECK_OK(ls_csr_transpose(ctx, a, &at));
    CHECK_OK(ls_csr_geam(ctx, 1.0, a, 1.0, at, &sum));
    CHECK_OK(ls_csr_spgemm(ctx, a, at, &prod));
    CHECK_OK(ls_csr_gram(ctx, a, &gram));
    CHECK_TRUE(ls_csr_nrows(gram) == 4 && ls_csr_ncols(gram) == 4);
    ls_csr_destroy(at);
    ls_csr_destroy(sum);
    ls_csr_destroy(prod);
    ls_csr_destroy(gram);

    /* COO duplicate summation test */
    const int32_t coo_r[3] = {0, 0, 1};
    const int32_t coo_c[3] = {0, 0, 1};
    const double  coo_v[3] = {1.5, 2.5, 3.0};
    ls_csr_t* coo = NULL;
    CHECK_OK(ls_csr_from_coo_f64(ctx, 2, 2, coo_r, coo_c, coo_v, 3, &coo));
    CHECK_TRUE(ls_csr_nnz(coo) == 2);
    ls_vec_t* diag = NULL;
    double diag_host[2] = {0};
    CHECK_OK(ls_csr_extract_diagonal(ctx, coo, &diag));
    CHECK_OK(ls_vec_to_f64(ctx, diag, diag_host, 2));
    CHECK_NEAR(diag_host[0], 4.0, 1e-12);
    CHECK_NEAR(diag_host[1], 3.0, 1e-12);
    ls_vec_destroy(diag);
    ls_csr_destroy(coo);

    ls_sparse_cholesky_destroy(chol);
    ls_csr_destroy(a);
    ls_vec_destroy(b);
    ls_vec_destroy(x);
}

static void test_iterative_and_callbacks_f64(const ls_context_t* ctx) {
    /* 4x4 SPD tridiagonal */
    const int32_t rp[5] = {0, 2, 5, 8, 10};
    const int32_t ci[10] = {0,1, 0,1,2, 1,2,3, 2,3};
    const double  v[10]  = {4.0,-1.0, -1.0,4.0,-1.0, -1.0,4.0,-1.0, -1.0,4.0};
    double b_host[4] = {2.0, 4.0, 6.0, 13.0}; /* x = [1, 2, 3, 4] */
    double x_host[4] = {0};

    ls_csr_t* a = NULL;
    ls_vec_t* b = NULL;
    ls_vec_t* x = NULL;
    ls_precond_t* jac = NULL;
    ls_precond_t* ic0 = NULL;
    ls_precond_t* ilu0 = NULL;
    ls_precond_t* bj = NULL;
    ls_precond_t* cb_p = NULL;
    ls_solve_report_t rep;

    CHECK_OK(ls_csr_from_host_f64(ctx, 4, 4, rp, ci, v, 10, &a));
    CHECK_OK(ls_vec_from_f64(ctx, b_host, 4, &b));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &x));

    CHECK_OK(ls_precond_jacobi_from_csr(ctx, a, &jac));
    CHECK_OK(ls_precond_ic0_from_csr(ctx, a, &ic0));
    CHECK_OK(ls_precond_ilu0_from_csr(ctx, a, &ilu0));
    CHECK_OK(ls_precond_block_jacobi_from_csr(ctx, a, 2, &bj));
    CHECK_OK(ls_precond_refactorize(ctx, ic0, a));
    CHECK_OK(ls_precond_refactorize(ctx, ilu0, a));
    CHECK_OK(ls_precond_refactorize(ctx, bj, a));

    /* PCG with IC(0) */
    CHECK_OK(ls_pcg_solve(ctx, a, ic0, b, x, NULL, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-8);
    CHECK_NEAR(x_host[3], 4.0, 1e-8);

    /* PCG with matrix-free C callback operator AND C callback preconditioner */
    csr_cb_state_t op_st = { a, 0, 0 };
    precond_cb_state_t p_st = { jac, 0 };
    CHECK_OK(ls_precond_from_callback(ctx, LS_DTYPE_F64, precond_callback, &p_st, &cb_p));
    double zeros[4] = {0, 0, 0, 0};
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_pcg_solve_callback(ctx, LS_DTYPE_F64, 4, csr_op_callback, &op_st, cb_p, b, x, NULL, &rep));
    CHECK_TRUE(rep.converged != 0 && op_st.calls > 0 && p_st.calls > 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-8);
    CHECK_NEAR(x_host[3], 4.0, 1e-8);

    /* Callback failure propagation check -> LS_ERR_CALLBACK_FAILED */
    op_st.fail_on_call = 1;
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_STATUS(
        ls_pcg_solve_callback(ctx, LS_DTYPE_F64, 4, csr_op_callback, &op_st, NULL, b, x, NULL, &rep),
        LS_ERR_CALLBACK_FAILED
    );
    op_st.fail_on_call = 0;

    /* BiCGSTAB with ILU(0) */
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_bicgstab_solve(ctx, a, ilu0, b, x, NULL, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-8);

    /* GMRES with BlockJacobi */
    ls_gmres_config_t gcfg = ls_gmres_config_default();
    gcfg.restart = 4;
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_gmres_solve(ctx, a, bj, b, x, &gcfg, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[3], 4.0, 1e-8);

    /* MINRES with Jacobi */
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_minres_solve(ctx, a, jac, b, x, NULL, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[2], 3.0, 1e-8);

    /* CGNR via CsrTransposePair + diagonal damping */
    ls_csr_transpose_pair_t* pair = NULL;
    CHECK_OK(ls_csr_transpose_pair_from_csr(ctx, a, &pair));
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_cgnr_solve(ctx, pair, NULL, NULL, b, x, NULL, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-7);
    CHECK_NEAR(x_host[3], 4.0, 1e-7);

    /* CGNR via rectangular C callbacks */
    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_cgnr_solve_callback(
        ctx, LS_DTYPE_F64, 4, 4, csr_op_callback, csr_t_op_callback, &op_st,
        NULL, NULL, b, x, NULL, &rep
    ));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-7);

    ls_csr_transpose_pair_destroy(pair);
    ls_precond_destroy(jac);
    ls_precond_destroy(ic0);
    ls_precond_destroy(ilu0);
    ls_precond_destroy(bj);
    ls_precond_destroy(cb_p);
    ls_csr_destroy(a);
    ls_vec_destroy(b);
    ls_vec_destroy(x);
}

static void test_tier13_interop_f32(const ls_context_t* ctx) {
    /* Zero-copy GPU buffer export view (works on CUDA and WGPU) */
    const float v_host[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ls_vec_t* v = NULL;
    ls_gpu_buf_view_t* view = NULL;
    ls_gpu_buffer_desc_t desc;
    ls_gpu_buffer_desc_t desc2;
    CHECK_OK(ls_vec_from_f32(ctx, v_host, 4, &v));
    CHECK_OK(ls_vec_export_gpu_buf(ctx, v, &view, &desc));
    CHECK_OK(ls_gpu_buf_view_desc(view, &desc2));
    CHECK_TRUE(desc.size_bytes == 4 * sizeof(float));
    CHECK_TRUE(desc.handle == desc2.handle);
    CHECK_TRUE(desc.handle != 0);
    ls_gpu_buf_view_destroy(view);
    ls_vec_destroy(v);
}

static void test_tiers_7_to_13_f64(const ls_context_t* ctx) {
    /* 1. Tier 8/11: AMG + FCG on 4x4 SPD tridiagonal & Dense LDL^T */
    const int32_t rp32[5] = {0, 2, 5, 8, 10};
    const int32_t ci32[10] = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3};
    const double vals[10] = {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0};
    const double b_host[4] = {3.0, 2.0, 2.0, 3.0};
    const double zeros[4] = {0.0, 0.0, 0.0, 0.0};
    double x_host[4] = {0.0, 0.0, 0.0, 0.0};

    ls_csr_t* a32 = NULL;
    ls_vec_t* b = NULL;
    ls_vec_t* x = NULL;
    ls_precond_t* amg = NULL;
    ls_solve_report_t rep;
    CHECK_OK(ls_csr_from_host_f64(ctx, 4, 4, rp32, ci32, vals, 10, &a32));
    CHECK_OK(ls_vec_from_f64(ctx, b_host, 4, &b));
    CHECK_OK(ls_vec_from_f64(ctx, zeros, 4, &x));

    ls_amg_config_t amg_cfg = ls_amg_config_default();
    CHECK_OK(ls_precond_amg(ctx, a32, &amg_cfg, &amg));
    ls_fcg_config_t fcg_cfg = ls_fcg_config_default();
    CHECK_OK(ls_fcg_solve(ctx, a32, amg, b, x, &fcg_cfg, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-7);
    CHECK_NEAR(x_host[3], 1.0, 1e-7);
    ls_precond_destroy(amg);

    /* Dense LDL^T on symmetric indefinite 2x2: [1, 2; 2, 1] (eigs 3, -1) */
    const double sym_indef[4] = {1.0, 2.0, 2.0, 1.0};
    const double bi_host[2] = {5.0, 4.0};
    ls_dense_t* a_indef = NULL;
    ls_dense_ldlt_t* dldlt = NULL;
    ls_vec_t* bi = NULL;
    ls_vec_t* xi = NULL;
    ls_inertia_t iner;
    double xi_host[2] = {0.0, 0.0};
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, sym_indef, &a_indef));
    CHECK_OK(ls_dense_ldlt_factor(ctx, LS_LOWER, a_indef, &dldlt));
    CHECK_OK(ls_dense_ldlt_inertia(dldlt, &iner));
    CHECK_TRUE(iner.positive == 1 && iner.negative == 1 && iner.zero == 0);
    CHECK_OK(ls_vec_from_f64(ctx, bi_host, 2, &bi));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 2, &xi));
    CHECK_OK(ls_dense_ldlt_solve(ctx, dldlt, bi, xi));
    CHECK_OK(ls_vec_to_f64(ctx, xi, xi_host, 2));
    CHECK_NEAR(xi_host[0], 1.0, 1e-10);
    CHECK_NEAR(xi_host[1], 2.0, 1e-10);
    ls_dense_ldlt_destroy(dldlt);
    ls_dense_destroy(a_indef);
    ls_vec_destroy(bi);
    ls_vec_destroy(xi);

    /* 2. Tier 12: Complex Dense LU + Complex Sparse Cholesky + ZPCG */
    const double c_re[4] = {4.0, 0.0, 0.0, 4.0};
    const double c_im[4] = {0.0, 1.0, -1.0, 0.0};
    const double cb_re[2] = {4.0, 4.0};
    const double cb_im[2] = {-1.0, 1.0};
    ls_complex_dense_t* cd = NULL;
    ls_complex_vec_t* cb = NULL;
    ls_complex_vec_t* cx = NULL;
    double cx_re[2] = {0.0, 0.0}, cx_im[2] = {0.0, 0.0};
    CHECK_OK(ls_complex_dense_create_f64(ctx, 2, 2, c_re, c_im, &cd));
    CHECK_OK(ls_complex_vec_create_f64(ctx, cb_re, cb_im, 2, &cb));
    CHECK_OK(ls_zlu_solve(ctx, cd, cb, &cx));
    CHECK_OK(ls_complex_vec_download_f64(ctx, cx, cx_re, cx_im, 2));
    CHECK_NEAR(cx_re[0], 1.0, 1e-10);
    CHECK_NEAR(cx_im[0], 0.0, 1e-10);
    CHECK_NEAR(cx_re[1], 1.0, 1e-10);
    CHECK_NEAR(cx_im[1], 0.0, 1e-10);
    ls_complex_dense_destroy(cd);
    ls_complex_vec_destroy(cx);

    const int32_t crp[3] = {0, 2, 4};
    const int32_t cci[4] = {0, 1, 0, 1};
    const double cval_re[4] = {4.0, 0.0, 0.0, 4.0};
    const double cval_im[4] = {0.0, -1.0, 1.0, 0.0};
    ls_complex_csr_t* ccsr = NULL;
    ls_complex_sparse_cholesky_t* cchol = NULL;
    ls_complex_vec_t* csol = NULL;
    CHECK_OK(ls_complex_csr_create_f64(ctx, 2, 2, crp, cci, cval_re, cval_im, &ccsr));
    CHECK_OK(ls_complex_vec_zeros(ctx, LS_DTYPE_F64, 2, &csol));
    CHECK_OK(ls_complex_sparse_cholesky_analyze_csr(ctx, ccsr, LS_ORDERING_NATURAL, &cchol));
    CHECK_OK(ls_complex_sparse_cholesky_factorize(ctx, cchol, ccsr));
    CHECK_OK(ls_complex_sparse_cholesky_solve(ctx, cchol, cb, csol));
    CHECK_OK(ls_complex_vec_download_f64(ctx, csol, cx_re, cx_im, 2));
    CHECK_NEAR(cx_re[0], 1.0, 1e-10);
    CHECK_NEAR(cx_re[1], 1.0, 1e-10);
    ls_complex_sparse_cholesky_destroy(cchol);
    ls_complex_csr_destroy(ccsr);
    ls_complex_vec_destroy(cb);
    ls_complex_vec_destroy(csol);

    /* 3. Tier 13 Pillar 1: expm, sqrtm, polar, expmv */
    const double diag_spd[4] = {4.0, 0.0, 0.0, 9.0};
    ls_dense_t* dmat = NULL;
    ls_dense_t* dexp = NULL;
    ls_dense_t* dsqrt = NULL;
    ls_dense_t* dinvsqrt = NULL;
    ls_dense_t* pu = NULL;
    ls_dense_t* ph = NULL;
    double out4[4] = {0.0, 0.0, 0.0, 0.0};
    size_t iters = 0;
    double resid = 0.0, orth_err = 0.0, recon_err = 0.0;
    int conv = 0;

    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, diag_spd, &dmat));
    CHECK_OK(ls_expm(ctx, dmat, &dexp));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, dexp, out4, 4));
    CHECK_NEAR(out4[0], exp(4.0), 1e-9);
    CHECK_NEAR(out4[3], exp(9.0), 1e-6);

    ls_sqrtm_config_t scfg = ls_sqrtm_config_default();
    CHECK_OK(ls_sqrtm(ctx, dmat, &scfg, &dsqrt, &dinvsqrt, &iters, &resid, &conv));
    CHECK_TRUE(conv != 0);
    CHECK_OK(ls_dense_to_col_major_f64(ctx, dsqrt, out4, 4));
    CHECK_NEAR(out4[0], 2.0, 1e-9);
    CHECK_NEAR(out4[3], 3.0, 1e-9);

    ls_polar_config_t pcfg = ls_polar_config_default();
    CHECK_OK(ls_polar(ctx, dmat, &pcfg, &pu, &ph, &iters, &orth_err, &recon_err, &conv));
    CHECK_TRUE(conv != 0);
    CHECK_TRUE(orth_err < 1e-10);
    CHECK_TRUE(recon_err < 1e-10);

    ls_dense_destroy(dmat);
    ls_dense_destroy(dexp);
    ls_dense_destroy(dsqrt);
    ls_dense_destroy(dinvsqrt);
    ls_dense_destroy(pu);
    ls_dense_destroy(ph);

    ls_vec_t* w_exp = NULL;
    ls_expmv_report_t erep;
    ls_expmv_config_t ecfg = ls_expmv_config_default();
    CHECK_OK(ls_expmv_symmetric_csr(ctx, a32, -0.1, b, &ecfg, &w_exp, &erep));
    CHECK_TRUE(erep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, w_exp, x_host, 4));
    CHECK_TRUE(x_host[0] > 0.0 && x_host[0] < 3.0);
    ls_vec_destroy(w_exp);

    /* 4. Tier 13 Pillar 2: CsrMatrix64 (SpMV, SpGEMM, SpTRSV, SparseCholesky64) */
    const int64_t rp64[5] = {0, 2, 5, 8, 10};
    const int64_t ci64[10] = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3};
    ls_csr64_t* a64 = NULL;
    ls_csr64_t* sq64 = NULL;
    ls_sparse_cholesky64_t* chol64 = NULL;
    CHECK_OK(ls_csr64_create_f64(ctx, 4, 4, 10, rp64, ci64, vals, &a64));
    CHECK_TRUE(ls_csr64_nrows(a64) == 4 && ls_csr64_ncols(a64) == 4 && ls_csr64_nnz(a64) == 10);

    CHECK_OK(ls_vec_write_f64(ctx, x, zeros, 4));
    CHECK_OK(ls_csr64_spmv(ctx, LS_NO_TRANS, 1.0, a64, b, 0.0, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 10.0, 1e-10); /* 4*3 - 1*2 = 10 */

    CHECK_OK(ls_csr64_spgemm(ctx, a64, a64, &sq64));
    CHECK_TRUE(ls_csr64_nnz(sq64) > 10);
    ls_csr64_destroy(sq64);

    /* Lower triangular 64-bit SpTRSV */
    const int64_t lrp64[5] = {0, 1, 3, 5, 7};
    const int64_t lci64[7] = {0, 0, 1, 1, 2, 2, 3};
    const double lvals[7] = {2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0};
    ls_csr64_t* l64 = NULL;
    ls_tri_analysis64_t* lan64 = NULL;
    CHECK_OK(ls_csr64_create_f64(ctx, 4, 4, 7, lrp64, lci64, lvals, &l64));
    CHECK_OK(ls_tri_analysis64_create(ctx, l64, LS_LOWER, &lan64));
    CHECK_OK(ls_csr64_sptrsv(ctx, l64, lan64, LS_NON_UNIT, b, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.5, 1e-10);
    ls_tri_analysis64_destroy(lan64);
    ls_csr64_destroy(l64);

    /* SparseCholesky64 solve A64 * x = b -> x = [1, 1, 1, 1] */
    CHECK_OK(ls_sparse_cholesky64_analyze(ctx, a64, LS_ORDERING_AMD, &chol64));
    CHECK_OK(ls_sparse_cholesky64_factorize(ctx, chol64, a64));
    CHECK_OK(ls_sparse_cholesky64_solve(ctx, chol64, b, x));
    CHECK_OK(ls_vec_to_f64(ctx, x, x_host, 4));
    CHECK_NEAR(x_host[0], 1.0, 1e-10);
    CHECK_NEAR(x_host[3], 1.0, 1e-10);
    ls_sparse_cholesky64_destroy(chol64);

    /* 5. Tier 13 Pillar 3: Zero-copy GPU buffer export on CsrMatrix64 */
    ls_gpu_buf_view_t* v64 = NULL;
    ls_gpu_buffer_desc_t d64;
    CHECK_OK(ls_csr64_export_values_gpu_buf(ctx, a64, &v64, &d64));
    CHECK_TRUE(d64.size_bytes == 10 * sizeof(double));
    CHECK_TRUE(d64.handle != 0);
    ls_gpu_buf_view_destroy(v64);

    ls_csr64_destroy(a64);
    ls_csr_destroy(a32);
    ls_vec_destroy(b);
    ls_vec_destroy(x);
}

static void test_tier14_f64(const ls_context_t* ctx) {
    /* 1. Pillar 1: sylvester, dsylvester, lyap, lyap_chol, dlyap */
    /* A = diag(-2, -3) (col-major), B = diag(-1, -4), C = [[1, 2], [3, 4]] */
    const double a_dat[4] = {-2.0, 0.0, 0.0, -3.0};
    const double b_dat[4] = {-1.0, 0.0, 0.0, -4.0};
    const double c_dat[4] = {1.0, 3.0, 2.0, 4.0}; /* col 0: [1,3], col 1: [2,4] */
    ls_dense_t *a = NULL, *b = NULL, *c = NULL, *x = NULL;
    double out4[4] = {0};

    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, a_dat, &a));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, b_dat, &b));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, c_dat, &c));

    /* A X + X B = C => X_ij = C_ij / (a_ii + b_jj) */
    CHECK_OK(ls_sylvester(ctx, a, b, c, &x));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, x, out4, 4));
    CHECK_NEAR(out4[0], 1.0 / -3.0, 1e-10);
    CHECK_NEAR(out4[1], 3.0 / -4.0, 1e-10);
    CHECK_NEAR(out4[2], 2.0 / -6.0, 1e-10);
    CHECK_NEAR(out4[3], 4.0 / -7.0, 1e-10);
    ls_dense_destroy(x);

    /* A_d = diag(0.5, 0.25), B_d = diag(0.4, 0.2): A_d X B_d + X = C */
    const double ad_dat[4] = {0.5, 0.0, 0.0, 0.25};
    const double bd_dat[4] = {0.4, 0.0, 0.0, 0.2};
    ls_dense_t *ad = NULL, *bd = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, ad_dat, &ad));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, bd_dat, &bd));
    CHECK_OK(ls_dsylvester(ctx, ad, bd, c, &x));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, x, out4, 4));
    CHECK_NEAR(out4[0], 1.0 / (0.5 * 0.4 + 1.0), 1e-10);
    CHECK_NEAR(out4[3], 4.0 / (0.25 * 0.2 + 1.0), 1e-10);
    ls_dense_destroy(x);

    /* Continuous Lyapunov: A X + X A^T + Q = 0 with Q = I => X = diag(1/4, 1/6) */
    const double eye2[4] = {1.0, 0.0, 0.0, 1.0};
    ls_dense_t* q = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, eye2, &q));
    CHECK_OK(ls_lyap(ctx, a, q, &x));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, x, out4, 4));
    CHECK_NEAR(out4[0], 0.25, 1e-10);
    CHECK_NEAR(out4[3], 1.0 / 6.0, 1e-10);
    ls_dense_destroy(x);

    /* Hammarling lyap_chol: A (R^T R) + (R^T R) A^T + B B^T = 0 with B = I => R = diag(0.5, 1/sqrt(6)) */
    ls_dense_t* rfac = NULL;
    CHECK_OK(ls_lyap_chol(ctx, a, q, &rfac));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, rfac, out4, 4));
    CHECK_NEAR(out4[0] * out4[0], 0.25, 1e-10);
    CHECK_NEAR(out4[3] * out4[3], 1.0 / 6.0, 1e-10);
    ls_dense_destroy(rfac);

    /* Discrete Lyapunov: A_d X A_d^T - X + Q = 0 => X = diag(1/(1-0.25), 1/(1-0.0625)) */
    CHECK_OK(ls_dlyap(ctx, ad, q, &x));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, x, out4, 4));
    CHECK_NEAR(out4[0], 1.0 / 0.75, 1e-10);
    CHECK_NEAR(out4[3], 1.0 / 0.9375, 1e-10);
    ls_dense_destroy(x);
    ls_dense_destroy(ad);
    ls_dense_destroy(bd);
    ls_dense_destroy(b);
    ls_dense_destroy(c);

    /* 2. Pillar 2: CARE & DARE */
    /* 2x2 double integrator: A = [[0, 1], [0, 0]], B = [[0], [1]], Q = I2, R = [1] */
    const double a_ci[4] = {0.0, 0.0, 1.0, 0.0};
    const double b_ci[2] = {0.0, 1.0};
    const double r_1[1] = {1.0};
    ls_dense_t *ac = NULL, *bc = NULL, *rc = NULL, *xc = NULL, *kc = NULL;
    ls_riccati_config_t rcfg = ls_riccati_config_default();
    ls_riccati_report_t rrep;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, a_ci, &ac));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 1, b_ci, &bc));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 1, 1, r_1, &rc));

    CHECK_OK(ls_care(ctx, ac, bc, q, rc, &rcfg, &xc, &kc, &rrep));
    CHECK_TRUE(rrep.converged != 0);
    CHECK_TRUE(rrep.residual_norm < 1e-10);
    CHECK_OK(ls_dense_to_col_major_f64(ctx, xc, out4, 4));
    CHECK_NEAR(out4[0], sqrt(3.0), 1e-9);
    CHECK_NEAR(out4[1], 1.0, 1e-9);
    CHECK_NEAR(out4[3], sqrt(3.0), 1e-9);
    ls_dense_destroy(xc);
    ls_dense_destroy(kc);

    /* DARE on discrete double integrator A_d = [[1, 1], [0, 1]], B_d = [[0.5], [1]] */
    const double a_di[4] = {1.0, 0.0, 1.0, 1.0};
    const double b_di[2] = {0.5, 1.0};
    ls_dense_t *adi = NULL, *bdi = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, a_di, &adi));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 1, b_di, &bdi));
    CHECK_OK(ls_dare(ctx, adi, bdi, q, rc, &rcfg, &xc, &kc, &rrep));
    CHECK_TRUE(rrep.converged != 0);
    CHECK_TRUE(rrep.residual_norm < 1e-10);
    ls_dense_destroy(xc);
    ls_dense_destroy(kc);
    ls_dense_destroy(adi);
    ls_dense_destroy(bdi);
    ls_dense_destroy(ac);
    ls_dense_destroy(bc);
    ls_dense_destroy(rc);

    /* 3. Pillar 3: logm, zlogm, powm, zpowm, expm_frechet */
    const double spd2[4] = {exp(1.0), 0.0, 0.0, exp(2.0)};
    ls_dense_t *m_spd = NULL, *m_log = NULL, *m_pow = NULL, *m_exp = NULL, *m_fr = NULL;
    ls_logm_config_t lcfg = ls_logm_config_default();
    size_t sqrt_steps = 0, pade_deg = 0;
    uint32_t squarings = 0;

    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, spd2, &m_spd));
    CHECK_OK(ls_logm(ctx, m_spd, &lcfg, &m_log, &sqrt_steps, &pade_deg));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, m_log, out4, 4));
    CHECK_NEAR(out4[0], 1.0, 1e-10);
    CHECK_NEAR(out4[3], 2.0, 1e-10);
    ls_dense_destroy(m_log);

    CHECK_OK(ls_powm(ctx, m_spd, 0.5, &lcfg, &m_pow, &sqrt_steps));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, m_pow, out4, 4));
    CHECK_NEAR(out4[0], exp(0.5), 1e-10);
    CHECK_NEAR(out4[3], exp(1.0), 1e-10);
    ls_dense_destroy(m_pow);

    /* Complex zlogm & zpowm on diag(e^1, e^2) */
    const double z_im0[4] = {0.0, 0.0, 0.0, 0.0};
    double zre_out[4] = {0}, zim_out[4] = {0};
    ls_complex_dense_t *zm = NULL, *zlog = NULL, *zpow = NULL;
    CHECK_OK(ls_complex_dense_create_f64(ctx, 2, 2, spd2, z_im0, &zm));
    CHECK_OK(ls_zlogm(ctx, zm, &lcfg, &zlog, &sqrt_steps, &pade_deg));
    CHECK_OK(ls_complex_dense_download_f64(ctx, zlog, zre_out, zim_out, 4));
    CHECK_NEAR(zre_out[0], 1.0, 1e-10);
    CHECK_NEAR(zre_out[3], 2.0, 1e-10);
    CHECK_NEAR(zim_out[0], 0.0, 1e-10);
    ls_complex_dense_destroy(zlog);

    CHECK_OK(ls_zpowm(ctx, zm, 0.5, &lcfg, &zpow, &sqrt_steps));
    CHECK_OK(ls_complex_dense_download_f64(ctx, zpow, zre_out, zim_out, 4));
    CHECK_NEAR(zre_out[0], exp(0.5), 1e-10);
    CHECK_NEAR(zre_out[3], exp(1.0), 1e-10);
    ls_complex_dense_destroy(zpow);
    ls_complex_dense_destroy(zm);

    /* expm_frechet on diagonal A = diag(1, 2), E = diag(1, 1) => L_exp(A, E) = diag(e, e^2) */
    const double a_fr[4] = {1.0, 0.0, 0.0, 2.0};
    ls_dense_t* af = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 2, 2, a_fr, &af));
    CHECK_OK(ls_expm_frechet(ctx, af, q, &m_exp, &m_fr, &squarings));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, m_fr, out4, 4));
    CHECK_NEAR(out4[0], exp(1.0), 1e-10);
    CHECK_NEAR(out4[3], exp(2.0), 1e-10);
    ls_dense_destroy(af);
    ls_dense_destroy(m_exp);
    ls_dense_destroy(m_fr);
    ls_dense_destroy(m_spd);
    ls_dense_destroy(a);
    ls_dense_destroy(q);

    /* 4. Pillar 4: Sparse low-rank EKSM, LR-ADI, and Sylvester EKSM */
    /* 6x6 negative 1D Laplacian A = tridiag(1, -2, 1) (symmetric negative definite) */
    const int32_t rp[7] = {0, 2, 5, 8, 11, 14, 16};
    const int32_t ci[16] = {
        0, 1,
        0, 1, 2,
        1, 2, 3,
        2, 3, 4,
        3, 4, 5,
        4, 5
    };
    const double av[16] = {
        -2.0,  1.0,
         1.0, -2.0,  1.0,
         1.0, -2.0,  1.0,
         1.0, -2.0,  1.0,
         1.0, -2.0,  1.0,
         1.0, -2.0
    };
    const double rhs_b[6] = {1.0, 0.5, 0.25, 0.1, 0.0, 0.0};
    ls_csr_t* sp_a = NULL;
    ls_dense_t* sp_b = NULL;
    ls_dense_t* z_eksm = NULL;
    ls_dense_t* z_adi = NULL;
    ls_dense_t *za = NULL, *ym = NULL, *zb = NULL;
    ls_low_rank_report_t lrep;

    CHECK_OK(ls_csr_from_host_f64(ctx, 6, 6, rp, ci, av, 16, &sp_a));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 6, 1, rhs_b, &sp_b));

    ls_eksm_config_t ecfg = ls_eksm_config_default();
    ecfg.symmetric_negative_definite = 1;
    ecfg.tol = 1e-10;
    CHECK_OK(ls_lyap_low_rank_eksm(ctx, sp_a, sp_b, &ecfg, &z_eksm, &lrep));
    CHECK_TRUE(lrep.converged != 0);
    CHECK_TRUE(lrep.residual_norm < 1e-9);
    CHECK_TRUE(lrep.rank > 0);
    ls_dense_destroy(z_eksm);

    ls_adi_config_t acfg = ls_adi_config_default();
    acfg.symmetric_negative_definite = 1;
    acfg.tol = 1e-10;
    CHECK_OK(ls_lyap_low_rank_adi(ctx, sp_a, sp_b, NULL, 0, &acfg, &z_adi, &lrep));
    CHECK_TRUE(lrep.converged != 0);
    CHECK_TRUE(lrep.residual_norm < 1e-9);
    CHECK_TRUE(lrep.rank > 0);
    ls_dense_destroy(z_adi);

    CHECK_OK(ls_sylvester_low_rank_eksm(ctx, sp_a, sp_a, sp_b, sp_b, &ecfg, &za, &ym, &zb, &lrep));
    CHECK_TRUE(lrep.converged != 0);
    CHECK_TRUE(lrep.residual_norm < 1e-9);
    ls_dense_destroy(za);
    ls_dense_destroy(ym);
    ls_dense_destroy(zb);
    ls_dense_destroy(sp_b);
    ls_csr_destroy(sp_a);
}

static void test_tier15_f64(const ls_context_t* ctx) {
    /* 1. Pillar 1: SparseVec + SpSM + SDDMM */
    const int32_t sv_idx[2] = {1, 3};
    const double sv_val[2] = {2.0, -3.0};
    const double y_init[4] = {10.0, 4.0, 5.0, 6.0};
    double y_out[4] = {0};
    ls_sparse_vec_t* sv = NULL;
    ls_vec_t* y = NULL;
    double dot = 0.0;

    CHECK_OK(ls_sparse_vec_create_f64(ctx, 4, 2, sv_idx, sv_val, &sv));
    CHECK_OK(ls_vec_from_f64(ctx, y_init, 4, &y));
    CHECK_OK(ls_spvv(ctx, sv, y, &dot));
    CHECK_NEAR(dot, 2.0 * 4.0 + (-3.0) * 6.0, 1e-10); /* 8 - 18 = -10 */
    CHECK_OK(ls_spvec_axpby(ctx, 1.0, sv, 1.0, y));
    CHECK_OK(ls_vec_to_f64(ctx, y, y_out, 4));
    CHECK_NEAR(y_out[1], 6.0, 1e-10);
    CHECK_NEAR(y_out[3], 3.0, 1e-10);
    CHECK_OK(ls_gather_vec(ctx, y, sv));
    CHECK_OK(ls_scatter_vec(ctx, sv, y));
    ls_sparse_vec_destroy(sv);
    ls_vec_destroy(y);

    /* SpSM: Lower triangular 3x3 L * X = B (2 RHS) */
    const int32_t l_rp[4] = {0, 1, 3, 5};
    const int32_t l_ci[5] = {0, 0, 1, 1, 2};
    const double l_val[5] = {2.0, -1.0, 2.0, -1.0, 2.0};
    const double b_mat[6] = {2.0, 1.0, 1.0, 4.0, 2.0, 2.0}; /* col-major 3x2 */
    double x_mat[6] = {0};
    ls_csr_t* l_csr = NULL;
    ls_dense_t *b_d = NULL, *x_d = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, 3, 3, l_rp, l_ci, l_val, 5, &l_csr));
    CHECK_OK(ls_dense_from_col_major_f64(ctx, 3, 2, b_mat, &b_d));
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F64, 3, 2, &x_d));
    CHECK_OK(ls_csr_spsm_op(ctx, l_csr, LS_LOWER, LS_NON_UNIT, LS_NO_TRANS, 1.0, b_d, x_d));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, x_d, x_mat, 6));
    CHECK_NEAR(x_mat[0], 1.0, 1e-10);
    CHECK_NEAR(x_mat[1], 1.0, 1e-10);
    CHECK_NEAR(x_mat[2], 1.0, 1e-10);
    CHECK_NEAR(x_mat[3], 2.0, 1e-10);
    CHECK_NEAR(x_mat[5], 2.0, 1e-10);

    /* SDDMM: C <- (B * B^T) .* spy(L) */
    CHECK_OK(ls_csr_sddmm(ctx, LS_NO_TRANS, LS_TRANS, 1.0, b_d, b_d, 0.0, l_csr));
    ls_dense_destroy(b_d);
    ls_dense_destroy(x_d);
    ls_csr_destroy(l_csr);

    /* 2. Pillar 2: Format Conversions (CSC, COO, Dense, Prune) & Complex Parity */
    const int32_t rp4[5] = {0, 2, 5, 8, 10};
    const int32_t ci4[10] = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3};
    const double val4[10] = {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0};
    const double ones4[4] = {1.0, 1.0, 1.0, 1.0};
    double res4[4] = {0};

    ls_csr_t *a4 = NULL, *a4_rt = NULL, *a4_pruned = NULL;
    ls_csc_t* a4_csc = NULL;
    ls_coo_t* a4_coo = NULL;
    ls_dense_t* a4_dense = NULL;
    ls_vec_t *v_in = NULL, *v_out = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, 4, 4, rp4, ci4, val4, 10, &a4));
    CHECK_OK(ls_vec_from_f64(ctx, ones4, 4, &v_in));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &v_out));

    CHECK_OK(ls_csr_to_csc(ctx, a4, &a4_csc));
    CHECK_OK(ls_csc_spmv(ctx, LS_NO_TRANS, 1.0, a4_csc, v_in, 0.0, v_out));
    CHECK_OK(ls_vec_to_f64(ctx, v_out, res4, 4));
    CHECK_NEAR(res4[0], 3.0, 1e-10);
    CHECK_NEAR(res4[1], 2.0, 1e-10);
    CHECK_OK(ls_csc_to_csr(ctx, a4_csc, &a4_rt));
    ls_csr_destroy(a4_rt);
    ls_csc_destroy(a4_csc);

    CHECK_OK(ls_csr_to_coo(ctx, a4, &a4_coo));
    CHECK_OK(ls_coo_spmv(ctx, 1.0, a4_coo, v_in, 0.0, v_out));
    CHECK_OK(ls_vec_to_f64(ctx, v_out, res4, 4));
    CHECK_NEAR(res4[0], 3.0, 1e-10);
    ls_coo_destroy(a4_coo);

    CHECK_OK(ls_csr_to_dense(ctx, a4, &a4_dense));
    CHECK_OK(ls_dense_to_csr(ctx, a4_dense, 1e-12, &a4_rt));
    CHECK_OK(ls_csr_prune(ctx, a4_rt, 2.0, &a4_pruned));
    CHECK_TRUE(ls_csr_nnz(a4_pruned) == 4);
    ls_dense_destroy(a4_dense);
    ls_csr_destroy(a4_rt);
    ls_csr_destroy(a4_pruned);

    /* Complex transpose, SpGEMM, CSC, BSR, CSR64 */
    const int32_t crp[3] = {0, 2, 4};
    const int32_t cci[4] = {0, 1, 0, 1};
    const double cre[4] = {2.0, 1.0, 0.0, 3.0};
    const double cim[4] = {0.0, 1.0, -1.0, 0.0};
    const double cv_re[2] = {1.0, 1.0};
    const double cv_im[2] = {0.0, 0.0};
    double cout_re[2] = {0}, cout_im[2] = {0};
    ls_complex64_t zone = {1.0, 0.0}, zzero = {0.0, 0.0};

    ls_complex_csr_t *ccsr = NULL, *ccsr_h = NULL, *ccsr_sq = NULL;
    ls_complex_csc_t* ccsc = NULL;
    ls_complex_vec_t *cvx = NULL, *cvy = NULL;
    CHECK_OK(ls_complex_csr_create_f64(ctx, 2, 2, crp, cci, cre, cim, &ccsr));
    CHECK_OK(ls_complex_vec_create_f64(ctx, cv_re, cv_im, 2, &cvx));
    CHECK_OK(ls_complex_vec_zeros(ctx, LS_DTYPE_F64, 2, &cvy));
    CHECK_OK(ls_zcsr_transpose(ctx, ccsr, 1, &ccsr_h));
    CHECK_OK(ls_zcsr_spgemm(ctx, ccsr, ccsr_h, &ccsr_sq));
    CHECK_OK(ls_complex_csc_from_csr(ctx, ccsr, &ccsc));
    CHECK_OK(ls_zcsc_spmv(ctx, LS_COMPLEX_NO_TRANS, zone, ccsc, cvx, zzero, cvy));
    CHECK_OK(ls_complex_vec_download_f64(ctx, cvy, cout_re, cout_im, 2));
    CHECK_NEAR(cout_re[0], 3.0, 1e-10);
    CHECK_NEAR(cout_im[0], 1.0, 1e-10);
    ls_complex_csc_destroy(ccsc);
    ls_complex_csr_destroy(ccsr_sq);
    ls_complex_csr_destroy(ccsr_h);
    ls_complex_csr_destroy(ccsr);

    /* Complex CSR64 */
    const int64_t crp64[3] = {0, 2, 4};
    const int64_t cci64[4] = {0, 1, 0, 1};
    ls_complex_csr64_t* ccsr64 = NULL;
    CHECK_OK(ls_complex_csr64_create_f64(ctx, 2, 2, 4, crp64, cci64, cre, cim, &ccsr64));
    CHECK_OK(ls_zcsr64_spmv(ctx, LS_COMPLEX_NO_TRANS, zone, ccsr64, cvx, zzero, cvy));
    CHECK_OK(ls_complex_vec_download_f64(ctx, cvy, cout_re, cout_im, 2));
    CHECK_NEAR(cout_re[0], 3.0, 1e-10);
    ls_complex_csr64_destroy(ccsr64);

    /* Complex BSR (1x1 block of size 2x2) */
    const int32_t brp[2] = {0, 1};
    const int32_t bci[1] = {0};
    ls_complex_bsr_t* cbsr = NULL;
    CHECK_OK(ls_complex_bsr_create_f64(ctx, 1, 1, 2, brp, bci, cre, cim, &cbsr));
    CHECK_OK(ls_zbsr_spmv(ctx, LS_COMPLEX_NO_TRANS, zone, cbsr, cvx, zzero, cvy));
    ls_complex_bsr_destroy(cbsr);
    ls_complex_vec_destroy(cvx);
    ls_complex_vec_destroy(cvy);

    /* 3. Pillar 3: Banded Tridiagonal (gtsv2_nopivot, gtsv2) & Pentadiagonal (gpsv) */
    const double dl_h[4] = {0.0, -1.0, -1.0, -1.0};
    const double d_h[4]  = {4.0,  4.0,  4.0,  4.0};
    const double du_h[4] = {-1.0, -1.0, -1.0, 0.0};
    const double rhs_t[4] = {3.0, 2.0, 2.0, 3.0};
    ls_vec_t *v_dl = NULL, *v_d = NULL, *v_du = NULL, *v_x = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, dl_h, 4, &v_dl));
    CHECK_OK(ls_vec_from_f64(ctx, d_h, 4, &v_d));
    CHECK_OK(ls_vec_from_f64(ctx, du_h, 4, &v_du));
    CHECK_OK(ls_vec_from_f64(ctx, rhs_t, 4, &v_x));
    CHECK_OK(ls_gtsv2_nopivot(ctx, 4, v_dl, v_d, v_du, v_x));
    CHECK_OK(ls_vec_to_f64(ctx, v_x, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[3], 1.0, 1e-10);

    CHECK_OK(ls_vec_write_f64(ctx, v_x, rhs_t, 4));
    CHECK_OK(ls_gtsv2(ctx, 4, v_dl, v_d, v_du, v_x));
    CHECK_OK(ls_vec_to_f64(ctx, v_x, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[2], 1.0, 1e-10);

    /* Pentadiagonal gpsv_strided_batch (batch=1, m=4, ds=dw=0 => same tridiag) */
    const double z4[4] = {0.0, 0.0, 0.0, 0.0};
    ls_vec_t* v_zero = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, z4, 4, &v_zero));
    CHECK_OK(ls_vec_write_f64(ctx, v_x, rhs_t, 4));
    CHECK_OK(ls_gpsv_strided_batch(ctx, 4, v_zero, v_dl, v_d, v_du, v_zero, v_x, 1, 4));
    CHECK_OK(ls_vec_to_f64(ctx, v_x, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[3], 1.0, 1e-10);
    ls_vec_destroy(v_zero);
    ls_vec_destroy(v_dl);
    ls_vec_destroy(v_d);
    ls_vec_destroy(v_du);
    ls_vec_destroy(v_x);

    /* 4. Pillar 4: cuDSS Diagnostics, LogDet, Shifted Refactor, IR & Takahashi Selected Inv */
    ls_sparse_cholesky_t* chol = NULL;
    ls_memory_estimate_t est;
    ls_logdet_result_t ld;
    ls_ir_config_t ircfg = ls_ir_config_default();
    ls_ir_report_t irrep;
    size_t fnnz = 0;
    ls_vec_t *v_diag = NULL, *v_invdiag = NULL, *v_rhs = NULL;

    CHECK_OK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F64, a4, LS_ORDERING_AMD, &chol));
    CHECK_OK(ls_sparse_cholesky_factorize(ctx, chol, a4));
    CHECK_OK(ls_sparse_cholesky_memory_estimates(ctx, chol, &est));
    CHECK_TRUE(est.factor_bytes > 0);
    CHECK_OK(ls_sparse_cholesky_factor_nnz(ctx, chol, &fnnz));
    CHECK_TRUE(fnnz >= 4);
    CHECK_OK(ls_sparse_cholesky_extract_diag(ctx, chol, &v_diag));
    CHECK_OK(ls_sparse_cholesky_logdet(ctx, chol, &ld));
    /* det(tridiag(-1, 4, -1) 4x4) = 209 */
    CHECK_NEAR(ld.sign, 1.0, 1e-12);
    CHECK_NEAR(exp(ld.log_abs_det), 209.0, 1e-8);
    CHECK_OK(ls_sparse_cholesky_selected_diag_inv(ctx, chol, &v_invdiag));
    CHECK_OK(ls_vec_to_f64(ctx, v_invdiag, res4, 4));
    /* (A^{-1})_00 = 56/209 */
    CHECK_NEAR(res4[0], 56.0 / 209.0, 1e-10);
    CHECK_NEAR(res4[3], 56.0 / 209.0, 1e-10);

    CHECK_OK(ls_vec_from_f64(ctx, rhs_t, 4, &v_rhs));
    CHECK_OK(ls_sparse_cholesky_solve_refined(ctx, chol, a4, v_rhs, v_out, &ircfg, &irrep));
    CHECK_TRUE(irrep.converged != 0);
    CHECK_TRUE(irrep.final_rel_residual < 1e-12);

    /* Shifted refactorization: (A + 1*I) -> diag becomes 5 */
    CHECK_OK(ls_sparse_cholesky_factorize_shifted(ctx, chol, a4, 1.0));
    CHECK_OK(ls_sparse_cholesky_logdet(ctx, chol, &ld));
    CHECK_TRUE(exp(ld.log_abs_det) > 500.0);
    ls_vec_destroy(v_diag);
    ls_vec_destroy(v_invdiag);
    ls_sparse_cholesky_destroy(chol);

    /* 5. Pillar 5: Schur Complement, Batched Direct Cholesky & Hybrid Out-of-Core */
    const size_t schur_idx[2] = {2, 3};
    ls_sparse_schur_t* schur = NULL;
    ls_dense_t* s_dense = NULL;
    ls_vec_t* rhs_s = NULL;
    double s_out[4] = {0};
    CHECK_OK(ls_sparse_schur_analyze(ctx, a4, schur_idx, 2, LS_SCHUR_CHOLESKY, LS_ORDERING_AMD, &schur));
    CHECK_OK(ls_sparse_schur_factorize(ctx, schur, a4));
    CHECK_OK(ls_sparse_schur_complement_dense(ctx, schur, &s_dense));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, s_dense, s_out, 4));
    /* S = [[4 - 4/15, -1], [-1, 4]] */
    CHECK_NEAR(s_out[0], 4.0 - 4.0 / 15.0, 1e-10);
    CHECK_NEAR(s_out[3], 4.0, 1e-10);
    CHECK_OK(ls_sparse_schur_forward_eliminate(ctx, schur, v_rhs, &rhs_s));
    ls_vec_t* x_s = NULL;
    const double xs_exact[2] = {1.0, 1.0};
    CHECK_OK(ls_vec_from_f64(ctx, xs_exact, 2, &x_s));
    CHECK_OK(ls_sparse_schur_back_substitute(ctx, schur, v_rhs, x_s, v_out));
    CHECK_OK(ls_vec_to_f64(ctx, v_out, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[1], 1.0, 1e-10);
    ls_vec_destroy(x_s);
    ls_vec_destroy(rhs_s);
    ls_dense_destroy(s_dense);
    ls_sparse_schur_destroy(schur);

    /* BatchedSparseCholesky (batch = 2) */
    ls_batched_sparse_cholesky_t* bchol = NULL;
    int is_gpu = 0;
    const ls_csr_t* mats[2] = {a4, a4};
    const ls_vec_t* rhss[2] = {v_rhs, v_rhs};
    ls_vec_t* bx0 = NULL;
    ls_vec_t* bx1 = NULL;
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &bx0));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &bx1));
    ls_vec_t* bxs[2] = {bx0, bx1};
    CHECK_OK(ls_batched_sparse_cholesky_analyze_uniform(ctx, a4, 2, LS_ORDERING_AMD, &bchol));
    CHECK_OK(ls_batched_sparse_cholesky_is_gpu_uniform(ctx, bchol, &is_gpu));
    CHECK_TRUE(is_gpu != 0);
    CHECK_OK(ls_batched_sparse_cholesky_factorize_batch(ctx, bchol, mats, 2));
    CHECK_OK(ls_batched_sparse_cholesky_solve_batch(ctx, bchol, rhss, bxs, 2));
    CHECK_OK(ls_vec_to_f64(ctx, bx1, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[3], 1.0, 1e-10);
    ls_vec_destroy(bx0);
    ls_vec_destroy(bx1);
    ls_batched_sparse_cholesky_destroy(bchol);

    /* HybridSparseCholesky (forced hybrid slabs via small device memory limit) */
    ls_hybrid_memory_config_t hcfg = ls_hybrid_memory_config_default();
    hcfg.device_memory_limit_bytes = 64;
    hcfg.enable_hybrid_mode = 1;
    ls_hybrid_sparse_cholesky_t* hchol = NULL;
    ls_hybrid_stats_t hstats;
    CHECK_OK(ls_hybrid_sparse_cholesky_analyze(ctx, a4, LS_ORDERING_AMD, &hcfg, &hchol));
    CHECK_OK(ls_hybrid_sparse_cholesky_factorize(ctx, hchol, a4));
    CHECK_OK(ls_hybrid_sparse_cholesky_solve(ctx, hchol, v_rhs, v_out));
    CHECK_OK(ls_hybrid_sparse_cholesky_stats(ctx, hchol, &hstats));
    CHECK_TRUE(hstats.used_hybrid_mode != 0);
    CHECK_OK(ls_vec_to_f64(ctx, v_out, res4, 4));
    CHECK_NEAR(res4[0], 1.0, 1e-10);
    CHECK_NEAR(res4[3], 1.0, 1e-10);
    ls_hybrid_sparse_cholesky_destroy(hchol);

    ls_vec_destroy(v_rhs);
    ls_vec_destroy(v_in);
    ls_vec_destroy(v_out);
    ls_csr_destroy(a4);
}

static void test_tier16_f64(const ls_context_t* ctx) {
    /* 10x10 2D Dirichlet Poisson SPD matrix (n = 100) */
    const size_t nx = 10;
    const size_t ny = 10;
    const size_t n = nx * ny;
    int32_t row_ptr[101];
    int32_t col_ind[500];
    double vals[500];
    size_t nnz = 0;
    row_ptr[0] = 0;
    for (size_t iy = 0; iy < ny; ++iy) {
        for (size_t ix = 0; ix < nx; ++ix) {
            size_t i = iy * nx + ix;
            if (iy > 0) {
                col_ind[nnz] = (int32_t)((iy - 1) * nx + ix);
                vals[nnz++] = -1.0;
            }
            if (ix > 0) {
                col_ind[nnz] = (int32_t)(iy * nx + (ix - 1));
                vals[nnz++] = -1.0;
            }
            col_ind[nnz] = (int32_t)i;
            vals[nnz++] = 4.0;
            if (ix + 1 < nx) {
                col_ind[nnz] = (int32_t)(iy * nx + (ix + 1));
                vals[nnz++] = -1.0;
            }
            if (iy + 1 < ny) {
                col_ind[nnz] = (int32_t)((iy + 1) * nx + ix);
                vals[nnz++] = -1.0;
            }
            row_ptr[i + 1] = (int32_t)nnz;
        }
    }

    ls_csr_t* a = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, n, n, row_ptr, col_ind, vals, nnz, &a));

    double x_host[100];
    double b_mat_host[300]; /* 100 x 3 col-major */
    for (size_t i = 0; i < n; ++i) {
        x_host[i] = 0.5 + 0.01 * (double)i;
        b_mat_host[i] = x_host[i];
        b_mat_host[n + i] = -0.3 * x_host[i] + 1.0;
        b_mat_host[2 * n + i] = 0.2 * (double)((i % 7) + 1);
    }
    ls_vec_t* x = NULL;
    ls_vec_t* y_ref = NULL;
    ls_vec_t* y_got = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, x_host, n, &x));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &y_ref));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &y_got));
    CHECK_OK(ls_csr_spmv(ctx, LS_NO_TRANS, 1.5, a, x, 0.0, y_ref));

    ls_dense_t* b_mat = NULL;
    ls_dense_t* c_ref = NULL;
    ls_dense_t* c_got = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, n, 3, b_mat_host, &b_mat));
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F64, n, 3, &c_ref));
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F64, n, 3, &c_got));
    CHECK_OK(ls_csr_spmm(ctx, LS_NO_TRANS, 1.0, a, b_mat, 0.0, c_ref));

    double y_ref_h[100], y_got_h[100];
    double c_ref_h[300], c_got_h[300];
    CHECK_OK(ls_vec_to_f64(ctx, y_ref, y_ref_h, n));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, c_ref, c_ref_h, n * 3));

    /* 1. SELL-C-sigma */
    ls_sellcs_config_t scfg = ls_sellcs_config_default();
    scfg.slice_size = 32;
    scfg.sigma = 64;
    ls_sellcs_t* sell = NULL;
    CHECK_OK(ls_csr_to_sellcs(ctx, a, &scfg, &sell));
    size_t sr = 0, sc = 0, snnz = 0;
    double sfill = 0.0;
    CHECK_OK(ls_sellcs_info(ctx, sell, &sr, &sc, &snnz, &sfill));
    CHECK_TRUE(sr == n && sc == n && snnz == nnz && sfill >= 1.0);
    CHECK_OK(ls_sellcs_spmv(ctx, LS_NO_TRANS, 1.5, sell, x, 0.0, y_got));
    CHECK_OK(ls_vec_to_f64(ctx, y_got, y_got_h, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(fabs(y_got_h[i] - y_ref_h[i]) < 1e-11);
    }
    CHECK_OK(ls_sellcs_spmm(ctx, 1.0, sell, b_mat, 0.0, c_got));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, c_got, c_got_h, n * 3));
    for (size_t i = 0; i < n * 3; ++i) {
        CHECK_TRUE(fabs(c_got_h[i] - c_ref_h[i]) < 1e-11);
    }
    ls_csr_t* sell_rt = NULL;
    CHECK_OK(ls_sellcs_to_csr(ctx, sell, &sell_rt));
    CHECK_TRUE(ls_csr_nnz(sell_rt) == nnz);
    ls_csr_destroy(sell_rt);
    ls_sellcs_destroy(sell);

    /* 2. Blocked-ELL */
    ls_blocked_ell_t* bell = NULL;
    CHECK_OK(ls_csr_to_blocked_ell(ctx, a, 8, &bell));
    size_t br = 0, bc = 0, bbs = 0, bell_cols = 0;
    CHECK_OK(ls_blocked_ell_info(ctx, bell, &br, &bc, &bbs, &bell_cols));
    CHECK_TRUE(br == n && bc == n && bbs == 8 && bell_cols >= 8);
    CHECK_OK(ls_blocked_ell_spmv(ctx, LS_NO_TRANS, 1.5, bell, x, 0.0, y_got));
    CHECK_OK(ls_vec_to_f64(ctx, y_got, y_got_h, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(fabs(y_got_h[i] - y_ref_h[i]) < 1e-11);
    }
    CHECK_OK(ls_blocked_ell_spmm(ctx, 1.0, bell, b_mat, 0.0, c_got));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, c_got, c_got_h, n * 3));
    for (size_t i = 0; i < n * 3; ++i) {
        CHECK_TRUE(fabs(c_got_h[i] - c_ref_h[i]) < 1e-11);
    }
    ls_csr_t* bell_rt = NULL;
    CHECK_OK(ls_blocked_ell_to_csr(ctx, bell, &bell_rt));
    CHECK_TRUE(ls_csr_nnz(bell_rt) >= nnz);
    ls_csr_destroy(bell_rt);
    ls_blocked_ell_destroy(bell);

    /* 3. Multilevel k-way partitioning + Additive Schwarz preconditioner */
    size_t part[100];
    CHECK_OK(ls_k_way_partition_csr(n, row_ptr, col_ind, 4, part));
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(part[i] < 4);
    }

    ls_vec_t* rhs = NULL;
    ls_vec_t* sol = NULL;
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &rhs));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &sol));
    CHECK_OK(ls_csr_spmv(ctx, LS_NO_TRANS, 1.0, a, x, 0.0, rhs));

    ls_schwarz_config_t sw_cfg = ls_schwarz_config_default();
    sw_cfg.num_subdomains = 4;
    sw_cfg.overlap = 1;
    sw_cfg.variant = LS_SCHWARZ_SCALED_ADDITIVE;
    sw_cfg.local_solver = LS_LOCAL_SOLVER_CHOLESKY;
    sw_cfg.coarse_space = LS_COARSE_NICOLAIDES;

    ls_precond_t* sw_prec = NULL;
    CHECK_OK(ls_precond_schwarz(ctx, a, &sw_cfg, &sw_prec));
    ls_iterative_config_t icfg = ls_iterative_config_default();
    icfg.rtol = 1e-9;
    icfg.max_iters = 200;
    ls_solve_report_t rep;
    CHECK_OK(ls_pcg_solve(ctx, a, sw_prec, rhs, sol, &icfg, &rep));
    CHECK_TRUE(rep.converged != 0);
    double sol_h[100];
    CHECK_OK(ls_vec_to_f64(ctx, sol, sol_h, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(fabs(sol_h[i] - x_host[i]) < 1e-6);
    }
    ls_precond_destroy(sw_prec);

    /* RAS + Spectral coarse with GMRES */
    sw_cfg.variant = LS_SCHWARZ_RESTRICTED;
    sw_cfg.coarse_space = LS_COARSE_SPECTRAL;
    sw_cfg.coarse_modes_per_subdomain = 2;
    CHECK_OK(ls_precond_schwarz(ctx, a, &sw_cfg, &sw_prec));
    ls_vec_destroy(sol);
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &sol));
    ls_gmres_config_t gcfg = ls_gmres_config_default();
    gcfg.rtol = 1e-9;
    gcfg.max_iters = 200;
    CHECK_OK(ls_gmres_solve(ctx, a, sw_prec, rhs, sol, &gcfg, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, sol, sol_h, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(fabs(sol_h[i] - x_host[i]) < 1e-6);
    }
    ls_precond_destroy(sw_prec);

    ls_vec_destroy(sol);
    ls_vec_destroy(rhs);
    ls_dense_destroy(c_got);
    ls_dense_destroy(c_ref);
    ls_dense_destroy(b_mat);
    ls_vec_destroy(y_got);
    ls_vec_destroy(y_ref);
    ls_vec_destroy(x);
    ls_csr_destroy(a);
}

/* ---- Tier 17 C99 Callback Helpers ---- */

static ls_status_t rosenbrock_res_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           r,
    void*               user_data
) {
    (void)user_data;
    double xh[2] = {0.0, 0.0};
    double rh[2] = {0.0, 0.0};
    ls_status_t st = ls_vec_to_f64(ctx, x, xh, 2);
    if (st != LS_OK) return st;
    rh[0] = 1.0 - xh[0];
    rh[1] = 10.0 * (xh[1] - xh[0] * xh[0]);
    return ls_vec_write_f64(ctx, r, rh, 2);
}

static ls_status_t rosenbrock_dense_jac_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_dense_t**        out_jac,
    void*               user_data
) {
    (void)user_data;
    double xh[2] = {0.0, 0.0};
    ls_status_t st = ls_vec_to_f64(ctx, x, xh, 2);
    if (st != LS_OK) return st;
    /* Column-major 2x2: J = [[-1, 0], [-20*x0, 10]] */
    double col_major[4] = {-1.0, -20.0 * xh[0], 0.0, 10.0};
    return ls_dense_from_col_major_f64(ctx, 2, 2, col_major, out_jac);
}

static ls_status_t rosenbrock_csr_jac_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_csr_t**          out_jac,
    void*               user_data
) {
    (void)user_data;
    double xh[2] = {0.0, 0.0};
    ls_status_t st = ls_vec_to_f64(ctx, x, xh, 2);
    if (st != LS_OK) return st;
    const int32_t rp[3] = {0, 1, 3};
    const int32_t ci[3] = {0, 0, 1};
    double vals[3] = {-1.0, -20.0 * xh[0], 10.0};
    return ls_csr_from_host_f64(ctx, 2, 2, rp, ci, vals, 3, out_jac);
}

/* Nonlinear root system: F(x0, x1) = [x0^2 + x1 - 3, x0 + x1^2 - 5] => root (1, 2) */
static ls_status_t jfnk_sys_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           f,
    void*               user_data
) {
    (void)user_data;
    double xh[2] = {0.0, 0.0};
    double fh[2] = {0.0, 0.0};
    ls_status_t st = ls_vec_to_f64(ctx, x, xh, 2);
    if (st != LS_OK) return st;
    fh[0] = xh[0] * xh[0] + xh[1] - 3.0;
    fh[1] = xh[0] + xh[1] * xh[1] - 5.0;
    return ls_vec_write_f64(ctx, f, fh, 2);
}

/* Contractive fixed-point map: g(x) = [0.6*x0 + 0.1*x1 + 0.5, 0.1*x0 + 0.7*x1 + 0.4] */
static ls_status_t anderson_g_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           gx,
    void*               user_data
) {
    (void)user_data;
    double xh[2] = {0.0, 0.0};
    double gh[2] = {0.0, 0.0};
    ls_status_t st = ls_vec_to_f64(ctx, x, xh, 2);
    if (st != LS_OK) return st;
    gh[0] = 0.6 * xh[0] + 0.1 * xh[1] + 0.5;
    gh[1] = 0.1 * xh[0] + 0.7 * xh[1] + 0.4;
    return ls_vec_write_f64(ctx, gx, gh, 2);
}

static void test_tier17_f64(const ls_context_t* ctx) {
    /* 1. Robust loss kernel */
    const double r_in[4] = {0.5, 0.0, 3.0, 0.0};
    ls_vec_t* v_r = NULL;
    ls_vec_t* v_w = NULL;
    double cost = 0.0;
    double wh[4] = {0.0};
    CHECK_OK(ls_vec_from_f64(ctx, r_in, 4, &v_r));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 4, &v_w));
    CHECK_OK(ls_eval_robust_loss_and_weights(ctx, v_r, 2, LS_LOSS_CAUCHY, 1.0, v_w, &cost));
    CHECK_OK(ls_vec_to_f64(ctx, v_w, wh, 4));
    CHECK_NEAR(cost, 0.5 * (log(1.25) + log(10.0)), 1e-10);
    CHECK_NEAR(wh[0], 1.0 / sqrt(1.25), 1e-10);
    CHECK_NEAR(wh[2], 1.0 / sqrt(10.0), 1e-10);
    ls_vec_destroy(v_w);
    ls_vec_destroy(v_r);

    /* 2. NLLS: Rosenbrock with dense LM and sparse CSR Dogleg */
    const double x0_rb[2] = {-1.2, 1.0};
    double x_out[2] = {0.0};
    ls_vec_t* v_x = NULL;
    ls_lm_config_t lm_cfg = ls_lm_config_default();
    lm_cfg.grad_tol = 1e-11;
    lm_cfg.step_tol = 1e-11;
    lm_cfg.cost_tol = 1e-12;
    ls_nlls_report_t nlls_rep;
    CHECK_OK(ls_vec_from_f64(ctx, x0_rb, 2, &v_x));
    CHECK_OK(ls_nlls_lm_solve_dense(
        ctx, 2, 2, 1, rosenbrock_res_cb, rosenbrock_dense_jac_cb, NULL, v_x, &lm_cfg, &nlls_rep
    ));
    CHECK_TRUE(nlls_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, v_x, x_out, 2));
    CHECK_NEAR(x_out[0], 1.0, 1e-7);
    CHECK_NEAR(x_out[1], 1.0, 1e-7);

    ls_dogleg_config_t dl_cfg = ls_dogleg_config_default();
    dl_cfg.grad_tol = 1e-11;
    dl_cfg.step_tol = 1e-11;
    dl_cfg.cost_tol = 1e-12;
    CHECK_OK(ls_vec_write_f64(ctx, v_x, x0_rb, 2));
    CHECK_OK(ls_nlls_dogleg_solve_csr(
        ctx, 2, 2, 1, rosenbrock_res_cb, rosenbrock_csr_jac_cb, NULL, v_x, &dl_cfg, &nlls_rep
    ));
    CHECK_TRUE(nlls_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, v_x, x_out, 2));
    CHECK_NEAR(x_out[0], 1.0, 1e-7);
    CHECK_NEAR(x_out[1], 1.0, 1e-7);

    /* 3. JFNK nonlinear root-finding */
    const double x0_jf[2] = {0.5, 1.5};
    ls_jfnk_config_t jf_cfg = ls_jfnk_config_default();
    jf_cfg.atol = 1e-11;
    jf_cfg.rtol = 1e-11;
    ls_jfnk_report_t jf_rep;
    CHECK_OK(ls_vec_write_f64(ctx, v_x, x0_jf, 2));
    CHECK_OK(ls_jfnk_solve(ctx, 2, jfnk_sys_cb, NULL, NULL, NULL, v_x, &jf_cfg, &jf_rep));
    CHECK_TRUE(jf_rep.converged != 0);
    CHECK_OK(ls_vec_to_f64(ctx, v_x, x_out, 2));
    CHECK_NEAR(x_out[0], 1.0, 1e-8);
    CHECK_NEAR(x_out[1], 2.0, 1e-8);

    /* 4. GPU Anderson Acceleration */
    ls_anderson_config_t aa_cfg = ls_anderson_config_default();
    aa_cfg.history = 5;
    aa_cfg.atol = 1e-11;
    aa_cfg.rtol = 1e-11;
    ls_anderson_t* aa = NULL;
    ls_anderson_report_t aa_rep;
    size_t depth = 0;
    CHECK_OK(ls_anderson_create(ctx, LS_DTYPE_F64, 2, &aa_cfg, &aa));
    const double x0_aa[2] = {0.0, 0.0};
    CHECK_OK(ls_vec_write_f64(ctx, v_x, x0_aa, 2));
    CHECK_OK(ls_anderson_solve(ctx, aa, anderson_g_cb, NULL, v_x, &aa_rep));
    CHECK_TRUE(aa_rep.converged != 0);
    CHECK_OK(ls_anderson_depth(aa, &depth));
    CHECK_OK(ls_anderson_reset(aa));
    CHECK_OK(ls_anderson_depth(aa, &depth));
    CHECK_TRUE(depth == 0);
    CHECK_OK(ls_vec_to_f64(ctx, v_x, x_out, 2));
    /* Solution of (I - M) x = c: 0.4 x0 - 0.1 x1 = 0.5, -0.1 x0 + 0.3 x1 = 0.4 => x = (19/11, 21/11) */
    CHECK_NEAR(x_out[0], 19.0 / 11.0, 1e-8);
    CHECK_NEAR(x_out[1], 21.0 / 11.0, 1e-8);
    ls_anderson_destroy(aa);
    ls_vec_destroy(v_x);

    /* 5. GPU ADMM QP (classic OSQP 2-var benchmark + polish + warm-start + update_q) */
    const int32_t p_rp[3] = {0, 2, 4};
    const int32_t p_ci[4] = {0, 1, 0, 1};
    const double p_vals[4] = {4.0, 1.0, 1.0, 2.0};
    const double q_vals[2] = {1.0, 1.0};
    const int32_t a_rp[4] = {0, 2, 3, 4};
    const int32_t a_ci[4] = {0, 1, 0, 1};
    const double a_vals[4] = {1.0, 1.0, 1.0, 1.0};
    const double l_vals[3] = {1.0, 0.0, 0.0};
    const double u_vals[3] = {1.0, 0.7, 0.7};

    ls_csr_t *p_mat = NULL, *a_mat = NULL;
    ls_vec_t *v_q = NULL, *v_l = NULL, *v_u = NULL;
    ls_vec_t *sol_x = NULL, *sol_z = NULL, *sol_y = NULL;
    ls_admm_qp_t* qp = NULL;
    ls_admm_qp_config_t qp_cfg = ls_admm_qp_config_default();
    qp_cfg.eps_abs = 1e-7;
    qp_cfg.eps_rel = 1e-7;
    qp_cfg.polish = 1;
    ls_admm_qp_report_t qp_rep;

    CHECK_OK(ls_csr_from_host_f64(ctx, 2, 2, p_rp, p_ci, p_vals, 4, &p_mat));
    CHECK_OK(ls_csr_from_host_f64(ctx, 3, 2, a_rp, a_ci, a_vals, 4, &a_mat));
    CHECK_OK(ls_vec_from_f64(ctx, q_vals, 2, &v_q));
    CHECK_OK(ls_vec_from_f64(ctx, l_vals, 3, &v_l));
    CHECK_OK(ls_vec_from_f64(ctx, u_vals, 3, &v_u));

    CHECK_OK(ls_admm_qp_setup(ctx, p_mat, v_q, a_mat, v_l, v_u, &qp_cfg, &qp));
    CHECK_OK(ls_admm_qp_solve(ctx, qp, &sol_x, &sol_z, &sol_y, &qp_rep));
    CHECK_TRUE(qp_rep.status == LS_QP_SOLVED);
    CHECK_OK(ls_vec_to_f64(ctx, sol_x, x_out, 2));
    CHECK_NEAR(x_out[0], 0.3, 1e-6);
    CHECK_NEAR(x_out[1], 0.7, 1e-6);

    /* Warm start + zero-refactorization update_q */
    const double q2_vals[2] = {1.05, 0.95};
    ls_vec_t* v_q2 = NULL;
    ls_vec_t* sol_x2 = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, q2_vals, 2, &v_q2));
    CHECK_OK(ls_admm_qp_update_q(ctx, qp, v_q2));
    CHECK_OK(ls_admm_qp_warm_start(ctx, qp, sol_x, sol_y));
    CHECK_OK(ls_admm_qp_solve(ctx, qp, &sol_x2, NULL, NULL, &qp_rep));
    CHECK_TRUE(qp_rep.status == LS_QP_SOLVED);

    ls_vec_destroy(sol_x2);
    ls_vec_destroy(v_q2);
    ls_vec_destroy(sol_x);
    ls_vec_destroy(sol_z);
    ls_vec_destroy(sol_y);
    ls_admm_qp_destroy(qp);
    ls_vec_destroy(v_u);
    ls_vec_destroy(v_l);
    ls_vec_destroy(v_q);
    ls_csr_destroy(a_mat);
    ls_csr_destroy(p_mat);
}

static ls_status_t nystrom_diag_cb(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
) {
    const double* diag = (const double*)user_data;
    double hx[32], hy[32];
    ls_status_t st = ls_vec_to_f64(ctx, x, hx, 32);
    if (st != LS_OK) return st;
    for (int i = 0; i < 32; ++i) {
        hy[i] = diag[i] * hx[i];
    }
    return ls_vec_write_f64(ctx, y, hy, 32);
}

static void test_nystrom_f64(ls_context_t* ctx) {
    /* 1. Dense RBF kernel matrix (n = 64) */
    const size_t n = 64;
    double k_host[64 * 64];
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = 0; r < n; ++r) {
            double d = ((double)r - (double)c) / (double)n;
            k_host[r + c * n] = exp(-d * d / (2.0 * 0.15 * 0.15));
        }
    }
    ls_dense_t* k_mat = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, n, n, k_host, &k_mat));

    /* Test Gaussian and SRHT nystrom_approx_dense */
    ls_nystrom_config_t cfg = ls_nystrom_config_default(16);
    cfg.oversampling = 4;
    ls_vec_t* evals = NULL;
    ls_dense_t* evecs = NULL;
    double tail = -1.0, shift_used = -1.0;
    CHECK_OK(ls_nystrom_approx_dense(ctx, k_mat, &cfg, &evals, &evecs, &tail, &shift_used));
    double ev_host[16];
    CHECK_OK(ls_vec_to_f64(ctx, evals, ev_host, 16));
    CHECK_TRUE(ev_host[0] > 10.0);
    CHECK_TRUE(ev_host[0] >= ev_host[15] && ev_host[15] >= 0.0);
    CHECK_TRUE(tail >= 0.0 && shift_used > 0.0);
    ls_vec_destroy(evals);
    ls_dense_destroy(evecs);

    cfg.sketch = LS_NYSTROM_SRHT;
    CHECK_OK(ls_nystrom_approx_dense(ctx, k_mat, &cfg, &evals, &evecs, &tail, &shift_used));
    double ev_srht[16];
    CHECK_OK(ls_vec_to_f64(ctx, evals, ev_srht, 16));
    CHECK_NEAR(ev_srht[0], ev_host[0], 1e-4 * ev_host[0]);
    ls_vec_destroy(evals);
    ls_dense_destroy(evecs);

    /* 2. Nystrom-PCG solve on (K + mu * I) x = b */
    const double mu = 1e-5;
    double x_true[64], b_host[64], x_got[64];
    for (size_t i = 0; i < n; ++i) {
        x_true[i] = cos((double)i * 0.21);
    }
    for (size_t r = 0; r < n; ++r) {
        double acc = mu * x_true[r];
        for (size_t c = 0; c < n; ++c) {
            acc += k_host[r + c * n] * x_true[c];
        }
        b_host[r] = acc;
    }
    ls_vec_t* b_vec = NULL;
    ls_vec_t* x_vec = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, b_host, n, &b_vec));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &x_vec));

    ls_nystrom_config_t pcfg = ls_nystrom_config_default(20);
    ls_iterative_config_t icfg = ls_iterative_config_default();
    icfg.rtol = 1e-10;
    icfg.max_iters = 200;
    ls_solve_report_t rep;
    CHECK_OK(ls_nystrom_pcg_solve_dense(ctx, k_mat, mu, b_vec, x_vec, &pcfg, &icfg, &rep));
    CHECK_TRUE(rep.converged == 1);
    CHECK_TRUE(rep.iterations <= 20);
    CHECK_OK(ls_vec_to_f64(ctx, x_vec, x_got, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(x_got[i], x_true[i], 1e-6);
    }

    /* 3. Preconditioner handle + update_regularization */
    ls_precond_t* pre = NULL;
    CHECK_OK(ls_precond_nystrom_from_dense(ctx, k_mat, 1e-3, &pcfg, &pre));
    CHECK_OK(ls_precond_nystrom_update_regularization(ctx, pre, 1e-5));
    ls_precond_destroy(pre);

    /* 4. Matrix-free callback Nystrom approximation */
    double diag[32];
    for (int i = 0; i < 32; ++i) {
        diag[i] = 100.0 / (double)(i + 1);
    }
    ls_nystrom_config_t cb_cfg = ls_nystrom_config_default(8);
    cb_cfg.oversampling = 4;
    CHECK_OK(ls_nystrom_approx_op(ctx, LS_DTYPE_F64, 32, nystrom_diag_cb, diag, &cb_cfg, &evals, &evecs, NULL, NULL));
    double cb_ev[8];
    CHECK_OK(ls_vec_to_f64(ctx, evals, cb_ev, 8));
    CHECK_TRUE(cb_ev[0] > 80.0 && cb_ev[0] <= 100.1);
    ls_vec_destroy(evals);
    ls_dense_destroy(evecs);

    ls_vec_destroy(x_vec);
    ls_vec_destroy(b_vec);
    ls_dense_destroy(k_mat);
}

static void test_tensor_f64(const ls_context_t* ctx) {
    /* 1. Build a rank-2 3D Kruskal tensor of shape [8, 7, 6] in column-major order. */
    const size_t shape[3] = {8, 7, 6};
    const size_t numel = 8 * 7 * 6;
    double a0[8 * 2], a1[7 * 2], a2[6 * 2];
    for (size_t r = 0; r < 2; ++r) {
        for (size_t i = 0; i < 8; ++i) a0[i + r * 8] = sin(0.3 * (double)(i + 1) + (double)r);
        for (size_t j = 0; j < 7; ++j) a1[j + r * 7] = cos(0.4 * (double)(j + 1) - 0.5 * (double)r);
        for (size_t k = 0; k < 6; ++k) a2[k + r * 6] = sin(0.5 * (double)(k + 1) + 1.2 * (double)r);
    }
    double data[8 * 7 * 6];
    for (size_t k = 0; k < 6; ++k) {
        for (size_t j = 0; j < 7; ++j) {
            for (size_t i = 0; i < 8; ++i) {
                double val = 0.0;
                for (size_t r = 0; r < 2; ++r) {
                    val += (1.0 + (double)r) * a0[i + r * 8] * a1[j + r * 7] * a2[k + r * 6];
                }
                data[i + j * 8 + k * 56] = val;
            }
        }
    }

    ls_tensor_t* x = NULL;
    CHECK_OK(ls_tensor_from_f64(ctx, shape, 3, data, numel, &x));
    size_t ndim = 0, got_numel = 0, got_shape[3] = {0, 0, 0};
    CHECK_OK(ls_tensor_ndim(x, &ndim));
    CHECK_TRUE(ndim == 3);
    CHECK_OK(ls_tensor_numel(x, &got_numel));
    CHECK_TRUE(got_numel == numel);
    CHECK_OK(ls_tensor_shape(x, got_shape, 3));
    CHECK_TRUE(got_shape[0] == 8 && got_shape[1] == 7 && got_shape[2] == 6);

    /* Unfold + fold round-trip on mode 1 */
    ls_dense_t* x1 = NULL;
    ls_tensor_t* x_fold = NULL;
    CHECK_OK(ls_tensor_unfold(ctx, x, 1, &x1));
    CHECK_OK(ls_tensor_fold(ctx, x1, 1, shape, 3, &x_fold));
    double err = 1.0;
    CHECK_OK(ls_tensor_relative_error(ctx, x, x_fold, &err));
    CHECK_TRUE(err < 1e-12);
    ls_tensor_destroy(x_fold);
    ls_dense_destroy(x1);

    /* 2. ST-HOSVD and HOOI */
    const size_t tucker_ranks[3] = {2, 2, 2};
    ls_tucker_t* tucker = NULL;
    CHECK_OK(ls_hosvd(ctx, x, tucker_ranks, 3, NULL, &tucker));
    ls_tensor_t* t_rec = NULL;
    CHECK_OK(ls_tucker_reconstruct(ctx, tucker, &t_rec));
    CHECK_OK(ls_tensor_relative_error(ctx, x, t_rec, &err));
    CHECK_TRUE(err < 1e-10);
    size_t out_ranks[3] = {0, 0, 0};
    CHECK_OK(ls_tucker_ranks(tucker, out_ranks, 3));
    CHECK_TRUE(out_ranks[0] == 2 && out_ranks[1] == 2 && out_ranks[2] == 2);
    double comp_ratio = 0.0;
    CHECK_OK(ls_tucker_info(tucker, NULL, NULL, &comp_ratio));
    CHECK_TRUE(comp_ratio > 5.0);
    ls_tensor_t* t_core = NULL;
    ls_dense_t* t_f0 = NULL;
    CHECK_OK(ls_tucker_core(ctx, tucker, &t_core));
    CHECK_OK(ls_tucker_factor(ctx, tucker, 0, &t_f0));
    ls_tensor_destroy(t_core);
    ls_dense_destroy(t_f0);
    ls_tensor_destroy(t_rec);
    ls_tucker_destroy(tucker);

    ls_tucker_config_t tcfg = ls_tucker_config_default();
    tcfg.max_iters = 20;
    CHECK_OK(ls_tucker_hooi(ctx, x, tucker_ranks, 3, &tcfg, &tucker));
    CHECK_OK(ls_tucker_reconstruct(ctx, tucker, &t_rec));
    CHECK_OK(ls_tensor_relative_error(ctx, x, t_rec, &err));
    CHECK_TRUE(err < 1e-10);
    ls_tensor_destroy(t_rec);
    ls_tucker_destroy(tucker);

    /* 3. CP-ALS */
    ls_cp_config_t ccfg = ls_cp_config_default(2);
    ccfg.max_iters = 150;
    ccfg.tol = 1e-9;
    ls_cp_t* cp = NULL;
    CHECK_OK(ls_cp_als(ctx, x, &ccfg, &cp));
    size_t cp_rank = 0;
    double cp_fit = 0.0;
    CHECK_OK(ls_cp_info(cp, &cp_rank, NULL, NULL, &cp_fit));
    CHECK_TRUE(cp_rank == 2);
    CHECK_TRUE(cp_fit > 0.9999);
    ls_tensor_t* cp_rec = NULL;
    CHECK_OK(ls_cp_reconstruct(ctx, cp, &cp_rec));
    CHECK_OK(ls_tensor_relative_error(ctx, x, cp_rec, &err));
    CHECK_TRUE(err < 1e-6);
    ls_vec_t* cp_w = NULL;
    ls_dense_t* cp_f0 = NULL;
    CHECK_OK(ls_cp_weights(ctx, cp, &cp_w));
    CHECK_OK(ls_cp_factor(ctx, cp, 0, &cp_f0));
    ls_vec_destroy(cp_w);
    ls_dense_destroy(cp_f0);
    ls_tensor_destroy(cp_rec);
    ls_cp_destroy(cp);

    /* 4. TT-SVD & TT-Rounding */
    ls_tt_config_t ttcfg = ls_tt_config_default(1e-10);
    ls_tt_t* tt = NULL;
    CHECK_OK(ls_tt_svd(ctx, x, &ttcfg, &tt));
    size_t tt_ranks[4] = {0, 0, 0, 0};
    CHECK_OK(ls_tt_ranks(tt, tt_ranks, 4));
    CHECK_TRUE(tt_ranks[0] == 1 && tt_ranks[1] <= 2 && tt_ranks[2] <= 2 && tt_ranks[3] == 1);
    double dense_nrm = 0.0, tt_nrm = 0.0, tt_self_dot = 0.0;
    CHECK_OK(ls_tensor_frobenius_norm(ctx, x, &dense_nrm));
    CHECK_OK(ls_tt_frobenius_norm(ctx, tt, &tt_nrm));
    CHECK_OK(ls_tt_dot(ctx, tt, tt, &tt_self_dot));
    CHECK_NEAR(tt_nrm, dense_nrm, 1e-10);
    CHECK_NEAR(tt_self_dot, dense_nrm * dense_nrm, 1e-9);

    ls_tt_t* tt_r = NULL;
    CHECK_OK(ls_tt_round(ctx, tt, &ttcfg, &tt_r));
    ls_tensor_t* tt_rec = NULL;
    CHECK_OK(ls_tt_reconstruct(ctx, tt_r, &tt_rec));
    CHECK_OK(ls_tensor_relative_error(ctx, x, tt_rec, &err));
    CHECK_TRUE(err < 1e-10);

    ls_tensor_t* tt_c0 = NULL;
    CHECK_OK(ls_tt_core(ctx, tt_r, 0, &tt_c0));
    ls_tensor_destroy(tt_c0);
    ls_tensor_destroy(tt_rec);
    ls_tt_destroy(tt_r);
    ls_tt_destroy(tt);
    ls_tensor_destroy(x);
}

static void test_id_and_cur_f64(const ls_context_t* ctx) {
    /* Build exact rank-3 12x9 column-major matrix A = P * Q^T */
    const size_t m = 12, n = 9, r = 3;
    double a_host[12 * 9];
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row < m; ++row) {
            double acc = 0.0;
            for (size_t k = 0; k < r; ++k) {
                double p = 1.0 + 0.3 * (double)((row + 1) * (k + 1)) + sin((double)(row + 3 * k));
                double q = 0.8 + 0.2 * (double)((col + 1) * (k + 2)) + cos((double)(col + 5 * k));
                acc += p * q;
            }
            a_host[row + col * m] = acc;
        }
    }

    ls_dense_t* a = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, m, n, a_host, &a));

    /* 1. Direct Column ID */
    ls_id_config_t id_cfg = ls_id_config_default(r);
    id_cfg.side = LS_ID_COLUMN;
    id_cfg.method = LS_ID_DIRECT;
    ls_id_t* id_col = NULL;
    CHECK_OK(ls_interpolative_decomp(ctx, a, &id_cfg, &id_col));

    ls_id_side_t side = -1;
    size_t id_m = 0, id_n = 0, id_rank = 0, id_num_rank = 0;
    CHECK_OK(ls_id_info(id_col, &side, &id_m, &id_n, &id_rank, &id_num_rank));
    CHECK_TRUE(side == LS_ID_COLUMN && id_m == m && id_n == n && id_rank == r && id_num_rank == r);

    size_t col_idx[3] = {0, 0, 0};
    CHECK_OK(ls_id_indices(id_col, col_idx, r));
    for (size_t j = 0; j < r; ++j) {
        CHECK_TRUE(col_idx[j] < n);
    }

    ls_dense_t* skel = NULL;
    ls_dense_t* interp = NULL;
    ls_dense_t* rec = NULL;
    CHECK_OK(ls_id_skeleton(ctx, id_col, &skel));
    CHECK_OK(ls_id_interp(ctx, id_col, &interp));
    CHECK_OK(ls_id_reconstruct(ctx, id_col, &rec));

    double rec_host[12 * 9];
    CHECK_OK(ls_dense_to_col_major_f64(ctx, rec, rec_host, m * n));
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < m * n; ++i) {
        double d = a_host[i] - rec_host[i];
        diff_sq += d * d;
        ref_sq += a_host[i] * a_host[i];
    }
    CHECK_TRUE(sqrt(diff_sq / ref_sq) < 1e-11);

    /* ID apply & apply_transpose */
    double x_host[9], y_id_host[12], y_ref_host[12];
    for (size_t j = 0; j < n; ++j) x_host[j] = 0.5 + (double)j;
    ls_vec_t* x_vec = NULL;
    ls_vec_t* y_id = NULL;
    ls_vec_t* y_ref = NULL;
    CHECK_OK(ls_vec_from_f64(ctx, x_host, n, &x_vec));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, m, &y_id));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, m, &y_ref));
    CHECK_OK(ls_id_apply(ctx, id_col, x_vec, y_id));
    CHECK_OK(ls_gemv(ctx, LS_NO_TRANS, 1.0, a, x_vec, 0.0, y_ref));
    CHECK_OK(ls_vec_to_f64(ctx, y_id, y_id_host, m));
    CHECK_OK(ls_vec_to_f64(ctx, y_ref, y_ref_host, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR(y_id_host[i], y_ref_host[i], 1e-9);
    }

    ls_vec_t* w_vec = NULL;
    ls_vec_t* z_id = NULL;
    ls_vec_t* z_ref = NULL;
    double w_host[12], z_id_host[9], z_ref_host[9];
    for (size_t i = 0; i < m; ++i) w_host[i] = -0.3 + 0.25 * (double)i;
    CHECK_OK(ls_vec_from_f64(ctx, w_host, m, &w_vec));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &z_id));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &z_ref));
    CHECK_OK(ls_id_apply_transpose(ctx, id_col, w_vec, z_id));
    CHECK_OK(ls_gemv(ctx, LS_TRANS, 1.0, a, w_vec, 0.0, z_ref));
    CHECK_OK(ls_vec_to_f64(ctx, z_id, z_id_host, n));
    CHECK_OK(ls_vec_to_f64(ctx, z_ref, z_ref_host, n));
    for (size_t j = 0; j < n; ++j) {
        CHECK_NEAR(z_id_host[j], z_ref_host[j], 1e-9);
    }

    ls_dense_destroy(skel);
    ls_dense_destroy(interp);
    ls_dense_destroy(rec);
    ls_id_destroy(id_col);

    /* 2. Randomized Row ID */
    ls_id_config_t row_cfg = ls_id_config_default(r);
    row_cfg.side = LS_ID_ROW;
    row_cfg.method = LS_ID_RANDOMIZED;
    row_cfg.oversampling = 3;
    row_cfg.power_iters = 1;
    ls_id_t* id_row = NULL;
    CHECK_OK(ls_interpolative_decomp(ctx, a, &row_cfg, &id_row));
    CHECK_OK(ls_id_reconstruct(ctx, id_row, &rec));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, rec, rec_host, m * n));
    diff_sq = 0.0;
    for (size_t i = 0; i < m * n; ++i) {
        double d = a_host[i] - rec_host[i];
        diff_sq += d * d;
    }
    CHECK_TRUE(sqrt(diff_sq / ref_sq) < 1e-10);
    ls_dense_destroy(rec);
    ls_id_destroy(id_row);

    /* 3. Two-sided CUR (LeastSquares & Intersection) */
    ls_cur_config_t cur_cfg = ls_cur_config_default(r);
    cur_cfg.method = LS_ID_DIRECT;
    cur_cfg.core_method = LS_CUR_LEAST_SQUARES;
    ls_cur_t* cur = NULL;
    CHECK_OK(ls_cur_decomp(ctx, a, &cur_cfg, &cur));

    size_t cm = 0, cn = 0, ckc = 0, ckr = 0;
    CHECK_OK(ls_cur_info(cur, &cm, &cn, &ckc, &ckr));
    CHECK_TRUE(cm == m && cn == n && ckc == r && ckr == r);
    size_t cur_cols[3] = {0, 0, 0};
    size_t cur_rows[3] = {0, 0, 0};
    CHECK_OK(ls_cur_col_indices(cur, cur_cols, r));
    CHECK_OK(ls_cur_row_indices(cur, cur_rows, r));

    ls_dense_t* c_mat = NULL;
    ls_dense_t* u_mat = NULL;
    ls_dense_t* r_mat = NULL;
    CHECK_OK(ls_cur_c(ctx, cur, &c_mat));
    CHECK_OK(ls_cur_u(ctx, cur, &u_mat));
    CHECK_OK(ls_cur_r(ctx, cur, &r_mat));
    CHECK_OK(ls_cur_reconstruct(ctx, cur, &rec));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, rec, rec_host, m * n));
    diff_sq = 0.0;
    for (size_t i = 0; i < m * n; ++i) {
        double d = a_host[i] - rec_host[i];
        diff_sq += d * d;
    }
    CHECK_TRUE(sqrt(diff_sq / ref_sq) < 1e-10);

    CHECK_OK(ls_cur_apply(ctx, cur, x_vec, y_id));
    CHECK_OK(ls_vec_to_f64(ctx, y_id, y_id_host, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR(y_id_host[i], y_ref_host[i], 1e-8);
    }
    CHECK_OK(ls_cur_apply_transpose(ctx, cur, w_vec, z_id));
    CHECK_OK(ls_vec_to_f64(ctx, z_id, z_id_host, n));
    for (size_t j = 0; j < n; ++j) {
        CHECK_NEAR(z_id_host[j], z_ref_host[j], 1e-8);
    }

    ls_dense_destroy(c_mat);
    ls_dense_destroy(u_mat);
    ls_dense_destroy(r_mat);
    ls_dense_destroy(rec);
    ls_cur_destroy(cur);

    /* Intersection core CUR */
    cur_cfg.core_method = LS_CUR_INTERSECTION;
    CHECK_OK(ls_cur_decomp(ctx, a, &cur_cfg, &cur));
    CHECK_OK(ls_cur_reconstruct(ctx, cur, &rec));
    CHECK_OK(ls_dense_to_col_major_f64(ctx, rec, rec_host, m * n));
    diff_sq = 0.0;
    for (size_t i = 0; i < m * n; ++i) {
        double d = a_host[i] - rec_host[i];
        diff_sq += d * d;
    }
    CHECK_TRUE(sqrt(diff_sq / ref_sq) < 1e-10);

    ls_dense_destroy(rec);
    ls_cur_destroy(cur);
    ls_vec_destroy(x_vec);
    ls_vec_destroy(y_id);
    ls_vec_destroy(y_ref);
    ls_vec_destroy(w_vec);
    ls_vec_destroy(z_id);
    ls_vec_destroy(z_ref);
    ls_dense_destroy(a);
}

static ls_status_t trace_diag_op_cb(
    const ls_context_t* ctx,
    const ls_vec_t* x,
    ls_vec_t* y,
    void* user_data
) {
    const ls_dense_t* mat = (const ls_dense_t*)user_data;
    return ls_gemv(ctx, LS_NO_TRANS, 1.0, mat, x, 0.0, y);
}

static void test_trace_and_diag_f64(const ls_context_t* ctx) {
    /* 1. Exact low-rank symmetric matrix (n = 32, r = 5): Hutch++, XTrace, XDiag exact! */
    const size_t n = 32;
    const size_t r = 5;
    double u_host[32 * 5];
    for (size_t j = 0; j < r; ++j) {
        for (size_t i = 0; i < n; ++i) {
            u_host[i + j * n] = sin((double)((i + 1) * (j + 1)) * 0.23) + 0.2 * cos((double)(i + j));
        }
    }
    double a_host[32 * 32];
    double exact_tr = 0.0;
    double exact_diag[32];
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < r; ++k) {
                double lam = 4.0 / (double)(k + 1);
                s += lam * u_host[i + k * n] * u_host[j + k * n];
            }
            a_host[i + j * n] = s;
        }
        exact_diag[j] = a_host[j + j * n];
        exact_tr += exact_diag[j];
    }

    ls_dense_t* a = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, n, n, a_host, &a));

    ls_hutchpp_config_t hcfg = ls_hutchpp_config_default(30);
    hcfg.sketch_dim = 10;
    hcfg.num_probes = 10;
    ls_trace_result_t hres;
    CHECK_OK(ls_hutchpp_trace_dense(ctx, a, &hcfg, &hres));
    CHECK_TRUE(fabs(hres.trace - exact_tr) / exact_tr < 1e-10);

    ls_trace_result_t hres_op;
    CHECK_OK(ls_hutchpp_trace_op(ctx, LS_DTYPE_F64, n, trace_diag_op_cb, (void*)a, &hcfg, &hres_op));
    CHECK_TRUE(fabs(hres_op.trace - exact_tr) / exact_tr < 1e-10);

    ls_xtrace_config_t xcfg = ls_xtrace_config_default(12);
    ls_trace_result_t xres;
    CHECK_OK(ls_xtrace_dense(ctx, a, &xcfg, &xres));
    CHECK_TRUE(fabs(xres.trace - exact_tr) / exact_tr < 1e-10);

    ls_trace_result_t xres_op;
    CHECK_OK(ls_xtrace_op(ctx, LS_DTYPE_F64, n, trace_diag_op_cb, (void*)a, &xcfg, &xres_op));
    CHECK_TRUE(fabs(xres_op.trace - exact_tr) / exact_tr < 1e-10);

    ls_xtrace_config_t dcfg = ls_xdiag_config_default(12);
    ls_trace_result_t dres;
    ls_vec_t* dvec = NULL;
    ls_vec_t* dse = NULL;
    CHECK_OK(ls_xtrace_diag_dense(ctx, a, &dcfg, &dres, &dvec, &dse));
    double d_host[32];
    CHECK_OK(ls_vec_to_f64(ctx, dvec, d_host, n));
    CHECK_TRUE(fabs(dres.trace - exact_tr) / exact_tr < 1e-10);
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(d_host[i], exact_diag[i], 1e-9);
    }
    ls_vec_destroy(dvec);
    ls_vec_destroy(dse);

    /* Matrix-free XDiag callback */
    CHECK_OK(ls_xtrace_diag_op(ctx, LS_DTYPE_F64, n, trace_diag_op_cb, (void*)a, &dcfg, &dres, &dvec, NULL));
    CHECK_OK(ls_vec_to_f64(ctx, dvec, d_host, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(d_host[i], exact_diag[i], 1e-9);
    }
    ls_vec_destroy(dvec);

    /* 2. Non-symmetric low-rank dense XDiag */
    double ns_host[32 * 32];
    double ns_diag[32];
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < r; ++k) {
                s += u_host[i + k * n] * cos((double)((j + 1) * (k + 2)) * 0.19);
            }
            ns_host[i + j * n] = s;
        }
        ns_diag[j] = ns_host[j + j * n];
    }
    ls_dense_t* ns = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, n, n, ns_host, &ns));
    CHECK_OK(ls_xtrace_diag_nonsym_dense(ctx, ns, &dcfg, &dres, &dvec, &dse));
    CHECK_OK(ls_vec_to_f64(ctx, dvec, d_host, n));
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(d_host[i], ns_diag[i], 1e-9);
    }
    ls_vec_destroy(dvec);
    ls_vec_destroy(dse);
    ls_dense_destroy(ns);

    /* 3. Sparse SPD tridiagonal CSR: Hutch++, SLQ logdet, expmv trace, XTrace, XDiag & nonsym CSR */
    int32_t row_ptr[33];
    int32_t col_ind[96];
    double vals[96];
    size_t nnz = 0;
    row_ptr[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {
            col_ind[nnz] = (int32_t)(i - 1);
            vals[nnz] = -0.5;
            nnz++;
        }
        col_ind[nnz] = (int32_t)i;
        vals[nnz] = 4.0;
        nnz++;
        if (i + 1 < n) {
            col_ind[nnz] = (int32_t)(i + 1);
            vals[nnz] = -0.5;
            nnz++;
        }
        row_ptr[i + 1] = (int32_t)nnz;
    }
    ls_csr_t* csr = NULL;
    CHECK_OK(ls_csr_from_host_f64(ctx, n, n, row_ptr, col_ind, vals, nnz, &csr));

    ls_trace_result_t csr_res;
    ls_hutchpp_config_t hcfg_csr = ls_hutchpp_config_default(48);
    CHECK_OK(ls_hutchpp_trace_csr(ctx, csr, &hcfg_csr, &csr_res));
    CHECK_TRUE(fabs(csr_res.trace - 128.0) / 128.0 < 5e-2);

    ls_matfun_trace_config_t mcfg = ls_matfun_trace_config_default(12, 12, 20);
    ls_trace_result_t log_res;
    CHECK_OK(ls_hutchpp_trace_fun_csr(ctx, csr, LS_MATFUN_LOG, 0.0, &mcfg, &log_res));
    CHECK_TRUE(log_res.trace > 35.0 && log_res.trace < 50.0);

    ls_expmv_config_t ecfg = ls_expmv_config_default();
    ecfg.krylov_dim = 12;
    ls_trace_result_t exp_res;
    CHECK_OK(ls_hutchpp_trace_expmv_csr(ctx, csr, 0.1, 1, &ecfg, &hcfg, &exp_res));
    CHECK_TRUE(exp_res.trace > 40.0 && exp_res.trace < 56.0);

    ls_xtrace_config_t xcfg_csr = ls_xtrace_config_default(16);
    CHECK_OK(ls_xtrace_csr(ctx, csr, &xcfg_csr, &csr_res));
    CHECK_TRUE(fabs(csr_res.trace - 128.0) / 128.0 < 5e-2);

    ls_xtrace_config_t dcfg_csr = ls_xdiag_config_default(16);
    CHECK_OK(ls_xtrace_diag_csr(ctx, csr, &dcfg_csr, &csr_res, &dvec, NULL));
    CHECK_TRUE(fabs(csr_res.trace - 128.0) / 128.0 < 1e-1);
    ls_vec_destroy(dvec);

    CHECK_OK(ls_xtrace_diag_nonsym_csr(ctx, csr, &dcfg_csr, &csr_res, &dvec, NULL));
    CHECK_TRUE(fabs(csr_res.trace - 128.0) / 128.0 < 1e-1);
    ls_vec_destroy(dvec);

    /* Dense SLQ & expmv */
    ls_dense_t* csr_dense = NULL;
    CHECK_OK(ls_csr_to_dense(ctx, csr, &csr_dense));
    CHECK_OK(ls_hutchpp_trace_fun_dense(ctx, csr_dense, LS_MATFUN_SQRT, 0.0, &mcfg, &log_res));
    CHECK_TRUE(log_res.trace > 58.0 && log_res.trace < 68.0);
    CHECK_OK(ls_hutchpp_trace_expmv_dense(ctx, csr_dense, 0.1, 1, &ecfg, &hcfg, &exp_res));
    CHECK_TRUE(exp_res.trace > 40.0 && exp_res.trace < 56.0);

    ls_dense_destroy(csr_dense);
    ls_csr_destroy(csr);
    ls_dense_destroy(a);
}

static void test_tensor_core_f32(ls_context_t* ctx) {
    /* 1. Capabilities query */
    ls_tensor_core_capabilities_t caps;
    CHECK_OK(ls_tensor_core_capabilities(ctx, &caps));
    CHECK_TRUE(ls_supports_tensor_core(ctx, LS_LOWP_F16) == caps.f16_f32);
    CHECK_TRUE(ls_supports_tensor_core(ctx, LS_LOWP_BF16) == caps.bf16_f32);
    CHECK_TRUE(ls_supports_tensor_core(ctx, LS_LOWP_TF32) == caps.tf32_f32);
    CHECK_TRUE(ls_supports_tensor_core(ctx, 99) == 0);

    /* 2. Mixed-precision GEMM (f16, bf16, tf32) */
    const size_t m = 32, n = 32, k = 32;
    float a_host[32 * 32];
    float b_host[32 * 32];
    float c_ref[32 * 32];
    float c_out[32 * 32];
    for (size_t j = 0; j < k; ++j) {
        for (size_t i = 0; i < m; ++i) {
            a_host[i + j * m] = (float)(((int)((i * 7 + j * 13) % 11) - 5)) * 0.25f;
        }
    }
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < k; ++i) {
            b_host[i + j * k] = (float)(((int)((i * 5 + j * 3) % 9) - 4)) * 0.25f;
        }
    }
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) {
            float s = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                s += a_host[i + p * m] * b_host[p + j * k];
            }
            c_ref[i + j * m] = 1.5f * s;
        }
    }
    ls_dense_t* da = NULL;
    ls_dense_t* db = NULL;
    ls_dense_t* dc = NULL;
    CHECK_OK(ls_dense_from_col_major_f32(ctx, m, k, a_host, &da));
    CHECK_OK(ls_dense_from_col_major_f32(ctx, k, n, b_host, &db));
    CHECK_OK(ls_dense_create_zeros(ctx, LS_DTYPE_F32, m, n, &dc));

    const ls_low_precision_t precs[3] = { LS_LOWP_F16, LS_LOWP_BF16, LS_LOWP_TF32 };
    for (size_t pi = 0; pi < 3; ++pi) {
        CHECK_OK(ls_gemm_mixed(ctx, precs[pi], LS_NO_TRANS, LS_NO_TRANS, 1.5f, da, db, 0.0f, dc));
        CHECK_OK(ls_dense_to_col_major_f32(ctx, dc, c_out, m * n));
        for (size_t idx = 0; idx < m * n; ++idx) {
            CHECK_NEAR((double)c_out[idx], (double)c_ref[idx], 1e-2);
        }
    }

    /* 3. Mixed-precision CSR SpMM & SDDMM */
    int32_t row_ptr[33];
    int32_t col_ind[96];
    float svals[96];
    size_t nnz = 0;
    row_ptr[0] = 0;
    for (size_t i = 0; i < m; ++i) {
        if (i > 0) {
            col_ind[nnz] = (int32_t)(i - 1);
            svals[nnz] = -0.5f;
            nnz++;
        }
        col_ind[nnz] = (int32_t)i;
        svals[nnz] = 4.0f;
        nnz++;
        if (i + 1 < m) {
            col_ind[nnz] = (int32_t)(i + 1);
            svals[nnz] = -0.5f;
            nnz++;
        }
        row_ptr[i + 1] = (int32_t)nnz;
    }
    ls_csr_t* sp = NULL;
    CHECK_OK(ls_csr_from_host_f32(ctx, m, m, row_ptr, col_ind, svals, nnz, &sp));
    CHECK_OK(ls_csr_spmm_mixed(ctx, LS_LOWP_F16, LS_NO_TRANS, 1.0f, sp, db, 0.0f, dc));
    CHECK_OK(ls_dense_to_col_major_f32(ctx, dc, c_out, m * n));
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) {
            float ref = 4.0f * b_host[i + j * m];
            if (i > 0) ref -= 0.5f * b_host[(i - 1) + j * m];
            if (i + 1 < m) ref -= 0.5f * b_host[(i + 1) + j * m];
            CHECK_NEAR((double)c_out[i + j * m], (double)ref, 1e-2);
        }
    }

    ls_csr_t* sdd = NULL;
    CHECK_OK(ls_csr_from_host_f32(ctx, m, n, row_ptr, col_ind, svals, nnz, &sdd));
    CHECK_OK(ls_csr_sddmm_mixed(ctx, LS_LOWP_F16, LS_NO_TRANS, LS_NO_TRANS, 1.5f, da, db, 0.0f, sdd));
    int32_t out_rp[33];
    int32_t out_ci[96];
    float out_v[96];
    CHECK_OK(ls_csr_to_host_f32(ctx, sdd, out_rp, out_ci, out_v));
    for (size_t i = 0; i < m; ++i) {
        for (int32_t p = out_rp[i]; p < out_rp[i + 1]; ++p) {
            size_t j = (size_t)out_ci[p];
            CHECK_NEAR((double)out_v[p], (double)c_ref[i + j * m], 1e-2);
        }
    }

    /* 4. Low-precision iterative refinement targeting f32 (dense & sparse Cholesky + LU) */
    float spd_host[32 * 32];
    float b_vec[32];
    float x_true[32];
    float x_out[32];
    for (size_t j = 0; j < m; ++j) {
        x_true[j] = (float)(j + 1) * 0.1f;
        for (size_t i = 0; i < m; ++i) {
            spd_host[i + j * m] = (i == j) ? 6.0f : ((i + 1 == j || j + 1 == i) ? -1.0f : 0.0f);
        }
    }
    for (size_t i = 0; i < m; ++i) {
        float s = 0.0f;
        for (size_t j = 0; j < m; ++j) {
            s += spd_host[i + j * m] * x_true[j];
        }
        b_vec[i] = s;
    }
    ls_dense_t* dspd = NULL;
    ls_vec_t* vb = NULL;
    ls_vec_t* vx = NULL;
    CHECK_OK(ls_dense_from_col_major_f32(ctx, m, m, spd_host, &dspd));
    CHECK_OK(ls_vec_from_f32(ctx, b_vec, m, &vb));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F32, m, &vx));

    ls_lowp_refinement_config_t cfg32 = ls_lowp_refinement_config_for_f32(LS_LOWP_F16);
    ls_refinement_report_t rep;
    CHECK_OK(ls_mixed_precision_dense_cholesky_lowp_solve(ctx, dspd, vb, vx, &cfg32, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f32(ctx, vx, x_out, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR((double)x_out[i], (double)x_true[i], 1e-4);
    }

    CHECK_OK(ls_mixed_precision_dense_lu_lowp_solve(ctx, dspd, vb, vx, &cfg32, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f32(ctx, vx, x_out, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR((double)x_out[i], (double)x_true[i], 1e-4);
    }

    /* Sparse lowp hook + refinement */
    for (size_t i = 0; i < m; ++i) {
        float s = 4.0f * x_true[i];
        if (i > 0) s -= 0.5f * x_true[i - 1];
        if (i + 1 < m) s -= 0.5f * x_true[i + 1];
        b_vec[i] = s;
    }
    CHECK_OK(ls_vec_write_f32(ctx, vb, b_vec, m));

    ls_sparse_cholesky_t* chol32 = NULL;
    CHECK_OK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F32, sp, LS_ORDERING_AMD, &chol32));
    CHECK_OK(ls_sparse_cholesky_set_low_precision(chol32, LS_LOWP_TF32));
    CHECK_OK(ls_sparse_cholesky_set_low_precision(chol32, LS_LOWP_NONE));
    CHECK_OK(ls_mixed_precision_sparse_cholesky_lowp_solve(ctx, sp, chol32, vb, vx, &cfg32, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f32(ctx, vx, x_out, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR((double)x_out[i], (double)x_true[i], 1e-4);
    }

    ls_sparse_lu_t* lu32 = NULL;
    ls_sparse_lu_config_t lucfg = ls_sparse_lu_config_default();
    CHECK_OK(ls_sparse_lu_analyze_csr(ctx, sp, &lucfg, &lu32));
    CHECK_OK(ls_sparse_lu_set_low_precision(lu32, LS_LOWP_F16));
    CHECK_OK(ls_sparse_lu_set_low_precision(lu32, LS_LOWP_NONE));
    CHECK_OK(ls_mixed_precision_sparse_lu_lowp_solve(ctx, sp, lu32, vb, vx, &cfg32, &rep));
    CHECK_TRUE(rep.converged != 0);
    CHECK_OK(ls_vec_to_f32(ctx, vx, x_out, m));
    for (size_t i = 0; i < m; ++i) {
        CHECK_NEAR((double)x_out[i], (double)x_true[i], 1e-4);
    }

    ls_sparse_lu_destroy(lu32);
    ls_sparse_cholesky_destroy(chol32);
    ls_vec_destroy(vx);
    ls_vec_destroy(vb);
    ls_dense_destroy(dspd);
    ls_csr_destroy(sdd);
    ls_csr_destroy(sp);
    ls_dense_destroy(dc);
    ls_dense_destroy(db);
    ls_dense_destroy(da);
}

static void test_tensor_core_f64(ls_context_t* ctx) {
    const size_t n = 32;
    double a_host[32 * 32];
    double x_true[32];
    double b_host[32];
    double x_out[32];
    int32_t row_ptr[33];
    int32_t col_ind[96];
    double svals[96];
    size_t nnz = 0;
    row_ptr[0] = 0;
    for (size_t j = 0; j < n; ++j) {
        x_true[j] = sin((double)(j + 1) * 0.37);
        for (size_t i = 0; i < n; ++i) {
            a_host[i + j * n] = (i == j) ? 5.0 : ((i + 1 == j || j + 1 == i) ? -1.0 : 0.0);
        }
    }
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        if (i > 0) {
            col_ind[nnz] = (int32_t)(i - 1);
            svals[nnz] = -1.0;
            nnz++;
            s -= x_true[i - 1];
        }
        col_ind[nnz] = (int32_t)i;
        svals[nnz] = 5.0;
        nnz++;
        s += 5.0 * x_true[i];
        if (i + 1 < n) {
            col_ind[nnz] = (int32_t)(i + 1);
            svals[nnz] = -1.0;
            nnz++;
            s -= x_true[i + 1];
        }
        row_ptr[i + 1] = (int32_t)nnz;
        b_host[i] = s;
    }

    ls_dense_t* ad = NULL;
    ls_csr_t* ac = NULL;
    ls_vec_t* vb = NULL;
    ls_vec_t* vx = NULL;
    CHECK_OK(ls_dense_from_col_major_f64(ctx, n, n, a_host, &ad));
    CHECK_OK(ls_csr_from_host_f64(ctx, n, n, row_ptr, col_ind, svals, nnz, &ac));
    CHECK_OK(ls_vec_from_f64(ctx, b_host, n, &vb));
    CHECK_OK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &vx));

    ls_sparse_cholesky_t* chol32 = NULL;
    ls_sparse_lu_t* lu32 = NULL;
    ls_sparse_lu_config_t lucfg = ls_sparse_lu_config_default();
    CHECK_OK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F32, ac, LS_ORDERING_AMD, &chol32));
    CHECK_OK(ls_sparse_lu_analyze(ctx, LS_DTYPE_F32, n, row_ptr, col_ind, &lucfg, &lu32));

    const ls_low_precision_t precs[3] = { LS_LOWP_F16, LS_LOWP_BF16, LS_LOWP_TF32 };
    for (size_t pi = 0; pi < 3; ++pi) {
        ls_lowp_refinement_config_t cfg = ls_lowp_refinement_config_for_f64(precs[pi]);
        ls_refinement_report_t rep;

        CHECK_OK(ls_mixed_precision_dense_cholesky_lowp_solve(ctx, ad, vb, vx, &cfg, &rep));
        CHECK_TRUE(rep.converged != 0 && rep.relative_residual < 1e-11);
        CHECK_OK(ls_vec_to_f64(ctx, vx, x_out, n));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(x_out[i], x_true[i], 1e-10);

        CHECK_OK(ls_mixed_precision_dense_lu_lowp_solve(ctx, ad, vb, vx, &cfg, &rep));
        CHECK_TRUE(rep.converged != 0 && rep.relative_residual < 1e-11);
        CHECK_OK(ls_vec_to_f64(ctx, vx, x_out, n));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(x_out[i], x_true[i], 1e-10);

        CHECK_OK(ls_mixed_precision_sparse_cholesky_lowp_solve(ctx, ac, chol32, vb, vx, &cfg, &rep));
        CHECK_TRUE(rep.converged != 0 && rep.relative_residual < 1e-11);
        CHECK_OK(ls_vec_to_f64(ctx, vx, x_out, n));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(x_out[i], x_true[i], 1e-10);

        CHECK_OK(ls_mixed_precision_sparse_lu_lowp_solve(ctx, ac, lu32, vb, vx, &cfg, &rep));
        CHECK_TRUE(rep.converged != 0 && rep.relative_residual < 1e-11);
        CHECK_OK(ls_vec_to_f64(ctx, vx, x_out, n));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(x_out[i], x_true[i], 1e-10);
    }

    ls_sparse_lu_destroy(lu32);
    ls_sparse_cholesky_destroy(chol32);
    ls_vec_destroy(vx);
    ls_vec_destroy(vb);
    ls_csr_destroy(ac);
    ls_dense_destroy(ad);
}

static void run_suite_for_backend(ls_backend_t backend, const char* name) {
    ls_context_t* ctx = NULL;
    printf("Testing backend: %s ...\n", name);
    CHECK_OK(ls_context_create(backend, 0, &ctx));
    CHECK_OK(ls_context_sync(ctx));
    CHECK_OK(ls_context_flush(ctx));

    test_errors_and_diagnostics(ctx);
    test_blas_and_containers_f32(ctx);
    test_tier13_interop_f32(ctx);
    test_tensor_core_f32(ctx);

    if (ls_context_supports_f64(ctx)) {
        test_dense_blas_and_solvers_f64(ctx);
        test_batched_solvers_f64(ctx);
        test_sparse_direct_and_refinement_f64(ctx);
        test_iterative_and_callbacks_f64(ctx);
        test_tiers_7_to_13_f64(ctx);
        test_tier14_f64(ctx);
        test_tier15_f64(ctx);
        test_tier16_f64(ctx);
        test_tier17_f64(ctx);
        test_nystrom_f64(ctx);
        test_tensor_f64(ctx);
        test_id_and_cur_f64(ctx);
        test_trace_and_diag_f64(ctx);
        test_tensor_core_f64(ctx);
    }

    CHECK_OK(ls_context_memory_cleanup(ctx));
    ls_context_destroy(ctx);
    printf("PASS backend: %s\n", name);
}

static void build_grid2d_5pt(
    size_t nx, size_t ny, double shift, int nonsym,
    int32_t** out_rp, int32_t** out_ci, double** out_v, size_t* out_nnz
) {
    const size_t n = nx * ny;
    int32_t* rp = (int32_t*)malloc((n + 1) * sizeof(int32_t));
    int32_t* ci = (int32_t*)malloc(5 * n * sizeof(int32_t));
    double*  v  = (double*)malloc(5 * n * sizeof(double));
    size_t k = 0;
    rp[0] = 0;
    for (size_t iy = 0; iy < ny; ++iy) {
        for (size_t ix = 0; ix < nx; ++ix) {
            size_t r = iy * nx + ix;
            if (iy > 0) {
                ci[k] = (int32_t)(r - nx);
                v[k]  = nonsym ? -1.2 : -1.0;
                k++;
            }
            if (ix > 0) {
                ci[k] = (int32_t)(r - 1);
                v[k]  = nonsym ? -1.3 : -1.0;
                k++;
            }
            ci[k] = (int32_t)r;
            v[k]  = shift;
            k++;
            if (ix + 1 < nx) {
                ci[k] = (int32_t)(r + 1);
                v[k]  = nonsym ? -0.7 : -1.0;
                k++;
            }
            if (iy + 1 < ny) {
                ci[k] = (int32_t)(r + nx);
                v[k]  = nonsym ? -0.8 : -1.0;
                k++;
            }
            rp[r + 1] = (int32_t)k;
        }
    }
    *out_rp = rp;
    *out_ci = ci;
    *out_v  = v;
    *out_nnz = k;
}

static void host_spmv_f64(
    size_t n, const int32_t* rp, const int32_t* ci, const double* v,
    const double* x, double* y, int trans
) {
    for (size_t i = 0; i < n; ++i) y[i] = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (int32_t k = rp[i]; k < rp[i + 1]; ++k) {
            size_t j = (size_t)ci[k];
            if (!trans) y[i] += v[k] * x[j];
            else        y[j] += v[k] * x[i];
        }
    }
}

static void test_multi_gpu_distributed(void) {
    printf("Testing Multi-GPU & distributed C API ...\n");
    (void)ls_mpi_is_available();

    ls_mg_context_t* mg = NULL;
    if (ls_backend_is_available(LS_BACKEND_CUDA)) {
        size_t n_cuda = 0;
        CHECK_OK(ls_cuda_device_count(&n_cuda));
        CHECK_TRUE(n_cuda >= 1);
        const size_t ords[2] = { 0, (n_cuda >= 2) ? 1 : 0 };
        CHECK_OK(ls_mg_context_create_cuda(ords, 2, &mg));
    } else {
        CHECK_OK(ls_mg_context_create_auto(2, &mg));
    }
    CHECK_TRUE(ls_mg_context_num_devices(mg) == 2);
    (void)ls_mg_context_cuda_p2p_enabled(mg);

    ls_context_t* probe = NULL;
    CHECK_OK(ls_context_create(LS_BACKEND_AUTO, 0, &probe));
    const int has_f64 = ls_context_supports_f64(probe);
    ls_context_destroy(probe);

    if (!has_f64) {
        const int32_t rp[3] = {0, 1, 2};
        const int32_t ci[2] = {0, 1};
        const double vals[2] = {2.0, 3.0};
        const double x[2] = {1.0, 1.0};
        double y[2] = {0.0, 0.0};
        CHECK_STATUS(
            ls_mg_csr_spmv(mg, LS_DTYPE_F64, 2, rp, ci, vals, 1.0, x, 0.0, y),
            LS_ERR_UNSUPPORTED_PRECISION
        );
    } else {
        const size_t nx = 10, ny = 10, n = nx * ny;
        int32_t *rp = NULL, *ci = NULL;
        double *vals = NULL;
        size_t nnz = 0;
        build_grid2d_5pt(nx, ny, 4.5, 0, &rp, &ci, &vals, &nnz);

        double* x_true = (double*)malloc(n * sizeof(double));
        double* b_host = (double*)malloc(n * sizeof(double));
        double* y_host = (double*)calloc(n, sizeof(double));
        for (size_t i = 0; i < n; ++i) x_true[i] = 1.0 + 0.05 * (double)(i % 13);
        host_spmv_f64(n, rp, ci, vals, x_true, b_host, 0);

        /* 1. Distributed SpMV */
        CHECK_OK(ls_mg_csr_spmv(mg, LS_DTYPE_F64, n, rp, ci, vals, 1.0, x_true, 0.0, y_host));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], b_host[i], 1e-11);

        /* 2. Distributed SpMM (nrhs = 2, column-major) */
        double* bmat = (double*)malloc(2 * n * sizeof(double));
        double* cmat = (double*)calloc(2 * n, sizeof(double));
        for (size_t i = 0; i < n; ++i) {
            bmat[i]     = x_true[i];
            bmat[n + i] = 2.0 * x_true[i];
        }
        CHECK_OK(ls_mg_csr_spmm(mg, LS_DTYPE_F64, n, 2, rp, ci, vals, 1.0, bmat, 0.0, cmat));
        for (size_t i = 0; i < n; ++i) {
            CHECK_NEAR(cmat[i],     b_host[i],       1e-11);
            CHECK_NEAR(cmat[n + i], 2.0 * b_host[i], 1e-11);
        }
        free(bmat);
        free(cmat);

        /* 3. Distributed PCG (Block-Jacobi Cholesky), GMRES (RAS), BiCGSTAB (Jacobi) */
        ls_iterative_config_t icfg = ls_iterative_config_default();
        icfg.max_iters = 300;
        icfg.rtol = 1e-10;
        ls_solve_report_t rep;

        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_pcg_solve(
            mg, LS_DTYPE_F64, LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY,
            n, rp, ci, vals, b_host, y_host, &icfg, &rep
        ));
        CHECK_TRUE(rep.converged != 0);
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-7);

        ls_gmres_config_t gcfg = ls_gmres_config_default();
        gcfg.max_iters = 200;
        gcfg.restart = 30;
        gcfg.rtol = 1e-10;
        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_gmres_solve(
            mg, LS_DTYPE_F64, LS_DIST_PRECOND_RAS,
            n, rp, ci, vals, b_host, y_host, &gcfg, &rep
        ));
        CHECK_TRUE(rep.converged != 0);
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-7);

        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_bicgstab_solve(
            mg, LS_DTYPE_F64, LS_DIST_PRECOND_JACOBI,
            n, rp, ci, vals, b_host, y_host, &icfg, &rep
        ));
        CHECK_TRUE(rep.converged != 0);
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-7);

        /* 4. Multi-GPU Multifrontal Cholesky */
        ls_mg_sparse_cholesky_t* chol = NULL;
        CHECK_OK(ls_mg_sparse_cholesky_analyze(mg, LS_DTYPE_F64, n, rp, ci, LS_ORDERING_AMD, &chol));
        CHECK_TRUE(ls_mg_sparse_cholesky_separator_size(chol) > 0);
        CHECK_OK(ls_mg_sparse_cholesky_factorize(mg, chol, nnz, vals));
        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_sparse_cholesky_solve(mg, chol, b_host, y_host));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-10);
        ls_mg_sparse_cholesky_destroy(chol);

        free(rp); free(ci); free(vals);

        /* 5. Multi-GPU Symmetric Indefinite LDL^T + Exact Global Inertia */
        build_grid2d_5pt(nx, ny, 0.7, 0, &rp, &ci, &vals, &nnz);
        host_spmv_f64(n, rp, ci, vals, x_true, b_host, 0);
        ls_mg_sparse_ldlt_t* ldlt = NULL;
        ls_inertia_t inertia = {0, 0, 0};
        CHECK_OK(ls_mg_sparse_ldlt_analyze(mg, LS_DTYPE_F64, n, rp, ci, LS_ORDERING_AMD, NULL, &ldlt));
        CHECK_OK(ls_mg_sparse_ldlt_factorize(mg, ldlt, nnz, vals));
        CHECK_OK(ls_mg_sparse_ldlt_inertia(ldlt, &inertia));
        CHECK_TRUE(inertia.positive > 0 && inertia.negative > 0);
        CHECK_TRUE(inertia.positive + inertia.negative + inertia.zero == n);
        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_sparse_ldlt_solve(mg, ldlt, b_host, y_host));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-9);
        ls_mg_sparse_ldlt_destroy(ldlt);

        free(rp); free(ci); free(vals);

        /* 6. Multi-GPU Non-Symmetric LU (NoTrans + Trans) */
        build_grid2d_5pt(nx, ny, 4.5, 1, &rp, &ci, &vals, &nnz);
        double* bt_host = (double*)malloc(n * sizeof(double));
        host_spmv_f64(n, rp, ci, vals, x_true, b_host, 0);
        host_spmv_f64(n, rp, ci, vals, x_true, bt_host, 1);

        ls_mg_sparse_lu_t* lu = NULL;
        CHECK_OK(ls_mg_sparse_lu_analyze(mg, LS_DTYPE_F64, n, rp, ci, NULL, &lu));
        CHECK_OK(ls_mg_sparse_lu_factorize(mg, lu, nnz, vals));
        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_sparse_lu_solve(mg, lu, b_host, y_host));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-10);
        memset(y_host, 0, n * sizeof(double));
        CHECK_OK(ls_mg_sparse_lu_solve_mat_op(mg, lu, LS_TRANS, 1, bt_host, y_host));
        for (size_t i = 0; i < n; ++i) CHECK_NEAR(y_host[i], x_true[i], 1e-10);
        ls_mg_sparse_lu_destroy(lu);

        free(bt_host);
        free(rp); free(ci); free(vals);
        free(x_true); free(b_host); free(y_host);
    }

    ls_mg_context_destroy(mg);
    printf("PASS Multi-GPU & distributed C API\n");
}

int main(void) {
    printf("libresparse C API v%s (%u.%u.%u)\n",
           ls_version(), ls_version_major(), ls_version_minor(), ls_version_patch());

    int tested = 0;
    if (ls_backend_is_available(LS_BACKEND_CUDA)) {
        run_suite_for_backend(LS_BACKEND_CUDA, "CUDA");
        tested++;
    }
    if (ls_backend_is_available(LS_BACKEND_WGPU_SPIRV)) {
        run_suite_for_backend(LS_BACKEND_WGPU_SPIRV, "WGPU-SPIRV");
        tested++;
    } else if (ls_backend_is_available(LS_BACKEND_WGPU)) {
        run_suite_for_backend(LS_BACKEND_WGPU, "WGPU (WGSL f32)");
        tested++;
    }

    CHECK_TRUE(tested > 0);
    test_multi_gpu_distributed();
    printf("All C99 API tests PASSED across %d backend(s).\n", tested);
    return 0;
}
