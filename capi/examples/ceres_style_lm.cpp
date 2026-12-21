/**
 * @file ceres_style_lm.cpp
 * @brief Realistic C++17 example showing how a nonlinear least-squares solver
 *        (such as Ceres Solver) integrates libresparse via its C ABI.
 *
 * Demonstrates four core Ceres linear solver patterns on GPU:
 *   1. SPARSE_NORMAL_CHOLESKY: upper-triangle upload + once-per-problem symbolic
 *      analysis + repeated LM damping refactorization + mixed-precision f32/f64 refinement.
 *   2. DENSE_QR: direct dense least-squares step via `ls_qr_solve`.
 *   3. CGNR: matrix-free / CSR Jacobian normal equations with diagonal LM damping.
 *   4. ITERATIVE_SCHUR: custom matrix-free linear operator & preconditioner via
 *      zero-copy borrowed `ls_vec_t` C callbacks.
 */

#include "libresparse.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls {

inline void check(ls_status_t st, const char* expr) {
    if (st != LS_OK) {
        throw std::runtime_error(
            std::string(expr) + " failed [" + ls_status_name(st) + "]: " +
            ls_last_error_message()
        );
    }
}

#define LS_CHECK(expr) ::ls::check((expr), #expr)

template <typename T, void (*DestroyFn)(T*)>
struct Deleter {
    void operator()(T* p) const noexcept { DestroyFn(p); }
};

using ContextPtr        = std::unique_ptr<ls_context_t, Deleter<ls_context_t, ls_context_destroy>>;
using VecPtr            = std::unique_ptr<ls_vec_t, Deleter<ls_vec_t, ls_vec_destroy>>;
using DensePtr          = std::unique_ptr<ls_dense_t, Deleter<ls_dense_t, ls_dense_destroy>>;
using CsrPtr            = std::unique_ptr<ls_csr_t, Deleter<ls_csr_t, ls_csr_destroy>>;
using SparseCholPtr     = std::unique_ptr<ls_sparse_cholesky_t, Deleter<ls_sparse_cholesky_t, ls_sparse_cholesky_destroy>>;
using PrecondPtr        = std::unique_ptr<ls_precond_t, Deleter<ls_precond_t, ls_precond_destroy>>;
using TransposePairPtr  = std::unique_ptr<ls_csr_transpose_pair_t, Deleter<ls_csr_transpose_pair_t, ls_csr_transpose_pair_destroy>>;

} // namespace ls

/* ----------------------------------------------------------------------------
 * Pattern 1: SPARSE_NORMAL_CHOLESKY (upper-triangle upload + LM damping loop)
 * ---------------------------------------------------------------------------- */
static void demo_sparse_normal_cholesky(const ls_context_t* ctx) {
    const size_t n = 64;

    // Build upper triangle of a 1D chain normal matrix H = J^T J (tridiagonal SPD)
    std::vector<int32_t> row_ptr(n + 1, 0);
    std::vector<int32_t> col_ind;
    std::vector<double>  vals;
    for (size_t i = 0; i < n; ++i) {
        row_ptr[i] = static_cast<int32_t>(col_ind.size());
        col_ind.push_back(static_cast<int32_t>(i));
        vals.push_back(4.0);
        if (i + 1 < n) {
            col_ind.push_back(static_cast<int32_t>(i + 1));
            vals.push_back(-1.0);
        }
    }
    row_ptr[n] = static_cast<int32_t>(col_ind.size());

    ls_csr_t* raw_h = nullptr;
    LS_CHECK(ls_csr_from_symmetric_triangle_f64(
        ctx, n, LS_UPPER, row_ptr.data(), col_ind.data(), vals.data(), vals.size(), &raw_h
    ));
    ls::CsrPtr h(raw_h);

    // One-time symbolic analysis (f64 exact + f32 mixed-precision)
    ls_sparse_cholesky_t* raw_chol64 = nullptr;
    ls_sparse_cholesky_t* raw_chol32 = nullptr;
    LS_CHECK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F64, h.get(), LS_ORDERING_AMD, &raw_chol64));
    LS_CHECK(ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F32, h.get(), LS_ORDERING_AMD, &raw_chol32));
    ls::SparseCholPtr chol64(raw_chol64);
    ls::SparseCholPtr chol32(raw_chol32);

    std::vector<double> g_host(n, 1.0);
    ls_vec_t *raw_g = nullptr, *raw_dx64 = nullptr, *raw_dx32 = nullptr;
    LS_CHECK(ls_vec_from_f64(ctx, g_host.data(), n, &raw_g));
    LS_CHECK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &raw_dx64));
    LS_CHECK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, n, &raw_dx32));
    ls::VecPtr g(raw_g), dx64(raw_dx64), dx32(raw_dx32);

    // Simulate 3 Levenberg-Marquardt damping steps: H <- H + lambda * I
    const double lambdas[3] = {1e-2, 1e-3, 1e-4};
    for (double lambda : lambdas) {
        LS_CHECK(ls_csr_add_diagonal(ctx, h.get(), lambda, nullptr));
        LS_CHECK(ls_sparse_cholesky_factorize(ctx, chol64.get(), h.get()));
        LS_CHECK(ls_sparse_cholesky_solve(ctx, chol64.get(), g.get(), dx64.get()));

        ls_refinement_report_t mp_rep{};
        LS_CHECK(ls_mixed_precision_sparse_cholesky_solve(
            ctx, h.get(), chol32.get(), g.get(), dx32.get(), nullptr, &mp_rep
        ));

        // Compare exact f64 vs mixed-precision f32->f64 refined solution
        LS_CHECK(ls_axpy(ctx, -1.0, dx64.get(), dx32.get()));
        double diff_norm = 0.0;
        LS_CHECK(ls_nrm2(ctx, dx32.get(), &diff_norm));
        if (diff_norm > 1e-10 || !mp_rep.converged) {
            throw std::runtime_error("Mixed-precision LM step diverged from f64 Cholesky");
        }
    }
    std::cout << "[OK] SPARSE_NORMAL_CHOLESKY + mixed-precision LM loop\n";
}

/* ----------------------------------------------------------------------------
 * Pattern 2: DENSE_QR least-squares trust-region step
 * ---------------------------------------------------------------------------- */
static void demo_dense_qr(const ls_context_t* ctx) {
    // Fit y = c0 + c1*t + c2*t^2 over 8 points
    const size_t m = 8, n = 3;
    std::vector<double> j_col(m * n);
    std::vector<double> r_host(m);
    for (size_t i = 0; i < m; ++i) {
        double t = static_cast<double>(i);
        j_col[0 * m + i] = 1.0;
        j_col[1 * m + i] = t;
        j_col[2 * m + i] = t * t;
        r_host[i] = 2.0 - 0.5 * t + 0.25 * t * t;
    }

    ls_dense_t* raw_j = nullptr;
    ls_vec_t *raw_r = nullptr, *raw_x = nullptr;
    LS_CHECK(ls_dense_from_col_major_f64(ctx, m, n, j_col.data(), &raw_j));
    LS_CHECK(ls_vec_from_f64(ctx, r_host.data(), m, &raw_r));
    ls::DensePtr j(raw_j);
    ls::VecPtr r(raw_r);

    LS_CHECK(ls_qr_solve(ctx, j.get(), r.get(), &raw_x));
    ls::VecPtr x(raw_x);
    std::vector<double> x_host(n);
    LS_CHECK(ls_vec_to_f64(ctx, x.get(), x_host.data(), n));

    if (std::fabs(x_host[0] - 2.0) > 1e-10 ||
        std::fabs(x_host[1] + 0.5) > 1e-10 ||
        std::fabs(x_host[2] - 0.25) > 1e-10) {
        throw std::runtime_error("DENSE_QR polynomial fit inaccurate");
    }
    std::cout << "[OK] DENSE_QR least-squares solve\n";
}

/* ----------------------------------------------------------------------------
 * Pattern 3: CGNR on damped Jacobian normal equations (J^T J + D^2) x = J^T r
 * ---------------------------------------------------------------------------- */
static void demo_cgnr_damped(const ls_context_t* ctx) {
    // 6x3 sparse Jacobian
    const int32_t rp[7] = {0, 2, 4, 6, 8, 10, 12};
    const int32_t ci[12] = {0,1, 1,2, 0,2, 0,1, 1,2, 0,2};
    const double  v[12]  = {2.0,1.0, 2.0,1.0, 1.0,2.0, 1.0,-1.0, 1.0,-1.0, -1.0,1.0};
    const double  d_host[3] = {0.5, 0.5, 0.5};
    const double  b_host[6] = {3.0, 3.0, 3.0, 0.0, 0.0, 0.0};

    ls_csr_t* raw_j = nullptr;
    ls_csr_transpose_pair_t* raw_pair = nullptr;
    ls_vec_t *raw_d = nullptr, *raw_b = nullptr, *raw_x = nullptr;
    LS_CHECK(ls_csr_from_host_f64(ctx, 6, 3, rp, ci, v, 12, &raw_j));
    ls::CsrPtr j(raw_j);
    LS_CHECK(ls_csr_transpose_pair_from_csr(ctx, j.get(), &raw_pair));
    ls::TransposePairPtr pair(raw_pair);

    LS_CHECK(ls_vec_from_f64(ctx, d_host, 3, &raw_d));
    LS_CHECK(ls_vec_from_f64(ctx, b_host, 6, &raw_b));
    LS_CHECK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 3, &raw_x));
    ls::VecPtr d(raw_d), b(raw_b), x(raw_x);

    ls_solve_report_t rep{};
    LS_CHECK(ls_cgnr_solve(ctx, pair.get(), d.get(), nullptr, b.get(), x.get(), nullptr, &rep));
    if (!rep.converged) {
        throw std::runtime_error("CGNR failed to converge");
    }
    std::cout << "[OK] CGNR damped normal equations (" << rep.iterations << " iters, rel_res="
              << rep.relative_residual << ")\n";
}

/* ----------------------------------------------------------------------------
 * Pattern 4: ITERATIVE_SCHUR (matrix-free S*x = (B - E C^{-1} E^T) x via C callbacks)
 * ---------------------------------------------------------------------------- */
struct ImplicitSchurOp {
    const ls_dense_t* b_mat;   // n_cam x n_cam SPD camera block
    const ls_dense_t* e_mat;   // n_cam x n_pt  camera-point coupling
    const ls_dense_t* c_chol;  // n_pt  x n_pt  Cholesky factor of point block C
    ls_vec_t*         tmp_pt;  // scratch vector (length n_pt)
};

static ls_status_t schur_apply(
    const ls_context_t* ctx,
    const ls_vec_t*     x,
    ls_vec_t*           y,
    void*               user_data
) {
    auto* op = static_cast<ImplicitSchurOp*>(user_data);
    // y <- B * x
    ls_status_t st = ls_gemv(ctx, LS_NO_TRANS, 1.0, op->b_mat, x, 0.0, y);
    if (st != LS_OK) return st;
    // tmp_pt <- E^T * x
    st = ls_gemv(ctx, LS_TRANS, 1.0, op->e_mat, x, 0.0, op->tmp_pt);
    if (st != LS_OK) return st;
    // tmp_pt <- C^{-1} * tmp_pt
    st = ls_potrs_vec(ctx, LS_LOWER, op->c_chol, op->tmp_pt);
    if (st != LS_OK) return st;
    // y <- y - E * tmp_pt
    return ls_gemv(ctx, LS_NO_TRANS, -1.0, op->e_mat, op->tmp_pt, 1.0, y);
}

static void demo_implicit_schur_pcg(const ls_context_t* ctx) {
    // 2 camera params, 2 point params: B = 10*I, C = 4*I, E = [[1,0],[0,1]]
    // Schur complement S = B - E C^{-1} E^T = (10 - 0.25)*I = 9.75*I
    const double b_data[4] = {10.0, 0.0, 0.0, 10.0};
    const double c_data[4] = { 4.0, 0.0, 0.0,  4.0};
    const double e_data[4] = { 1.0, 0.0, 0.0,  1.0};
    const double rhs_data[2] = {9.75, 19.5}; // true x = [1.0, 2.0]

    ls_dense_t *raw_b = nullptr, *raw_c = nullptr, *raw_e = nullptr;
    ls_vec_t *raw_tmp = nullptr, *raw_rhs = nullptr, *raw_x = nullptr;
    LS_CHECK(ls_dense_from_col_major_f64(ctx, 2, 2, b_data, &raw_b));
    LS_CHECK(ls_dense_from_col_major_f64(ctx, 2, 2, c_data, &raw_c));
    LS_CHECK(ls_dense_from_col_major_f64(ctx, 2, 2, e_data, &raw_e));
    LS_CHECK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 2, &raw_tmp));
    LS_CHECK(ls_vec_from_f64(ctx, rhs_data, 2, &raw_rhs));
    LS_CHECK(ls_vec_create_zeros(ctx, LS_DTYPE_F64, 2, &raw_x));
    ls::DensePtr b_mat(raw_b), c_mat(raw_c), e_mat(raw_e);
    ls::VecPtr tmp(raw_tmp), rhs(raw_rhs), x(raw_x);

    LS_CHECK(ls_potrf(ctx, LS_LOWER, c_mat.get()));

    ImplicitSchurOp op{b_mat.get(), e_mat.get(), c_mat.get(), tmp.get()};
    ls_solve_report_t rep{};
    LS_CHECK(ls_pcg_solve_callback(
        ctx, LS_DTYPE_F64, 2, schur_apply, &op, nullptr, rhs.get(), x.get(), nullptr, &rep
    ));

    std::vector<double> x_host(2);
    LS_CHECK(ls_vec_to_f64(ctx, x.get(), x_host.data(), 2));
    if (!rep.converged || std::fabs(x_host[0] - 1.0) > 1e-10 || std::fabs(x_host[1] - 2.0) > 1e-10) {
        throw std::runtime_error("Implicit Schur PCG failed");
    }
    std::cout << "[OK] ITERATIVE_SCHUR matrix-free PCG via zero-copy callbacks ("
              << rep.iterations << " iters)\n";
}

int main() {
    ls_context_t* raw_ctx = nullptr;
    LS_CHECK(ls_context_create(LS_BACKEND_AUTO, 0, &raw_ctx));
    ls::ContextPtr ctx(raw_ctx);

    std::cout << "Running Ceres-style GPU LM examples on libresparse v" << ls_version()
              << " (backend=" << ls_context_backend(ctx.get())
              << ", f64=" << ls_context_supports_f64(ctx.get()) << ")\n";

    if (!ls_context_supports_f64(ctx.get())) {
        std::cout << "Skipping f64 demos (backend lacks f64 support).\n";
        return 0;
    }

    demo_sparse_normal_cholesky(ctx.get());
    demo_dense_qr(ctx.get());
    demo_cgnr_damped(ctx.get());
    demo_implicit_schur_pcg(ctx.get());

    std::cout << "All Ceres-style C++17 examples PASSED.\n";
    return 0;
}
