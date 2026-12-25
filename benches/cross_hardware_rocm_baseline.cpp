/*
 * Native AMD ROCm (rocBLAS + rocSPARSE + rocSOLVER) & optional SuiteSparse CHOLMOD
 * cross-hardware baseline matching benches/cross_hardware.rs on identical workloads.
 *
 * Build on Ubuntu / ROCm:
 *   g++ -O3 -std=c++17 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -DHAVE_CHOLMOD \
 *     -I/usr/include/suitesparse benches/cross_hardware_rocm_baseline.cpp \
 *     -lamdhip64 -lrocblas -lrocsparse -lrocsolver -lcholmod \
 *     -o target/cross_hardware_rocm_baseline
 *
 * Run:
 *   ./target/cross_hardware_rocm_baseline --mode rocm --json out_rocm.json
 *   ./target/cross_hardware_rocm_baseline --mode suitesparse --json out_suitesparse.json
 */

#include "cross_hardware_common.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <rocsparse/rocsparse.h>

#ifdef HAVE_CHOLMOD
#include <cholmod.h>
#endif

using cross_hw::CellResult;
using cross_hw::CliArgs;
using cross_hw::ResultTable;

#define CHECK_HIP(expr)                                                               \
    do {                                                                              \
        hipError_t _e = (expr);                                                       \
        if (_e != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP error: ") +                     \
                                     hipGetErrorString(_e));                          \
        }                                                                             \
    } while (0)

#define CHECK_ROCBLAS(expr)                                                           \
    do {                                                                              \
        rocblas_status _e = (expr);                                                   \
        if (_e != rocblas_status_success) {                                           \
            throw std::runtime_error("rocBLAS/rocSOLVER error code " +                \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)

#define CHECK_ROCSPARSE(expr)                                                         \
    do {                                                                              \
        rocsparse_status _e = (expr);                                                 \
        if (_e != rocsparse_status_success) {                                         \
            throw std::runtime_error("rocSPARSE error code " +                        \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)

// Wrapper keeping compatibility with both ROCm 6.x and ROCm 7.x without deprecation warnings.
static inline rocsparse_status spmv_compat(rocsparse_handle handle, rocsparse_operation trans,
                                           const void* alpha, rocsparse_const_spmat_descr mat,
                                           rocsparse_const_dnvec_descr x, const void* beta,
                                           const rocsparse_dnvec_descr y,
                                           rocsparse_datatype compute_type, rocsparse_spmv_alg alg,
                                           rocsparse_spmv_stage stage, size_t* buffer_size,
                                           void* temp_buffer) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    rocsparse_status st = rocsparse_spmv(handle, trans, alpha, mat, x, beta, y, compute_type, alg,
                                         stage, buffer_size, temp_buffer);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    return st;
}

template <typename T>
struct RocmTraits;

template <>
struct RocmTraits<float> {
    static constexpr const char* prec = "f32";
    static constexpr rocsparse_datatype sp_dtype = rocsparse_datatype_f32_r;
    static constexpr double pcg_rtol = 1e-5;

    static rocblas_status gemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                               rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha,
                               const float* a, rocblas_int lda, const float* b, rocblas_int ldb,
                               const float* beta, float* c, rocblas_int ldc) {
        return rocblas_sgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    static rocblas_status syrk(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                               rocblas_int n, rocblas_int k, const float* alpha, const float* a,
                               rocblas_int lda, const float* beta, float* c, rocblas_int ldc) {
        return rocblas_ssyrk(h, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    }

    static rocblas_status potrf(rocblas_handle h, rocblas_fill uplo, rocblas_int n, float* a,
                                rocblas_int lda, rocblas_int* info) {
        return rocsolver_spotrf(h, uplo, n, a, lda, info);
    }

    static rocblas_status potrs(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                rocblas_int nrhs, float* a, rocblas_int lda, float* b,
                                rocblas_int ldb) {
        return rocsolver_spotrs(h, uplo, n, nrhs, a, lda, b, ldb);
    }

    static rocblas_status getrf(rocblas_handle h, rocblas_int m, rocblas_int n, float* a,
                                rocblas_int lda, rocblas_int* ipiv, rocblas_int* info) {
        return rocsolver_sgetrf(h, m, n, a, lda, ipiv, info);
    }

    static rocblas_status getrs(rocblas_handle h, rocblas_operation trans, rocblas_int n,
                                rocblas_int nrhs, float* a, rocblas_int lda,
                                const rocblas_int* ipiv, float* b, rocblas_int ldb) {
        return rocsolver_sgetrs(h, trans, n, nrhs, a, lda, ipiv, b, ldb);
    }

    static rocblas_status geqrf(rocblas_handle h, rocblas_int m, rocblas_int n, float* a,
                                rocblas_int lda, float* tau) {
        return rocsolver_sgeqrf(h, m, n, a, lda, tau);
    }

    static rocblas_status dot(rocblas_handle h, rocblas_int n, const float* x, rocblas_int incx,
                              const float* y, rocblas_int incy, float* res) {
        return rocblas_sdot(h, n, x, incx, y, incy, res);
    }

    static rocblas_status axpy(rocblas_handle h, rocblas_int n, const float* alpha, const float* x,
                               rocblas_int incx, float* y, rocblas_int incy) {
        return rocblas_saxpy(h, n, alpha, x, incx, y, incy);
    }

    static rocblas_status scal(rocblas_handle h, rocblas_int n, const float* alpha, float* x,
                               rocblas_int incx) {
        return rocblas_sscal(h, n, alpha, x, incx);
    }

    static rocblas_status dgmm(rocblas_handle h, rocblas_side side, rocblas_int m, rocblas_int n,
                               const float* a, rocblas_int lda, const float* x, rocblas_int incx,
                               float* c, rocblas_int ldc) {
        return rocblas_sdgmm(h, side, m, n, a, lda, x, incx, c, ldc);
    }

    static rocblas_status gemm_strided_batched(rocblas_handle h, rocblas_operation ta,
                                               rocblas_operation tb, rocblas_int m, rocblas_int n,
                                               rocblas_int k, const float* alpha, const float* a,
                                               rocblas_int lda, rocblas_stride sa, const float* b,
                                               rocblas_int ldb, rocblas_stride sb,
                                               const float* beta, float* c, rocblas_int ldc,
                                               rocblas_stride sc, rocblas_int batch) {
        return rocblas_sgemm_strided_batched(h, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb,
                                             beta, c, ldc, sc, batch);
    }
};

template <>
struct RocmTraits<double> {
    static constexpr const char* prec = "f64";
    static constexpr rocsparse_datatype sp_dtype = rocsparse_datatype_f64_r;
    static constexpr double pcg_rtol = 1e-6;

    static rocblas_status gemm(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                               rocblas_int m, rocblas_int n, rocblas_int k, const double* alpha,
                               const double* a, rocblas_int lda, const double* b, rocblas_int ldb,
                               const double* beta, double* c, rocblas_int ldc) {
        return rocblas_dgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    static rocblas_status syrk(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                               rocblas_int n, rocblas_int k, const double* alpha, const double* a,
                               rocblas_int lda, const double* beta, double* c, rocblas_int ldc) {
        return rocblas_dsyrk(h, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    }

    static rocblas_status potrf(rocblas_handle h, rocblas_fill uplo, rocblas_int n, double* a,
                                rocblas_int lda, rocblas_int* info) {
        return rocsolver_dpotrf(h, uplo, n, a, lda, info);
    }

    static rocblas_status potrs(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                rocblas_int nrhs, double* a, rocblas_int lda, double* b,
                                rocblas_int ldb) {
        return rocsolver_dpotrs(h, uplo, n, nrhs, a, lda, b, ldb);
    }

    static rocblas_status getrf(rocblas_handle h, rocblas_int m, rocblas_int n, double* a,
                                rocblas_int lda, rocblas_int* ipiv, rocblas_int* info) {
        return rocsolver_dgetrf(h, m, n, a, lda, ipiv, info);
    }

    static rocblas_status getrs(rocblas_handle h, rocblas_operation trans, rocblas_int n,
                                rocblas_int nrhs, double* a, rocblas_int lda,
                                const rocblas_int* ipiv, double* b, rocblas_int ldb) {
        return rocsolver_dgetrs(h, trans, n, nrhs, a, lda, ipiv, b, ldb);
    }

    static rocblas_status geqrf(rocblas_handle h, rocblas_int m, rocblas_int n, double* a,
                                rocblas_int lda, double* tau) {
        return rocsolver_dgeqrf(h, m, n, a, lda, tau);
    }

    static rocblas_status dot(rocblas_handle h, rocblas_int n, const double* x, rocblas_int incx,
                              const double* y, rocblas_int incy, double* res) {
        return rocblas_ddot(h, n, x, incx, y, incy, res);
    }

    static rocblas_status axpy(rocblas_handle h, rocblas_int n, const double* alpha,
                               const double* x, rocblas_int incx, double* y, rocblas_int incy) {
        return rocblas_daxpy(h, n, alpha, x, incx, y, incy);
    }

    static rocblas_status scal(rocblas_handle h, rocblas_int n, const double* alpha, double* x,
                               rocblas_int incx) {
        return rocblas_dscal(h, n, alpha, x, incx);
    }

    static rocblas_status dgmm(rocblas_handle h, rocblas_side side, rocblas_int m, rocblas_int n,
                               const double* a, rocblas_int lda, const double* x, rocblas_int incx,
                               double* c, rocblas_int ldc) {
        return rocblas_ddgmm(h, side, m, n, a, lda, x, incx, c, ldc);
    }

    static rocblas_status gemm_strided_batched(rocblas_handle h, rocblas_operation ta,
                                               rocblas_operation tb, rocblas_int m, rocblas_int n,
                                               rocblas_int k, const double* alpha, const double* a,
                                               rocblas_int lda, rocblas_stride sa, const double* b,
                                               rocblas_int ldb, rocblas_stride sb,
                                               const double* beta, double* c, rocblas_int ldc,
                                               rocblas_stride sc, rocblas_int batch) {
        return rocblas_dgemm_strided_batched(h, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb,
                                             beta, c, ldc, sc, batch);
    }
};

template <typename T>
static T* hip_alloc_copy(const std::vector<T>& h) {
    T* d = nullptr;
    CHECK_HIP(hipMalloc(&d, h.size() * sizeof(T)));
    CHECK_HIP(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

static inline void hip_free_safe(void* p) {
    if (p) {
        (void)hipFree(p);
    }
}

template <typename Fn>
static CellResult guarded(Fn&& fn) {
    try {
        return fn();
    } catch (const std::exception& ex) {
        return CellResult::error(ex.what());
    }
}

template <typename T>
static void run_rocm_precision(rocblas_handle blas, rocsparse_handle sp, const CliArgs& cli,
                               ResultTable& table) {
    using Tr = RocmTraits<T>;
    using Clock = std::chrono::steady_clock;
    const std::string prec = Tr::prec;
    const int iters_heavy = 5;
    const int iters_fast = 7;
    const T one = static_cast<T>(1.0);
    const T zero = static_cast<T>(0.0);

    // 1. dense_gemm_2048
    if (cli.should_run("dense_gemm_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 11);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, n, 22);
            T* d_a = hip_alloc_copy(a_h);
            T* d_b = hip_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_HIP(hipMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(T)));

            CHECK_ROCBLAS(Tr::gemm(blas, rocblas_operation_none, rocblas_operation_none, n, n, n,
                                   &one, d_a, n, d_b, n, &zero, d_c, n));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::gemm(blas, rocblas_operation_none, rocblas_operation_none, n, n,
                                       n, &one, d_a, n, d_b, n, &zero, d_c, n));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a);
            hip_free_safe(d_b);
            hip_free_safe(d_c);
            double s = cross_hw::median_secs(times);
            double gf = (2.0 * double(n) * double(n) * double(n)) / s / 1e9;
            return CellResult::ok(s * 1e3, gf);
        });
        cross_hw::record_and_print(table, "dense_gemm_2048", prec, cell);
    }

    // 2. dense_syrk_2048
    if (cli.should_run("dense_syrk_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 11);
            T* d_a = hip_alloc_copy(a_h);
            T* d_c = nullptr;
            CHECK_HIP(hipMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(T)));

            CHECK_ROCBLAS(Tr::syrk(blas, rocblas_fill_lower, rocblas_operation_none, n, n, &one,
                                   d_a, n, &zero, d_c, n));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::syrk(blas, rocblas_fill_lower, rocblas_operation_none, n, n, &one,
                                       d_a, n, &zero, d_c, n));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a);
            hip_free_safe(d_c);
            double s = cross_hw::median_secs(times);
            double gf = (double(n) * double(n) * double(n)) / s / 1e9;
            return CellResult::ok(s * 1e3, gf);
        });
        cross_hw::record_and_print(table, "dense_syrk_2048", prec, cell);
    }

    // 3. dense_cholesky_2048 (potrf + potrs, nrhs=32)
    if (cli.should_run("dense_cholesky_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            const int nrhs = 32;
            auto a_h = cross_hw::make_spd_dense<T>(n);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 33);
            T* d_a_src = hip_alloc_copy(a_h);
            T* d_b_src = hip_alloc_copy(b_h);
            T* d_a = nullptr;
            T* d_b = nullptr;
            rocblas_int* d_info = nullptr;
            CHECK_HIP(hipMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_b, static_cast<size_t>(n) * nrhs * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_info, sizeof(rocblas_int)));

            CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                hipMemcpyDeviceToDevice));
            CHECK_ROCBLAS(Tr::potrf(blas, rocblas_fill_lower, n, d_a, n, d_info));
            CHECK_ROCBLAS(Tr::potrs(blas, rocblas_fill_lower, n, nrhs, d_a, n, d_b, n));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                    hipMemcpyDeviceToDevice));
                CHECK_HIP(hipMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                    hipMemcpyDeviceToDevice));
                CHECK_HIP(hipDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::potrf(blas, rocblas_fill_lower, n, d_a, n, d_info));
                CHECK_ROCBLAS(Tr::potrs(blas, rocblas_fill_lower, n, nrhs, d_a, n, d_b, n));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a_src);
            hip_free_safe(d_b_src);
            hip_free_safe(d_a);
            hip_free_safe(d_b);
            hip_free_safe(d_info);
            double s = cross_hw::median_secs(times);
            double flops = double(n) * double(n) * double(n) / 3.0 +
                           2.0 * double(n) * double(n) * double(nrhs);
            return CellResult::ok(s * 1e3, flops / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_cholesky_2048", prec, cell);
    }

    // 4. dense_lu_2048 (getrf + getrs, nrhs=32)
    if (cli.should_run("dense_lu_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            const int nrhs = 32;
            auto a_h = cross_hw::make_diag_dom_dense<T>(n, 44);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 55);
            T* d_a_src = hip_alloc_copy(a_h);
            T* d_b_src = hip_alloc_copy(b_h);
            T* d_a = nullptr;
            T* d_b = nullptr;
            rocblas_int* d_piv = nullptr;
            rocblas_int* d_info = nullptr;
            CHECK_HIP(hipMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_b, static_cast<size_t>(n) * nrhs * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_piv, static_cast<size_t>(n) * sizeof(rocblas_int)));
            CHECK_HIP(hipMalloc(&d_info, sizeof(rocblas_int)));

            CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                hipMemcpyDeviceToDevice));
            CHECK_ROCBLAS(Tr::getrf(blas, n, n, d_a, n, d_piv, d_info));
            CHECK_ROCBLAS(Tr::getrs(blas, rocblas_operation_none, n, nrhs, d_a, n, d_piv, d_b, n));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                    hipMemcpyDeviceToDevice));
                CHECK_HIP(hipMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                    hipMemcpyDeviceToDevice));
                CHECK_HIP(hipDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::getrf(blas, n, n, d_a, n, d_piv, d_info));
                CHECK_ROCBLAS(
                    Tr::getrs(blas, rocblas_operation_none, n, nrhs, d_a, n, d_piv, d_b, n));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a_src);
            hip_free_safe(d_b_src);
            hip_free_safe(d_a);
            hip_free_safe(d_b);
            hip_free_safe(d_piv);
            hip_free_safe(d_info);
            double s = cross_hw::median_secs(times);
            double flops = 2.0 * double(n) * double(n) * double(n) / 3.0 +
                           2.0 * double(n) * double(n) * double(nrhs);
            return CellResult::ok(s * 1e3, flops / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_lu_2048", prec, cell);
    }

    // 5. dense_qr_2048 (geqrf)
    if (cli.should_run("dense_qr_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 66);
            T* d_a_src = hip_alloc_copy(a_h);
            T* d_a = nullptr;
            T* d_tau = nullptr;
            CHECK_HIP(hipMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_tau, static_cast<size_t>(n) * sizeof(T)));

            CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                hipMemcpyDeviceToDevice));
            CHECK_ROCBLAS(Tr::geqrf(blas, n, n, d_a, n, d_tau));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_HIP(hipMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                    hipMemcpyDeviceToDevice));
                CHECK_HIP(hipDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::geqrf(blas, n, n, d_a, n, d_tau));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a_src);
            hip_free_safe(d_a);
            hip_free_safe(d_tau);
            double s = cross_hw::median_secs(times);
            double flops = 4.0 * double(n) * double(n) * double(n) / 3.0;
            return CellResult::ok(s * 1e3, flops / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_qr_2048", prec, cell);
    }

    // 6. blas1_dot_16m
    if (cli.should_run("blas1_dot_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x_h(n), y_h(n);
            for (int i = 0; i < n; ++i) {
                x_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 17));
                y_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 101));
            }
            T* d_x = hip_alloc_copy(x_h);
            T* d_y = hip_alloc_copy(y_h);
            T out = 0;

            CHECK_ROCBLAS(Tr::dot(blas, n, d_x, 1, d_y, 1, &out));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::dot(blas, n, d_x, 1, d_y, 1, &out));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_x);
            hip_free_safe(d_y);
            double s = cross_hw::median_secs(times);
            double bw = (2.0 * double(n) * double(sizeof(T))) / s / 1e9;
            return CellResult::ok(s * 1e3, std::nullopt, bw);
        });
        cross_hw::record_and_print(table, "blas1_dot_16m", prec, cell);
    }

    // 7. csr_spmv_3d_80
    if (cli.should_run("csr_spmv_3d_80")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_3d<T>(80, 80, 80, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> x_h(n);
            for (int i = 0; i < n; ++i)
                x_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 7));

            int* d_rp = hip_alloc_copy(rp);
            int* d_ci = hip_alloc_copy(ci);
            T* d_vals = hip_alloc_copy(vals);
            T* d_x = hip_alloc_copy(x_h);
            T* d_y = nullptr;
            CHECK_HIP(hipMalloc(&d_y, static_cast<size_t>(n) * sizeof(T)));

            rocsparse_spmat_descr matA;
            rocsparse_dnvec_descr vecX, vecY;
            CHECK_ROCSPARSE(rocsparse_create_csr_descr(
                &matA, n, n, nnz, d_rp, d_ci, d_vals, rocsparse_indextype_i32,
                rocsparse_indextype_i32, rocsparse_index_base_zero, Tr::sp_dtype));
            CHECK_ROCSPARSE(rocsparse_create_dnvec_descr(&vecX, n, d_x, Tr::sp_dtype));
            CHECK_ROCSPARSE(rocsparse_create_dnvec_descr(&vecY, n, d_y, Tr::sp_dtype));

            size_t buf_sz = 0;
            CHECK_ROCSPARSE(spmv_compat(
                sp, rocsparse_operation_none, &one, matA, vecX, &zero, vecY, Tr::sp_dtype,
                rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_buffer_size, &buf_sz,
                nullptr));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_HIP(hipMalloc(&d_buf, buf_sz));
            CHECK_ROCSPARSE(spmv_compat(
                sp, rocsparse_operation_none, &one, matA, vecX, &zero, vecY, Tr::sp_dtype,
                rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_preprocess, &buf_sz, d_buf));
            CHECK_ROCSPARSE(spmv_compat(
                sp, rocsparse_operation_none, &one, matA, vecX, &zero, vecY, Tr::sp_dtype,
                rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_compute, &buf_sz, d_buf));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCSPARSE(spmv_compat(
                    sp, rocsparse_operation_none, &one, matA, vecX, &zero, vecY, Tr::sp_dtype,
                    rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_compute, &buf_sz, d_buf));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            rocsparse_destroy_spmat_descr(matA);
            rocsparse_destroy_dnvec_descr(vecX);
            rocsparse_destroy_dnvec_descr(vecY);
            if (d_buf) hip_free_safe(d_buf);
            hip_free_safe(d_rp);
            hip_free_safe(d_ci);
            hip_free_safe(d_vals);
            hip_free_safe(d_x);
            hip_free_safe(d_y);

            double s = cross_hw::median_secs(times);
            double bytes = double(nnz) * (sizeof(T) + 4) + double(n + 1) * 4 +
                           2.0 * double(n) * sizeof(T);
            return CellResult::ok(s * 1e3, std::nullopt, bytes / s / 1e9);
        });
        cross_hw::record_and_print(table, "csr_spmv_3d_80", prec, cell);
    }

    // 8. csr_spmm_2d_256_k32
    if (cli.should_run("csr_spmm_2d_256_k32")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(256, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            const int ncols = 32;
            auto b_h = cross_hw::make_nonsym_dense<T>(n, ncols, 88);

            int* d_rp = hip_alloc_copy(rp);
            int* d_ci = hip_alloc_copy(ci);
            T* d_vals = hip_alloc_copy(vals);
            T* d_b = hip_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_HIP(hipMalloc(&d_c, static_cast<size_t>(n) * ncols * sizeof(T)));

            rocsparse_spmat_descr matA;
            rocsparse_dnmat_descr matB, matC;
            CHECK_ROCSPARSE(rocsparse_create_csr_descr(
                &matA, n, n, nnz, d_rp, d_ci, d_vals, rocsparse_indextype_i32,
                rocsparse_indextype_i32, rocsparse_index_base_zero, Tr::sp_dtype));
            CHECK_ROCSPARSE(rocsparse_create_dnmat_descr(
                &matB, n, ncols, n, d_b, Tr::sp_dtype, rocsparse_order_column));
            CHECK_ROCSPARSE(rocsparse_create_dnmat_descr(
                &matC, n, ncols, n, d_c, Tr::sp_dtype, rocsparse_order_column));

            size_t buf_sz = 0;
            CHECK_ROCSPARSE(rocsparse_spmm(
                sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matB, &zero,
                matC, Tr::sp_dtype, rocsparse_spmm_alg_default, rocsparse_spmm_stage_buffer_size,
                &buf_sz, nullptr));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_HIP(hipMalloc(&d_buf, buf_sz));
            CHECK_ROCSPARSE(rocsparse_spmm(
                sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matB, &zero,
                matC, Tr::sp_dtype, rocsparse_spmm_alg_default, rocsparse_spmm_stage_preprocess,
                &buf_sz, d_buf));
            CHECK_ROCSPARSE(rocsparse_spmm(
                sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matB, &zero,
                matC, Tr::sp_dtype, rocsparse_spmm_alg_default, rocsparse_spmm_stage_compute,
                &buf_sz, d_buf));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCSPARSE(rocsparse_spmm(
                    sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matB, &zero,
                    matC, Tr::sp_dtype, rocsparse_spmm_alg_default, rocsparse_spmm_stage_compute,
                    &buf_sz, d_buf));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            rocsparse_destroy_spmat_descr(matA);
            rocsparse_destroy_dnmat_descr(matB);
            rocsparse_destroy_dnmat_descr(matC);
            if (d_buf) hip_free_safe(d_buf);
            hip_free_safe(d_rp);
            hip_free_safe(d_ci);
            hip_free_safe(d_vals);
            hip_free_safe(d_b);
            hip_free_safe(d_c);

            double s = cross_hw::median_secs(times);
            double gf = (2.0 * double(nnz) * double(ncols)) / s / 1e9;
            return CellResult::ok(s * 1e3, gf);
        });
        cross_hw::record_and_print(table, "csr_spmm_2d_256_k32", prec, cell);
    }

    // 9. csr_spgemm_2d_128
    if (cli.should_run("csr_spgemm_2d_128")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(128, 0.25, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());

            int* d_rp = hip_alloc_copy(rp);
            int* d_ci = hip_alloc_copy(ci);
            T* d_vals = hip_alloc_copy(vals);

            rocsparse_spmat_descr matA;
            CHECK_ROCSPARSE(rocsparse_create_csr_descr(
                &matA, n, n, nnz, d_rp, d_ci, d_vals, rocsparse_indextype_i32,
                rocsparse_indextype_i32, rocsparse_index_base_zero, Tr::sp_dtype));

            auto run_once = [&]() {
                int* d_c_rp = nullptr;
                CHECK_HIP(hipMalloc(&d_c_rp, static_cast<size_t>(n + 1) * sizeof(int)));
                rocsparse_spmat_descr matC;
                CHECK_ROCSPARSE(rocsparse_create_csr_descr(
                    &matC, n, n, 0, d_c_rp, nullptr, nullptr, rocsparse_indextype_i32,
                    rocsparse_indextype_i32, rocsparse_index_base_zero, Tr::sp_dtype));

                size_t buf_sz = 0;
                CHECK_ROCSPARSE(rocsparse_spgemm(
                    sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matA,
                    &zero, matC, matC, Tr::sp_dtype, rocsparse_spgemm_alg_default,
                    rocsparse_spgemm_stage_buffer_size, &buf_sz, nullptr));
                void* d_buf = nullptr;
                if (buf_sz > 0) CHECK_HIP(hipMalloc(&d_buf, buf_sz));

                CHECK_ROCSPARSE(rocsparse_spgemm(
                    sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matA,
                    &zero, matC, matC, Tr::sp_dtype, rocsparse_spgemm_alg_default,
                    rocsparse_spgemm_stage_nnz, &buf_sz, d_buf));

                int64_t rows = 0, cols = 0, nnz_c = 0;
                CHECK_ROCSPARSE(rocsparse_spmat_get_size(matC, &rows, &cols, &nnz_c));

                int* d_c_ci = nullptr;
                T* d_c_vals = nullptr;
                CHECK_HIP(hipMalloc(&d_c_ci, static_cast<size_t>(nnz_c) * sizeof(int)));
                CHECK_HIP(hipMalloc(&d_c_vals, static_cast<size_t>(nnz_c) * sizeof(T)));
                CHECK_ROCSPARSE(rocsparse_csr_set_pointers(matC, d_c_rp, d_c_ci, d_c_vals));

                CHECK_ROCSPARSE(rocsparse_spgemm(
                    sp, rocsparse_operation_none, rocsparse_operation_none, &one, matA, matA,
                    &zero, matC, matC, Tr::sp_dtype, rocsparse_spgemm_alg_default,
                    rocsparse_spgemm_stage_compute, &buf_sz, d_buf));
                CHECK_HIP(hipDeviceSynchronize());

                rocsparse_destroy_spmat_descr(matC);
                if (d_buf) hip_free_safe(d_buf);
                hip_free_safe(d_c_rp);
                hip_free_safe(d_c_ci);
                hip_free_safe(d_c_vals);
            };

            run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                run_once();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            rocsparse_destroy_spmat_descr(matA);
            hip_free_safe(d_rp);
            hip_free_safe(d_ci);
            hip_free_safe(d_vals);

            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3);
        });
        cross_hw::record_and_print(table, "csr_spgemm_2d_128", prec, cell);
    }

    // 10. sparse_cholesky_2d_128 -> Unsupported in native ROCm!
    if (cli.should_run("sparse_cholesky_2d_128")) {
        cross_hw::record_and_print(
            table, "sparse_cholesky_2d_128", prec,
            CellResult::unsupported(
                "AMD ROCm has no native GPU sparse direct Cholesky/LDLT solver (no cuDSS equivalent)"));
    }

    // 11. pcg_jacobi_2d_256 (GPU Jacobi-PCG via rocSPARSE SpMV + rocBLAS dgmm/dot/axpy/scal)
    if (cli.should_run("pcg_jacobi_2d_256")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(256, 1e-2, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());

            std::vector<T> b_h(n), inv_diag_h(n, static_cast<T>(1.0));
            for (int i = 0; i < n; ++i) {
                b_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 123));
                for (int k = rp[i]; k < rp[i + 1]; ++k) {
                    if (ci[k] == i) {
                        inv_diag_h[i] = static_cast<T>(1.0) / vals[k];
                        break;
                    }
                }
            }

            int* d_rp = hip_alloc_copy(rp);
            int* d_ci = hip_alloc_copy(ci);
            T* d_vals = hip_alloc_copy(vals);
            T* d_b = hip_alloc_copy(b_h);
            T* d_inv_d = hip_alloc_copy(inv_diag_h);
            T *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr;
            CHECK_HIP(hipMalloc(&d_x, static_cast<size_t>(n) * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_r, static_cast<size_t>(n) * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_z, static_cast<size_t>(n) * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_p, static_cast<size_t>(n) * sizeof(T)));
            CHECK_HIP(hipMalloc(&d_ap, static_cast<size_t>(n) * sizeof(T)));

            rocsparse_spmat_descr matA;
            rocsparse_dnvec_descr vecP, vecAP;
            CHECK_ROCSPARSE(rocsparse_create_csr_descr(
                &matA, n, n, nnz, d_rp, d_ci, d_vals, rocsparse_indextype_i32,
                rocsparse_indextype_i32, rocsparse_index_base_zero, Tr::sp_dtype));
            CHECK_ROCSPARSE(rocsparse_create_dnvec_descr(&vecP, n, d_p, Tr::sp_dtype));
            CHECK_ROCSPARSE(rocsparse_create_dnvec_descr(&vecAP, n, d_ap, Tr::sp_dtype));

            size_t buf_sz = 0;
            CHECK_ROCSPARSE(spmv_compat(
                sp, rocsparse_operation_none, &one, matA, vecP, &zero, vecAP, Tr::sp_dtype,
                rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_buffer_size, &buf_sz,
                nullptr));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_HIP(hipMalloc(&d_buf, buf_sz));
            CHECK_ROCSPARSE(spmv_compat(
                sp, rocsparse_operation_none, &one, matA, vecP, &zero, vecAP, Tr::sp_dtype,
                rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_preprocess, &buf_sz, d_buf));

            auto run_pcg = [&]() -> int {
                CHECK_HIP(hipMemset(d_x, 0, static_cast<size_t>(n) * sizeof(T)));
                CHECK_HIP(
                    hipMemcpy(d_r, d_b, static_cast<size_t>(n) * sizeof(T), hipMemcpyDeviceToDevice));
                T b_dot = 0;
                CHECK_ROCBLAS(Tr::dot(blas, n, d_b, 1, d_b, 1, &b_dot));
                double tol_sq = Tr::pcg_rtol * Tr::pcg_rtol * static_cast<double>(b_dot);

                // z = D^-1 * r
                CHECK_ROCBLAS(Tr::dgmm(blas, rocblas_side_left, n, 1, d_r, n, d_inv_d, 1, d_z, n));
                CHECK_HIP(
                    hipMemcpy(d_p, d_z, static_cast<size_t>(n) * sizeof(T), hipMemcpyDeviceToDevice));
                T rz = 0;
                CHECK_ROCBLAS(Tr::dot(blas, n, d_r, 1, d_z, 1, &rz));

                int it = 0;
                for (; it < 500; ++it) {
                    CHECK_ROCSPARSE(spmv_compat(
                        sp, rocsparse_operation_none, &one, matA, vecP, &zero, vecAP, Tr::sp_dtype,
                        rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_stage_compute, &buf_sz,
                        d_buf));
                    T pap = 0;
                    CHECK_ROCBLAS(Tr::dot(blas, n, d_p, 1, d_ap, 1, &pap));
                    T alpha = rz / pap;
                    T neg_alpha = -alpha;
                    CHECK_ROCBLAS(Tr::axpy(blas, n, &alpha, d_p, 1, d_x, 1));
                    CHECK_ROCBLAS(Tr::axpy(blas, n, &neg_alpha, d_ap, 1, d_r, 1));

                    if ((it + 1) % 10 == 0) {
                        T rr = 0;
                        CHECK_ROCBLAS(Tr::dot(blas, n, d_r, 1, d_r, 1, &rr));
                        if (static_cast<double>(rr) <= tol_sq) {
                            ++it;
                            break;
                        }
                    }

                    CHECK_ROCBLAS(
                        Tr::dgmm(blas, rocblas_side_left, n, 1, d_r, n, d_inv_d, 1, d_z, n));
                    T rz_new = 0;
                    CHECK_ROCBLAS(Tr::dot(blas, n, d_r, 1, d_z, 1, &rz_new));
                    T beta = rz_new / rz;
                    CHECK_ROCBLAS(Tr::scal(blas, n, &beta, d_p, 1));
                    CHECK_ROCBLAS(Tr::axpy(blas, n, &one, d_z, 1, d_p, 1));
                    rz = rz_new;
                }
                CHECK_HIP(hipDeviceSynchronize());
                return it;
            };

            int iters = run_pcg();
            std::vector<double> times;
            for (int r = 0; r < 3; ++r) {
                auto t0 = Clock::now();
                iters = run_pcg();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            rocsparse_destroy_spmat_descr(matA);
            rocsparse_destroy_dnvec_descr(vecP);
            rocsparse_destroy_dnvec_descr(vecAP);
            if (d_buf) hip_free_safe(d_buf);
            hip_free_safe(d_rp);
            hip_free_safe(d_ci);
            hip_free_safe(d_vals);
            hip_free_safe(d_b);
            hip_free_safe(d_inv_d);
            hip_free_safe(d_x);
            hip_free_safe(d_r);
            hip_free_safe(d_z);
            hip_free_safe(d_p);
            hip_free_safe(d_ap);

            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, std::nullopt, iters);
        });
        cross_hw::record_and_print(table, "pcg_jacobi_2d_256", prec, cell);
    }

    // 12. batched_gemm_4096x16
    if (cli.should_run("batched_gemm_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096;
            const int n = 16;
            const rocblas_stride stride = static_cast<rocblas_stride>(n) * n;
            auto a_h = cross_hw::make_batched_rect<T>(batch, n, n, 201);
            auto b_h = cross_hw::make_batched_rect<T>(batch, n, n, 307);
            T* d_a = hip_alloc_copy(a_h);
            T* d_b = hip_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_HIP(hipMalloc(&d_c, static_cast<size_t>(batch) * n * n * sizeof(T)));

            CHECK_ROCBLAS(Tr::gemm_strided_batched(blas, rocblas_operation_none,
                                                   rocblas_operation_none, n, n, n, &one, d_a, n,
                                                   stride, d_b, n, stride, &zero, d_c, n, stride,
                                                   batch));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_ROCBLAS(Tr::gemm_strided_batched(blas, rocblas_operation_none,
                                                       rocblas_operation_none, n, n, n, &one, d_a,
                                                       n, stride, d_b, n, stride, &zero, d_c, n,
                                                       stride, batch));
                CHECK_HIP(hipDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            hip_free_safe(d_a);
            hip_free_safe(d_b);
            hip_free_safe(d_c);
            double s = cross_hw::median_secs(times);
            double gf = (double(batch) * 2.0 * double(n) * double(n) * double(n)) / s / 1e9;
            return CellResult::ok(s * 1e3, gf);
        });
        cross_hw::record_and_print(table, "batched_gemm_4096x16", prec, cell);
    }
}

static void run_suitesparse_cpu(const CliArgs& cli, ResultTable& table) {
    using Clock = std::chrono::steady_clock;
    for (const auto& wid : cross_hw::all_workload_ids()) {
        if (!cli.should_run(wid)) continue;
        if (wid != "sparse_cholesky_2d_128") {
            cross_hw::record_and_print(
                table, wid, "f32",
                CellResult::unsupported("SuiteSparse CHOLMOD is a CPU sparse direct Cholesky solver only"));
            cross_hw::record_and_print(
                table, wid, "f64",
                CellResult::unsupported("SuiteSparse CHOLMOD is a CPU sparse direct Cholesky solver only"));
            continue;
        }
        cross_hw::record_and_print(
            table, wid, "f32",
            CellResult::unsupported("SuiteSparse CHOLMOD supports f64 (double precision) only"));

#ifdef HAVE_CHOLMOD
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<double> vals;
            cross_hw::build_poisson_2d<double>(128, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());

            cholmod_common cm;
            cholmod_start(&cm);
            cm.nmethods = 1;
            cm.method[0].ordering = CHOLMOD_AMD;

            // Symmetric matrix: CSR == CSC; store lower triangle (stype = -1)
            cholmod_sparse* A = cholmod_allocate_sparse(
                static_cast<size_t>(n), static_cast<size_t>(n), static_cast<size_t>(nnz),
                1, 1, -1, CHOLMOD_REAL, &cm);
            int* Ap = static_cast<int*>(A->p);
            int* Ai = static_cast<int*>(A->i);
            double* Ax = static_cast<double*>(A->x);
            int pos = 0;
            for (int col = 0; col < n; ++col) {
                Ap[col] = pos;
                for (int k = rp[col]; k < rp[col + 1]; ++k) {
                    if (ci[k] >= col) {
                        Ai[pos] = ci[k];
                        Ax[pos] = vals[k];
                        ++pos;
                    }
                }
            }
            Ap[n] = pos;

            cholmod_dense* B = cholmod_allocate_dense(
                static_cast<size_t>(n), 1, static_cast<size_t>(n), CHOLMOD_REAL, &cm);
            double* Bx = static_cast<double*>(B->x);
            for (int i = 0; i < n; ++i) Bx[i] = cross_hw::det_val(static_cast<uint64_t>(i) + 99);

            cholmod_factor* L = cholmod_analyze(A, &cm);
            cholmod_factorize(A, L, &cm);
            cholmod_dense* X = cholmod_solve(CHOLMOD_A, L, B, &cm);
            cholmod_free_dense(&X, &cm);

            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                auto t0 = Clock::now();
                cholmod_factorize(A, L, &cm);
                cholmod_dense* Xi = cholmod_solve(CHOLMOD_A, L, B, &cm);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                cholmod_free_dense(&Xi, &cm);
            }

            cholmod_free_factor(&L, &cm);
            cholmod_free_dense(&B, &cm);
            cholmod_free_sparse(&A, &cm);
            cholmod_finish(&cm);

            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, std::nullopt, std::nullopt,
                                  "CPU AMD supernodal reference");
        });
        cross_hw::record_and_print(table, wid, "f64", cell);
#else
        cross_hw::record_and_print(
            table, wid, "f64",
            CellResult::unavailable("Built without -DHAVE_CHOLMOD / libsuitesparse-dev"));
#endif
    }
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);
    if (cli.mode.empty()) cli.mode = "rocm";

    ResultTable table;
    if (cli.mode == "suitesparse") {
        std::printf("=== Native CPU Reference: SuiteSparse CHOLMOD ===\n");
        run_suitesparse_cpu(cli, table);
        cross_hw::write_json_result(cli.json_path, "native_suitesparse_cpu",
                                    "Native SuiteSparse CHOLMOD (CPU)", "native", "cpu",
                                    "suitesparse", table);
        return 0;
    }

    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("=== Native AMD ROCm baseline (rocBLAS/rocSPARSE/rocSOLVER) on %s ===\n",
                prop.name);

    rocblas_handle blas = nullptr;
    rocsparse_handle sp = nullptr;
    CHECK_ROCBLAS(rocblas_create_handle(&blas));
    CHECK_ROCSPARSE(rocsparse_create_handle(&sp));

    run_rocm_precision<float>(blas, sp, cli, table);
    run_rocm_precision<double>(blas, sp, cli, table);

    cross_hw::write_json_result(cli.json_path, "native_rocm",
                                "Native AMD ROCm (rocBLAS/rocSPARSE/rocSOLVER)", "native", "gpu",
                                "rocm", table);

    rocsparse_destroy_handle(sp);
    rocblas_destroy_handle(blas);
    return 0;
}
