/*
 * Native NVIDIA CUDA (cuBLAS + cuSPARSE + cuSOLVER + optional cuDSS)
 * cross-hardware baseline matching benches/cross_hardware.rs on identical workloads.
 *
 * Build on NVIDIA host with CUDA toolkit:
 *   g++ -O3 -std=c++17 -Wall -Wextra -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
 *     benches/cross_hardware_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver \
 *     [-DHAVE_CUDSS -lcudss] -o target/cross_hardware_cuda_baseline
 *
 * Run:
 *   ./target/cross_hardware_cuda_baseline --json out_cuda.json
 */

#include "cross_hardware_common.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusparse.h>
#ifdef HAVE_CUDSS
#include <cudss.h>
#endif

using cross_hw::CellResult;
using cross_hw::CliArgs;
using cross_hw::ResultTable;

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error: ") +                    \
                                     cudaGetErrorString(_e));                         \
        }                                                                             \
    } while (0)

#define CHECK_CUBLAS(expr)                                                            \
    do {                                                                              \
        cublasStatus_t _e = (expr);                                                   \
        if (_e != CUBLAS_STATUS_SUCCESS) {                                            \
            throw std::runtime_error("cuBLAS error code " +                           \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)

#define CHECK_CUSPARSE(expr)                                                          \
    do {                                                                              \
        cusparseStatus_t _e = (expr);                                                 \
        if (_e != CUSPARSE_STATUS_SUCCESS) {                                          \
            throw std::runtime_error("cuSPARSE error code " +                         \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)

#define CHECK_CUSOLVER(expr)                                                          \
    do {                                                                              \
        cusolverStatus_t _e = (expr);                                                 \
        if (_e != CUSOLVER_STATUS_SUCCESS) {                                          \
            throw std::runtime_error("cuSOLVER error code " +                         \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)

#ifdef HAVE_CUDSS
#define CHECK_CUDSS(expr)                                                             \
    do {                                                                              \
        cudssStatus_t _e = (expr);                                                    \
        if (_e != CUDSS_STATUS_SUCCESS) {                                             \
            throw std::runtime_error("cuDSS error code " +                            \
                                     std::to_string(static_cast<int>(_e)));           \
        }                                                                             \
    } while (0)
#endif

template <typename T>
struct CudaTraits;

template <>
struct CudaTraits<float> {
    static constexpr const char* prec = "f32";
    static constexpr cudaDataType dtype = CUDA_R_32F;
    static constexpr double pcg_rtol = 1e-5;

    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                               int n, int k, const float* alpha, const float* a, int lda,
                               const float* b, int ldb, const float* beta, float* c, int ldc) {
        return cublasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    static cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans,
                               int n, int k, const float* alpha, const float* a, int lda,
                               const float* beta, float* c, int ldc) {
        return cublasSsyrk(h, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* a,
                                      int lda, int* lwork) {
        return cusolverDnSpotrf_bufferSize(h, u, n, a, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* a,
                                  int lda, float* work, int lwork, int* info) {
        return cusolverDnSpotrf(h, u, n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,
                                  const float* a, int lda, float* b, int ldb, int* info) {
        return cusolverDnSpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_buf(cusolverDnHandle_t h, int m, int n, float* a, int lda,
                                      int* lwork) {
        return cusolverDnSgetrf_bufferSize(h, m, n, a, lda, lwork);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, float* a, int lda,
                                  float* work, int* piv, int* info) {
        return cusolverDnSgetrf(h, m, n, a, lda, work, piv, info);
    }
    static cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs,
                                  const float* a, int lda, const int* piv, float* b, int ldb,
                                  int* info) {
        return cusolverDnSgetrs(h, trans, n, nrhs, a, lda, piv, b, ldb, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, float* a, int lda,
                                      int* lwork) {
        return cusolverDnSgeqrf_bufferSize(h, m, n, a, lda, lwork);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, float* a, int lda, float* tau,
                                  float* work, int lwork, int* info) {
        return cusolverDnSgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cublasStatus_t dot(cublasHandle_t h, int n, const float* x, int incx, const float* y,
                              int incy, float* res) {
        return cublasSdot(h, n, x, incx, y, incy, res);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, const float* alpha, const float* x,
                               int incx, float* y, int incy) {
        return cublasSaxpy(h, n, alpha, x, incx, y, incy);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const float* alpha, float* x, int incx) {
        return cublasSscal(h, n, alpha, x, incx);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, cublasSideMode_t side, int m, int n,
                               const float* a, int lda, const float* x, int incx, float* c,
                               int ldc) {
        return cublasSdgmm(h, side, m, n, a, lda, x, incx, c, ldc);
    }
    static cublasStatus_t gemm_strided_batched(cublasHandle_t h, cublasOperation_t ta,
                                               cublasOperation_t tb, int m, int n, int k,
                                               const float* alpha, const float* a, int lda,
                                               long long sa, const float* b, int ldb, long long sb,
                                               const float* beta, float* c, int ldc, long long sc,
                                               int batch) {
        return cublasSgemmStridedBatched(h, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c,
                                         ldc, sc, batch);
    }
};

template <>
struct CudaTraits<double> {
    static constexpr const char* prec = "f64";
    static constexpr cudaDataType dtype = CUDA_R_64F;
    static constexpr double pcg_rtol = 1e-6;

    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                               int n, int k, const double* alpha, const double* a, int lda,
                               const double* b, int ldb, const double* beta, double* c, int ldc) {
        return cublasDgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    static cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans,
                               int n, int k, const double* alpha, const double* a, int lda,
                               const double* beta, double* c, int ldc) {
        return cublasDsyrk(h, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* a,
                                      int lda, int* lwork) {
        return cusolverDnDpotrf_bufferSize(h, u, n, a, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* a,
                                  int lda, double* work, int lwork, int* info) {
        return cusolverDnDpotrf(h, u, n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,
                                  const double* a, int lda, double* b, int ldb, int* info) {
        return cusolverDnDpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_buf(cusolverDnHandle_t h, int m, int n, double* a, int lda,
                                      int* lwork) {
        return cusolverDnDgetrf_bufferSize(h, m, n, a, lda, lwork);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, double* a, int lda,
                                  double* work, int* piv, int* info) {
        return cusolverDnDgetrf(h, m, n, a, lda, work, piv, info);
    }
    static cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs,
                                  const double* a, int lda, const int* piv, double* b, int ldb,
                                  int* info) {
        return cusolverDnDgetrs(h, trans, n, nrhs, a, lda, piv, b, ldb, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, double* a, int lda,
                                      int* lwork) {
        return cusolverDnDgeqrf_bufferSize(h, m, n, a, lda, lwork);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, double* a, int lda,
                                  double* tau, double* work, int lwork, int* info) {
        return cusolverDnDgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cublasStatus_t dot(cublasHandle_t h, int n, const double* x, int incx, const double* y,
                              int incy, double* res) {
        return cublasDdot(h, n, x, incx, y, incy, res);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, const double* alpha, const double* x,
                               int incx, double* y, int incy) {
        return cublasDaxpy(h, n, alpha, x, incx, y, incy);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const double* alpha, double* x, int incx) {
        return cublasDscal(h, n, alpha, x, incx);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, cublasSideMode_t side, int m, int n,
                               const double* a, int lda, const double* x, int incx, double* c,
                               int ldc) {
        return cublasDdgmm(h, side, m, n, a, lda, x, incx, c, ldc);
    }
    static cublasStatus_t gemm_strided_batched(cublasHandle_t h, cublasOperation_t ta,
                                               cublasOperation_t tb, int m, int n, int k,
                                               const double* alpha, const double* a, int lda,
                                               long long sa, const double* b, int ldb, long long sb,
                                               const double* beta, double* c, int ldc, long long sc,
                                               int batch) {
        return cublasDgemmStridedBatched(h, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c,
                                         ldc, sc, batch);
    }
};

template <typename T>
static T* cuda_alloc_copy(const std::vector<T>& h) {
    T* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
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
static void run_cuda_precision(cublasHandle_t blas, cusparseHandle_t sp, cusolverDnHandle_t sol,
                               const CliArgs& cli, ResultTable& table) {
    using Tr = CudaTraits<T>;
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
            T* d_a = cuda_alloc_copy(a_h);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(T)));

            CHECK_CUBLAS(Tr::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a, n, d_b, n,
                                  &zero, d_c, n));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a, n, d_b, n,
                                      &zero, d_c, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_gemm_2048", prec, cell);
    }

    // 2. dense_syrk_2048
    if (cli.should_run("dense_syrk_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 11);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_c = nullptr;
            CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(T)));

            CHECK_CUBLAS(Tr::syrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, d_a, n,
                                  &zero, d_c, n));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::syrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, d_a, n,
                                      &zero, d_c, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a);
            cudaFree(d_c);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_syrk_2048", prec, cell);
    }

    // 3. dense_cholesky_2048
    if (cli.should_run("dense_cholesky_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            const int nrhs = 32;
            auto a_h = cross_hw::make_spd_dense<T>(n);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 33);
            T* d_a_src = cuda_alloc_copy(a_h);
            T* d_b_src = cuda_alloc_copy(b_h);
            T *d_a = nullptr, *d_b = nullptr, *d_work = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, static_cast<size_t>(n) * nrhs * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::potrf_buf(sol, CUBLAS_FILL_MODE_LOWER, n, d_a, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(lwork) * sizeof(T)));

            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                  cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                  cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(Tr::potrf(sol, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_work, lwork, d_info));
            CHECK_CUSOLVER(Tr::potrs(sol, CUBLAS_FILL_MODE_LOWER, n, nrhs, d_a, n, d_b, n, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(
                    Tr::potrf(sol, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_work, lwork, d_info));
                CHECK_CUSOLVER(
                    Tr::potrs(sol, CUBLAS_FILL_MODE_LOWER, n, nrhs, d_a, n, d_b, n, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a_src);
            cudaFree(d_b_src);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_work);
            cudaFree(d_info);
            double s = cross_hw::median_secs(times);
            double flops = double(n) * double(n) * double(n) / 3.0 +
                           2.0 * double(n) * double(n) * double(nrhs);
            return CellResult::ok(s * 1e3, flops / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_cholesky_2048", prec, cell);
    }

    // 4. dense_lu_2048
    if (cli.should_run("dense_lu_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            const int nrhs = 32;
            auto a_h = cross_hw::make_diag_dom_dense<T>(n, 44);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 55);
            T* d_a_src = cuda_alloc_copy(a_h);
            T* d_b_src = cuda_alloc_copy(b_h);
            T *d_a = nullptr, *d_b = nullptr, *d_work = nullptr;
            int *d_piv = nullptr, *d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, static_cast<size_t>(n) * nrhs * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_piv, static_cast<size_t>(n) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::getrf_buf(sol, n, n, d_a, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(lwork) * sizeof(T)));

            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                  cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                  cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(Tr::getrf(sol, n, n, d_a, n, d_work, d_piv, d_info));
            CHECK_CUSOLVER(Tr::getrs(sol, CUBLAS_OP_N, n, nrhs, d_a, n, d_piv, d_b, n, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(Tr::getrf(sol, n, n, d_a, n, d_work, d_piv, d_info));
                CHECK_CUSOLVER(Tr::getrs(sol, CUBLAS_OP_N, n, nrhs, d_a, n, d_piv, d_b, n, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a_src);
            cudaFree(d_b_src);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_work);
            cudaFree(d_piv);
            cudaFree(d_info);
            double s = cross_hw::median_secs(times);
            double flops = 2.0 * double(n) * double(n) * double(n) / 3.0 +
                           2.0 * double(n) * double(n) * double(nrhs);
            return CellResult::ok(s * 1e3, flops / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_lu_2048", prec, cell);
    }

    // 5. dense_qr_2048
    if (cli.should_run("dense_qr_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 66);
            T* d_a_src = cuda_alloc_copy(a_h);
            T *d_a = nullptr, *d_tau = nullptr, *d_work = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::geqrf_buf(sol, n, n, d_a, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(lwork) * sizeof(T)));

            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                  cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(Tr::geqrf(sol, n, n, d_a, n, d_tau, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(Tr::geqrf(sol, n, n, d_a, n, d_tau, d_work, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a_src);
            cudaFree(d_a);
            cudaFree(d_tau);
            cudaFree(d_work);
            cudaFree(d_info);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (4.0 * double(n) * double(n) * double(n) / 3.0) / s / 1e9);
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
            T* d_x = cuda_alloc_copy(x_h);
            T* d_y = cuda_alloc_copy(y_h);
            T out = 0;
            CHECK_CUBLAS(Tr::dot(blas, n, d_x, 1, d_y, 1, &out));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::dot(blas, n, d_x, 1, d_y, 1, &out));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_x);
            cudaFree(d_y);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt,
                                  (2.0 * double(n) * sizeof(T)) / s / 1e9);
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

            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_x = cuda_alloc_copy(x_h);
            T* d_y = nullptr;
            CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(n) * sizeof(T)));

            cusparseSpMatDescr_t matA;
            cusparseDnVecDescr_t vecX, vecY;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, Tr::dtype));

            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                                                   vecX, &zero, vecY, Tr::dtype,
                                                   CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX,
                                        &zero, vecY, Tr::dtype, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX,
                                            &zero, vecY, Tr::dtype, CUSPARSE_SPMV_ALG_DEFAULT,
                                            d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            cusparseDestroySpMat(matA);
            cusparseDestroyDnVec(vecX);
            cusparseDestroyDnVec(vecY);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_x);
            cudaFree(d_y);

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

            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(n) * ncols * sizeof(T)));

            cusparseSpMatDescr_t matA;
            cusparseDnMatDescr_t matB, matC;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, ncols, n, d_b, Tr::dtype, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, ncols, n, d_c, Tr::dtype, CUSPARSE_ORDER_COL));

            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                matB, &zero, matC, Tr::dtype, CUSPARSE_SPMM_ALG_DEFAULT, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
            CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, matB, &zero,
                                        matC, Tr::dtype, CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, matB,
                                            &zero, matC, Tr::dtype, CUSPARSE_SPMM_ALG_DEFAULT,
                                            d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            cusparseDestroySpMat(matA);
            cusparseDestroyDnMat(matB);
            cusparseDestroyDnMat(matC);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_b);
            cudaFree(d_c);

            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(nnz) * double(ncols)) / s / 1e9);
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

            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);

            cusparseSpMatDescr_t matA;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));

            auto run_once = [&]() {
                cusparseSpMatDescr_t matC;
                CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, 0, nullptr, nullptr, nullptr,
                                                 CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                                 CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
                cusparseSpGEMMDescr_t desc;
                CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&desc));

                size_t sz1 = 0, sz2 = 0;
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matA, matA, &zero, matC, Tr::dtype, CUSPARSE_SPGEMM_DEFAULT, desc, &sz1,
                    nullptr));
                void* d_buf1 = nullptr;
                if (sz1 > 0) CHECK_CUDA(cudaMalloc(&d_buf1, sz1));
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matA, matA, &zero, matC, Tr::dtype, CUSPARSE_SPGEMM_DEFAULT, desc, &sz1,
                    d_buf1));

                CHECK_CUSPARSE(cusparseSpGEMM_compute(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matA, matA, &zero, matC, Tr::dtype, CUSPARSE_SPGEMM_DEFAULT, desc, &sz2,
                    nullptr));
                void* d_buf2 = nullptr;
                if (sz2 > 0) CHECK_CUDA(cudaMalloc(&d_buf2, sz2));
                CHECK_CUSPARSE(cusparseSpGEMM_compute(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matA, matA, &zero, matC, Tr::dtype, CUSPARSE_SPGEMM_DEFAULT, desc, &sz2,
                    d_buf2));

                int64_t rows = 0, cols = 0, nnz_c = 0;
                CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &rows, &cols, &nnz_c));
                int *d_c_rp = nullptr, *d_c_ci = nullptr;
                T* d_c_vals = nullptr;
                CHECK_CUDA(cudaMalloc(&d_c_rp, static_cast<size_t>(n + 1) * sizeof(int)));
                CHECK_CUDA(cudaMalloc(&d_c_ci, static_cast<size_t>(nnz_c) * sizeof(int)));
                CHECK_CUDA(cudaMalloc(&d_c_vals, static_cast<size_t>(nnz_c) * sizeof(T)));
                CHECK_CUSPARSE(cusparseCsrSetPointers(matC, d_c_rp, d_c_ci, d_c_vals));
                CHECK_CUSPARSE(cusparseSpGEMM_copy(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matA, matA, &zero, matC, Tr::dtype, CUSPARSE_SPGEMM_DEFAULT, desc));
                CHECK_CUDA(cudaDeviceSynchronize());

                cusparseSpGEMM_destroyDescr(desc);
                cusparseDestroySpMat(matC);
                if (d_buf1) cudaFree(d_buf1);
                if (d_buf2) cudaFree(d_buf2);
                cudaFree(d_c_rp);
                cudaFree(d_c_ci);
                cudaFree(d_c_vals);
            };

            run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                run_once();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            cusparseDestroySpMat(matA);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "csr_spgemm_2d_128", prec, cell);
    }

    // 10. sparse_cholesky_2d_128 (cuDSS if installed)
    if (cli.should_run("sparse_cholesky_2d_128")) {
#ifdef HAVE_CUDSS
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(128, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> b_h(n);
            for (int i = 0; i < n; ++i)
                b_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 99));

            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(n) * sizeof(T)));

            cudssHandle_t handle;
            cudssConfig_t cfg;
            cudssData_t data;
            CHECK_CUDSS(cudssCreate(&handle));
            CHECK_CUDSS(cudssConfigCreate(&cfg));
            CHECK_CUDSS(cudssDataCreate(handle, &data));

            cudssMatrix_t A, B, X;
#if defined(CUDSS_VERSION_MAJOR) && CUDSS_VERSION_MAJOR >= 1
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals,
                                             CUDA_R_32I, CUDA_R_32I, Tr::dtype, CUDSS_MTYPE_SPD,
                                             CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
#else
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals,
                                             CUDA_R_32I, Tr::dtype, CUDSS_MTYPE_SPD,
                                             CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
#endif
            CHECK_CUDSS(cudssMatrixCreateDn(&B, n, 1, n, d_b, Tr::dtype, CUDSS_LAYOUT_COL_MAJOR));
            CHECK_CUDSS(cudssMatrixCreateDn(&X, n, 1, n, d_x, Tr::dtype, CUDSS_LAYOUT_COL_MAJOR));

            CHECK_CUDSS(cudssExecute(handle, CUDSS_PHASE_ANALYSIS, cfg, data, A, X, B));
            CHECK_CUDSS(cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, cfg, data, A, X, B));
            CHECK_CUDSS(cudssExecute(handle, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUDSS(cudssExecute(handle, CUDSS_PHASE_REFACTORIZATION, cfg, data, A, X, B));
                CHECK_CUDSS(cudssExecute(handle, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            cudssMatrixDestroy(A);
            cudssMatrixDestroy(B);
            cudssMatrixDestroy(X);
            cudssDataDestroy(handle, data);
            cudssConfigDestroy(cfg);
            cudssDestroy(handle);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_b);
            cudaFree(d_x);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "sparse_cholesky_2d_128", prec, cell);
#else
        cross_hw::record_and_print(
            table, "sparse_cholesky_2d_128", prec,
            CellResult::unavailable(
                "cuDSS library not installed; standard CUDA toolkit has no built-in GPU sparse direct solver without cuDSS"));
#endif
    }

    // 11. pcg_jacobi_2d_256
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

            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_inv_d = cuda_alloc_copy(inv_diag_h);
            T *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_r, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_z, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_p, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_ap, static_cast<size_t>(n) * sizeof(T)));

            cusparseSpMatDescr_t matA;
            cusparseDnVecDescr_t vecP, vecAP;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecP, n, d_p, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecAP, n, d_ap, Tr::dtype));

            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                                                   vecP, &zero, vecAP, Tr::dtype,
                                                   CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));

            auto run_pcg = [&]() -> int {
                CHECK_CUDA(cudaMemset(d_x, 0, static_cast<size_t>(n) * sizeof(T)));
                CHECK_CUDA(
                    cudaMemcpy(d_r, d_b, static_cast<size_t>(n) * sizeof(T), cudaMemcpyDeviceToDevice));
                T b_dot = 0;
                CHECK_CUBLAS(Tr::dot(blas, n, d_b, 1, d_b, 1, &b_dot));
                double tol_sq = Tr::pcg_rtol * Tr::pcg_rtol * static_cast<double>(b_dot);

                CHECK_CUBLAS(Tr::dgmm(blas, CUBLAS_SIDE_LEFT, n, 1, d_r, n, d_inv_d, 1, d_z, n));
                CHECK_CUDA(
                    cudaMemcpy(d_p, d_z, static_cast<size_t>(n) * sizeof(T), cudaMemcpyDeviceToDevice));
                T rz = 0;
                CHECK_CUBLAS(Tr::dot(blas, n, d_r, 1, d_z, 1, &rz));

                int it = 0;
                for (; it < 500; ++it) {
                    CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                                                vecP, &zero, vecAP, Tr::dtype,
                                                CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
                    T pap = 0;
                    CHECK_CUBLAS(Tr::dot(blas, n, d_p, 1, d_ap, 1, &pap));
                    T alpha = rz / pap;
                    T neg_alpha = -alpha;
                    CHECK_CUBLAS(Tr::axpy(blas, n, &alpha, d_p, 1, d_x, 1));
                    CHECK_CUBLAS(Tr::axpy(blas, n, &neg_alpha, d_ap, 1, d_r, 1));

                    if ((it + 1) % 10 == 0) {
                        T rr = 0;
                        CHECK_CUBLAS(Tr::dot(blas, n, d_r, 1, d_r, 1, &rr));
                        if (static_cast<double>(rr) <= tol_sq) {
                            ++it;
                            break;
                        }
                    }

                    CHECK_CUBLAS(Tr::dgmm(blas, CUBLAS_SIDE_LEFT, n, 1, d_r, n, d_inv_d, 1, d_z, n));
                    T rz_new = 0;
                    CHECK_CUBLAS(Tr::dot(blas, n, d_r, 1, d_z, 1, &rz_new));
                    T beta = rz_new / rz;
                    CHECK_CUBLAS(Tr::scal(blas, n, &beta, d_p, 1));
                    CHECK_CUBLAS(Tr::axpy(blas, n, &one, d_z, 1, d_p, 1));
                    rz = rz_new;
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                return it;
            };

            int iters = run_pcg();
            std::vector<double> times;
            for (int r = 0; r < 3; ++r) {
                auto t0 = Clock::now();
                iters = run_pcg();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }

            cusparseDestroySpMat(matA);
            cusparseDestroyDnVec(vecP);
            cusparseDestroyDnVec(vecAP);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_b);
            cudaFree(d_inv_d);
            cudaFree(d_x);
            cudaFree(d_r);
            cudaFree(d_z);
            cudaFree(d_p);
            cudaFree(d_ap);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3, std::nullopt, std::nullopt,
                                  iters);
        });
        cross_hw::record_and_print(table, "pcg_jacobi_2d_256", prec, cell);
    }

    // 12. batched_gemm_4096x16
    if (cli.should_run("batched_gemm_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096;
            const int n = 16;
            const long long stride = static_cast<long long>(n) * n;
            auto a_h = cross_hw::make_batched_rect<T>(batch, n, n, 201);
            auto b_h = cross_hw::make_batched_rect<T>(batch, n, n, 307);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(batch) * n * n * sizeof(T)));

            CHECK_CUBLAS(Tr::gemm_strided_batched(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                                                  d_a, n, stride, d_b, n, stride, &zero, d_c, n,
                                                  stride, batch));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::gemm_strided_batched(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                                                      d_a, n, stride, d_b, n, stride, &zero, d_c, n,
                                                      stride, batch));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(batch) * 2.0 * double(n) * double(n) * double(n)) /
                                               s / 1e9);
        });
        cross_hw::record_and_print(table, "batched_gemm_4096x16", prec, cell);
    }
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Native NVIDIA CUDA baseline (cuBLAS/cuSPARSE/cuSOLVER) on %s ===\n",
                prop.name);

    cublasHandle_t blas = nullptr;
    cusparseHandle_t sp = nullptr;
    cusolverDnHandle_t sol = nullptr;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));

    ResultTable table;
    run_cuda_precision<float>(blas, sp, sol, cli, table);
    run_cuda_precision<double>(blas, sp, sol, cli, table);

    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    cublasDestroy(blas);

    cross_hw::write_json_result(cli.json_path, "native_cuda",
                                "Native NVIDIA CUDA (cuBLAS/cuSPARSE/cuSOLVER/cuDSS)", "native",
                                "gpu", "cuda", table);
    return 0;
}
