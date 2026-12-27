// Native NVIDIA cuBLAS + cuSOLVER reference benchmark for `libresparse`.
//
// Compiles cleanly with g++ 15+ without nvcc:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
//       benches/dense_blas_cholesky_qr_cuda_baseline.cpp -lcudart -lcublas -lcusolver \
//       -o target/dense_blas_cholesky_qr_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//       ./target/dense_blas_cholesky_qr_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t err = (call);                                                                 \
        if (err != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err));                                                \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CUBLAS(call)                                                                        \
    do {                                                                                          \
        cublasStatus_t st = (call);                                                               \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                        \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st);        \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CUSOLVER(call)                                                                      \
    do {                                                                                          \
        cusolverStatus_t st = (call);                                                             \
        if (st != CUSOLVER_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)st);      \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

template <typename T>
static std::vector<T> build_dense(int nrows, int ncols, size_t seed) {
    std::vector<T> out((size_t)nrows * ncols);
    for (int col = 0; col < ncols; ++col) {
        for (int row = 0; row < nrows; ++row) {
            size_t idx = (size_t)row + (size_t)col * nrows + seed;
            double v = double((idx * 17 + 3) % 97) / 97.0 - 0.5;
            out[(size_t)row + (size_t)col * nrows] = static_cast<T>(v);
        }
    }
    return out;
}

template <typename T>
static std::vector<T> build_spd(int n) {
    std::vector<T> out((size_t)n * n, T(0));
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            double val = (row == col) ? (double(n) + 4.0)
                                      : (0.25 / (1.0 + double(std::abs(row - col))));
            out[(size_t)row + (size_t)col * n] = static_cast<T>(val);
        }
    }
    return out;
}

template <typename T>
static std::vector<T> build_lower_tri(int n) {
    std::vector<T> out((size_t)n * n, T(0));
    double scale = 0.25 / std::sqrt(double(n));
    for (int col = 0; col < n; ++col) {
        for (int row = col; row < n; ++row) {
            double val = (row == col)
                             ? (2.0 + double(row % 7) * 0.1)
                             : (scale * (double((row * 13 + col * 7) % 53) / 53.0 - 0.5));
            out[(size_t)row + (size_t)col * n] = static_cast<T>(val);
        }
    }
    return out;
}

// Type-dispatched cuBLAS / cuSOLVER wrappers
template <typename T>
struct NativeOps;

template <>
struct NativeOps<double> {
    static constexpr const char* name = "f64";

    static void gemv(cublasHandle_t h, cublasOperation_t op, int m, int n, const double* alpha,
                     const double* a, int lda, const double* x, const double* beta, double* y) {
        CHECK_CUBLAS(cublasDgemv(h, op, m, n, alpha, a, lda, x, 1, beta, y, 1));
    }

    static void gemm(cublasHandle_t h, cublasOperation_t opa, cublasOperation_t opb, int m, int n,
                     int k, const double* alpha, const double* a, int lda, const double* b,
                     int ldb, const double* beta, double* c, int ldc) {
        CHECK_CUBLAS(cublasDgemm(h, opa, opb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc));
    }

    static void syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op, int n, int k,
                     const double* alpha, const double* a, int lda, const double* beta, double* c,
                     int ldc) {
        CHECK_CUBLAS(cublasDsyrk(h, uplo, op, n, k, alpha, a, lda, beta, c, ldc));
    }

    static void trsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                     cublasOperation_t op, cublasDiagType_t diag, int m, int n,
                     const double* alpha, const double* a, int lda, double* b, int ldb) {
        CHECK_CUBLAS(cublasDtrsm(h, side, uplo, op, diag, m, n, alpha, a, lda, b, ldb));
    }

    static int potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* a, int lda) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDpotrf_bufferSize(h, uplo, n, a, lda, &lwork));
        return lwork;
    }

    static void potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* a, int lda,
                      double* work, int lwork, int* info) {
        CHECK_CUSOLVER(cusolverDnDpotrf(h, uplo, n, a, lda, work, lwork, info));
    }

    static void potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs,
                      const double* a, int lda, double* b, int ldb, int* info) {
        CHECK_CUSOLVER(cusolverDnDpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info));
    }

    static int geqrf_buf(cusolverDnHandle_t h, int m, int n, double* a, int lda) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDgeqrf_bufferSize(h, m, n, a, lda, &lwork));
        return lwork;
    }

    static void geqrf(cusolverDnHandle_t h, int m, int n, double* a, int lda, double* tau,
                      double* work, int lwork, int* info) {
        CHECK_CUSOLVER(cusolverDnDgeqrf(h, m, n, a, lda, tau, work, lwork, info));
    }

    static int ormqr_buf(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans,
                         int m, int n, int k, const double* a, int lda, const double* tau,
                         const double* c, int ldc) {
        int lwork = 0;
        CHECK_CUSOLVER(
            cusolverDnDormqr_bufferSize(h, side, trans, m, n, k, a, lda, tau, c, ldc, &lwork));
        return lwork;
    }

    static void ormqr(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, int m,
                      int n, int k, const double* a, int lda, const double* tau, double* c,
                      int ldc, double* work, int lwork, int* info) {
        CHECK_CUSOLVER(
            cusolverDnDormqr(h, side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info));
    }
};

template <>
struct NativeOps<float> {
    static constexpr const char* name = "f32";

    static void gemv(cublasHandle_t h, cublasOperation_t op, int m, int n, const float* alpha,
                     const float* a, int lda, const float* x, const float* beta, float* y) {
        CHECK_CUBLAS(cublasSgemv(h, op, m, n, alpha, a, lda, x, 1, beta, y, 1));
    }

    static void gemm(cublasHandle_t h, cublasOperation_t opa, cublasOperation_t opb, int m, int n,
                     int k, const float* alpha, const float* a, int lda, const float* b, int ldb,
                     const float* beta, float* c, int ldc) {
        CHECK_CUBLAS(cublasSgemm(h, opa, opb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc));
    }

    static void syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op, int n, int k,
                     const float* alpha, const float* a, int lda, const float* beta, float* c,
                     int ldc) {
        CHECK_CUBLAS(cublasSsyrk(h, uplo, op, n, k, alpha, a, lda, beta, c, ldc));
    }

    static void trsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                     cublasOperation_t op, cublasDiagType_t diag, int m, int n, const float* alpha,
                     const float* a, int lda, float* b, int ldb) {
        CHECK_CUBLAS(cublasStrsm(h, side, uplo, op, diag, m, n, alpha, a, lda, b, ldb));
    }

    static int potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* a, int lda) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnSpotrf_bufferSize(h, uplo, n, a, lda, &lwork));
        return lwork;
    }

    static void potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* a, int lda,
                      float* work, int lwork, int* info) {
        CHECK_CUSOLVER(cusolverDnSpotrf(h, uplo, n, a, lda, work, lwork, info));
    }

    static void potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const float* a,
                      int lda, float* b, int ldb, int* info) {
        CHECK_CUSOLVER(cusolverDnSpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info));
    }

    static int geqrf_buf(cusolverDnHandle_t h, int m, int n, float* a, int lda) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnSgeqrf_bufferSize(h, m, n, a, lda, &lwork));
        return lwork;
    }

    static void geqrf(cusolverDnHandle_t h, int m, int n, float* a, int lda, float* tau,
                      float* work, int lwork, int* info) {
        CHECK_CUSOLVER(cusolverDnSgeqrf(h, m, n, a, lda, tau, work, lwork, info));
    }

    static int ormqr_buf(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans,
                         int m, int n, int k, const float* a, int lda, const float* tau,
                         const float* c, int ldc) {
        int lwork = 0;
        CHECK_CUSOLVER(
            cusolverDnSormqr_bufferSize(h, side, trans, m, n, k, a, lda, tau, c, ldc, &lwork));
        return lwork;
    }

    static void ormqr(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, int m,
                      int n, int k, const float* a, int lda, const float* tau, float* c, int ldc,
                      float* work, int lwork, int* info) {
        CHECK_CUSOLVER(
            cusolverDnSormqr(h, side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info));
    }
};

template <typename T>
static void run_suite(cublasHandle_t blas, cusolverDnHandle_t solver) {
    using Ops = NativeOps<T>;
    using Clock = std::chrono::steady_clock;

    std::printf("\n=== Native cuBLAS + cuSOLVER (%s) ===\n", Ops::name);
    const T one = T(1.0);
    const T zero = T(0.0);
    int* d_info = nullptr;
    CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));

    // ---- GEMV ----
    std::printf("\n--- BLAS-2 gemv (square n x n) ---\n");
    for (int n : {512, 1024, 2048, 4096}) {
        auto h_a = build_dense<T>(n, n, 1);
        auto h_x = build_dense<T>(n, 1, 7);
        T *d_a, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(T), cudaMemcpyHostToDevice));
        double bytes = double((size_t)n * n + 2 * (size_t)n) * sizeof(T);
        int inner = (n >= 4096) ? 10 : 30;

        for (auto [tname, op] : {std::pair{"NoTrans", CUBLAS_OP_N}, std::pair{"Trans  ", CUBLAS_OP_T}}) {
            for (int w = 0; w < 5; ++w) Ops::gemv(blas, op, n, n, &one, d_a, n, d_x, &zero, d_y);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> samples(5);
            for (int s = 0; s < 5; ++s) {
                auto t0 = Clock::now();
                for (int r = 0; r < inner; ++r)
                    Ops::gemv(blas, op, n, n, &one, d_a, n, d_x, &zero, d_y);
                CHECK_CUDA(cudaDeviceSynchronize());
                samples[s] = std::chrono::duration<double>(Clock::now() - t0).count() / inner;
            }
            double med = median(samples);
            std::printf("  gemv %s n=%-5d  %9.2f us  (%6.1f GB/s)\n", tname, n, med * 1e6,
                        (bytes / med) / 1e9);
        }
        cudaFree(d_a);
        cudaFree(d_x);
        cudaFree(d_y);
    }

    // ---- GEMM ----
    std::printf("\n--- BLAS-3 gemm (n x n x n, NoTrans/NoTrans) ---\n");
    for (int n : {256, 512, 1024, 2048}) {
        auto h_a = build_dense<T>(n, n, 11);
        auto h_b = build_dense<T>(n, n, 23);
        T *d_a, *d_b, *d_c;
        size_t sz = (size_t)n * n * sizeof(T);
        CHECK_CUDA(cudaMalloc(&d_a, sz));
        CHECK_CUDA(cudaMalloc(&d_b, sz));
        CHECK_CUDA(cudaMalloc(&d_c, sz));
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), sz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), sz, cudaMemcpyHostToDevice));
        int inner = (n >= 2048) ? 2 : ((n >= 1024) ? 5 : 20);

        for (int w = 0; w < 3; ++w)
            Ops::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a, n, d_b, n, &zero, d_c, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> samples(5);
        for (int s = 0; s < 5; ++s) {
            auto t0 = Clock::now();
            for (int r = 0; r < inner; ++r)
                Ops::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a, n, d_b, n, &zero, d_c,
                          n);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples[s] = std::chrono::duration<double>(Clock::now() - t0).count() / inner;
        }
        double med = median(samples);
        double gflops = (2.0 * double(n) * double(n) * double(n) / med) / 1e9;
        std::printf("  gemm n=%-5d  %9.2f us  (%7.1f GFLOP/s)\n", n, med * 1e6, gflops);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }

    // ---- SYRK ----
    std::printf("\n--- BLAS-3 syrk (Lower, NoTrans, n x n) ---\n");
    for (int n : {256, 512, 1024, 2048}) {
        auto h_a = build_dense<T>(n, n, 31);
        T *d_a, *d_c;
        size_t sz = (size_t)n * n * sizeof(T);
        CHECK_CUDA(cudaMalloc(&d_a, sz));
        CHECK_CUDA(cudaMalloc(&d_c, sz));
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), sz, cudaMemcpyHostToDevice));
        int inner = (n >= 2048) ? 2 : ((n >= 1024) ? 5 : 20);

        for (int w = 0; w < 3; ++w)
            Ops::syrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, d_a, n, &zero, d_c, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> samples(5);
        for (int s = 0; s < 5; ++s) {
            auto t0 = Clock::now();
            for (int r = 0; r < inner; ++r)
                Ops::syrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, d_a, n, &zero, d_c,
                          n);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples[s] = std::chrono::duration<double>(Clock::now() - t0).count() / inner;
        }
        double med = median(samples);
        double gflops = (double(n) * double(n) * double(n) / med) / 1e9;
        std::printf("  syrk n=%-5d  %9.2f us  (%7.1f GFLOP/s)\n", n, med * 1e6, gflops);
        cudaFree(d_a);
        cudaFree(d_c);
    }

    // ---- TRSM ----
    const int nrhs = 64;
    std::printf("\n--- BLAS-3 trsm (Left, Lower, NoTrans, nrhs=64) ---\n");
    for (int n : {256, 512, 1024}) {
        auto h_l = build_lower_tri<T>(n);
        auto h_b = build_dense<T>(n, nrhs, 41);
        T *d_l, *d_b_src, *d_b;
        CHECK_CUDA(cudaMalloc(&d_l, h_l.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b_src, h_b.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_l, h_l.data(), h_l.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_src, h_b.data(), h_b.size() * sizeof(T), cudaMemcpyHostToDevice));

        for (int w = 0; w < 3; ++w) {
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, h_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
            Ops::trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, d_l, n, d_b, n);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> samples(5);
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, h_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            Ops::trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, d_l, n, d_b, n);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples[s] = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        double med = median(samples);
        double gflops = (double(n) * double(n) * double(nrhs) / med) / 1e9;
        std::printf("  trsm n=%-5d nrhs=%d  %9.2f us  (%6.1f GFLOP/s)\n", n, nrhs, med * 1e6,
                    gflops);
        cudaFree(d_l);
        cudaFree(d_b_src);
        cudaFree(d_b);
    }

    // ---- POTRF & POTRS ----
    std::printf("\n--- Cholesky potrf (Lower, device status) & potrs ---\n");
    for (int n : {256, 512, 1024, 2048}) {
        auto h_a = build_spd<T>(n);
        T *d_a_src, *d_a, *d_work;
        size_t sz = (size_t)n * n * sizeof(T);
        CHECK_CUDA(cudaMalloc(&d_a_src, sz));
        CHECK_CUDA(cudaMalloc(&d_a, sz));
        CHECK_CUDA(cudaMemcpy(d_a_src, h_a.data(), sz, cudaMemcpyHostToDevice));
        int lwork = Ops::potrf_buf(solver, CUBLAS_FILL_MODE_LOWER, n, d_a, n);
        CHECK_CUDA(cudaMalloc(&d_work, std::max(lwork, 1) * sizeof(T)));

        for (int w = 0; w < 2; ++w) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sz, cudaMemcpyDeviceToDevice));
            Ops::potrf(solver, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_work, lwork, d_info);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int n_samples = (n >= 2048) ? 3 : 5;
        std::vector<double> samples(n_samples);
        for (int s = 0; s < n_samples; ++s) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sz, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            Ops::potrf(solver, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_work, lwork, d_info);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples[s] = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        double med = median(samples);
        double gflops = ((double(n) * double(n) * double(n) / 3.0) / med) / 1e9;
        std::printf("  potrf n=%-5d          %9.2f us  (%6.1f GFLOP/s)\n", n, med * 1e6, gflops);

        if (n <= 1024) {
            auto h_x = build_dense<T>(n, 1, 51);
            T *d_x_src, *d_x;
            CHECK_CUDA(cudaMalloc(&d_x_src, h_x.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_x_src, h_x.data(), h_x.size() * sizeof(T), cudaMemcpyHostToDevice));
            for (int w = 0; w < 3; ++w) {
                CHECK_CUDA(cudaMemcpy(d_x, d_x_src, h_x.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                Ops::potrs(solver, CUBLAS_FILL_MODE_LOWER, n, 1, d_a, n, d_x, n, d_info);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> vs(5);
            for (int s = 0; s < 5; ++s) {
                CHECK_CUDA(cudaMemcpy(d_x, d_x_src, h_x.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                Ops::potrs(solver, CUBLAS_FILL_MODE_LOWER, n, 1, d_a, n, d_x, n, d_info);
                CHECK_CUDA(cudaDeviceSynchronize());
                vs[s] = std::chrono::duration<double>(Clock::now() - t0).count();
            }
            std::printf("  potrs_vec n=%-5d      %9.2f us\n", n, median(vs) * 1e6);
            cudaFree(d_x_src);
            cudaFree(d_x);

            auto h_b = build_dense<T>(n, nrhs, 53);
            T *d_b_src, *d_b;
            CHECK_CUDA(cudaMalloc(&d_b_src, h_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_b_src, h_b.data(), h_b.size() * sizeof(T), cudaMemcpyHostToDevice));
            for (int w = 0; w < 3; ++w) {
                CHECK_CUDA(cudaMemcpy(d_b, d_b_src, h_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                Ops::potrs(solver, CUBLAS_FILL_MODE_LOWER, n, nrhs, d_a, n, d_b, n, d_info);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> ms(5);
            for (int s = 0; s < 5; ++s) {
                CHECK_CUDA(cudaMemcpy(d_b, d_b_src, h_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                Ops::potrs(solver, CUBLAS_FILL_MODE_LOWER, n, nrhs, d_a, n, d_b, n, d_info);
                CHECK_CUDA(cudaDeviceSynchronize());
                ms[s] = std::chrono::duration<double>(Clock::now() - t0).count();
            }
            std::printf("  potrs     n=%-5d r=64 %9.2f us\n", n, median(ms) * 1e6);
            cudaFree(d_b_src);
            cudaFree(d_b);
        }
        cudaFree(d_a_src);
        cudaFree(d_a);
        cudaFree(d_work);
    }

    // ---- GEQRF & ORMQR ----
    std::printf("\n--- Householder QR geqrf & ormqr ---\n");
    for (auto [m, n] :
         {std::pair{256, 256}, std::pair{512, 512}, std::pair{1024, 512}, std::pair{1024, 1024}}) {
        auto h_a = build_dense<T>(m, n, 61);
        auto h_c = build_dense<T>(m, nrhs, 71);
        int k = std::min(m, n);
        T *d_a_src, *d_a, *d_tau, *d_c_src, *d_c, *d_work;
        size_t sz_a = h_a.size() * sizeof(T);
        size_t sz_c = h_c.size() * sizeof(T);
        CHECK_CUDA(cudaMalloc(&d_a_src, sz_a));
        CHECK_CUDA(cudaMalloc(&d_a, sz_a));
        CHECK_CUDA(cudaMalloc(&d_tau, (size_t)k * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_c_src, sz_c));
        CHECK_CUDA(cudaMalloc(&d_c, sz_c));
        CHECK_CUDA(cudaMemcpy(d_a_src, h_a.data(), sz_a, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_c_src, h_c.data(), sz_c, cudaMemcpyHostToDevice));

        int lwork_qr = Ops::geqrf_buf(solver, m, n, d_a, m);
        int lwork_orm = Ops::ormqr_buf(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, nrhs, k, d_a, m,
                                       d_tau, d_c, m);
        int lwork = std::max({lwork_qr, lwork_orm, 1});
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));

        for (int w = 0; w < 2; ++w) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sz_a, cudaMemcpyDeviceToDevice));
            Ops::geqrf(solver, m, n, d_a, m, d_tau, d_work, lwork_qr, d_info);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int n_samples = (m >= 1024 && n >= 1024) ? 3 : 5;
        std::vector<double> samples(n_samples);
        for (int s = 0; s < n_samples; ++s) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sz_a, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            Ops::geqrf(solver, m, n, d_a, m, d_tau, d_work, lwork_qr, d_info);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples[s] = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        double med = median(samples);
        double flops = 2.0 * double(m) * double(n) * double(n) -
                       (2.0 / 3.0) * double(n) * double(n) * double(n);
        std::printf("  geqrf %-4dx%-4d         %9.2f us  (%6.1f GFLOP/s)\n", m, n, med * 1e6,
                    (flops / med) / 1e9);

        for (int w = 0; w < 2; ++w) {
            CHECK_CUDA(cudaMemcpy(d_c, d_c_src, sz_c, cudaMemcpyDeviceToDevice));
            Ops::ormqr(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, nrhs, k, d_a, m, d_tau, d_c, m,
                       d_work, lwork_orm, d_info);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> qs(5);
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaMemcpy(d_c, d_c_src, sz_c, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            Ops::ormqr(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, nrhs, k, d_a, m, d_tau, d_c, m,
                       d_work, lwork_orm, d_info);
            CHECK_CUDA(cudaDeviceSynchronize());
            qs[s] = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        std::printf("  ormqr %-4dx%-4d r=64   %9.2f us\n", m, n, median(qs) * 1e6);

        cudaFree(d_a_src);
        cudaFree(d_a);
        cudaFree(d_tau);
        cudaFree(d_c_src);
        cudaFree(d_c);
        cudaFree(d_work);
    }

    cudaFree(d_info);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);

    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSOLVER(cusolverDnCreate(&solver));

    run_suite<double>(blas, solver);
    run_suite<float>(blas, solver);

    cusolverDnDestroy(solver);
    cublasDestroy(blas);
    return 0;
}
