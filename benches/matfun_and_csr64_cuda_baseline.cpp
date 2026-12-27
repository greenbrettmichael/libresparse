// Native NVIDIA CUDA 12.8 (cuBLAS + cuSPARSE INT64 + cuSOLVER + cuDSS 0.7.0)
// Matrix Functions & 64-bit CSR baseline benchmark matching benches/matfun_and_csr64.rs on identical workloads:
// 1. Dense expm (Higham scaling-and-squaring Pade via cuBLAS + cuSOLVER getrf/getrs)
// 2. Dense sqrtm (Denman-Beavers via cuBLAS + cuSOLVER getrf/getrs)
// 3. Dense polar (cuSOLVER gesvd + cuBLAS gemm: U = U_svd * V^T, H = V * Sigma * V^T)
// 4. 64-bit Index (CUSPARSE_INDEX_64I) SpMV, SpMM (k=16), SpGEMM (A*A), SpSV (Lower),
//    plus cuDSS 0.7.0 SPD Cholesky (CUDA_R_64I) on 100x100 and 256x256 2D Laplacians
// 5. Native cudaMemcpyDeviceToDevice vs PCIe Host Round-Trip (DtoH + HtoD) at 1M & 16M
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/matfun_and_csr64_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/matfun_and_csr64_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/matfun_and_csr64_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusolverDn.h>
#include <cusparse.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CHECK_CUBLAS(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUSPARSE(x) do { cusparseStatus_t e = (x); if (e != CUSPARSE_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSPARSE err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUSOLVER(x) do { cusolverStatus_t e = (x); if (e != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUDSS(x) do { cudssStatus_t e = (x); if (e != CUDSS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuDSS err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

static uint64_t splitmix64(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double det_f64(uint64_t seed) {
    double u = double(splitmix64(seed) >> 11) * (1.0 / double(1ULL << 53));
    return 2.0 * u - 1.0;
}

template <typename T>
static std::vector<T> make_expm_matrix(int n, uint64_t seed) {
    double scale = 4.0 / double(n);
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = det_f64(seed + (uint64_t)(r * n + c)) * scale;
            if (r == c) v -= 0.5;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_sqrtm_matrix(int n, uint64_t seed) {
    double scale = 0.4 / std::sqrt(double(n));
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = (r == c) ? (5.0 + 2.0 * double(r) / double(n))
                                : det_f64(seed + (uint64_t)(r * n + c)) * scale;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_polar_matrix(int m, int n, uint64_t seed) {
    double scale = 0.5 / std::sqrt(double(m));
    std::vector<T> a((size_t)m * n, T(0));
    for (int c = 0; c < n; ++c) {
        double col_scale = std::pow(10.0, -double(c) * 2.0 / double(n));
        for (int r = 0; r < m; ++r) {
            double v = det_f64(seed + (uint64_t)(r * n + c)) * scale;
            if (r == c) v += 1.5;
            a[(size_t)c * m + r] = T(v * col_scale);
        }
    }
    return a;
}

template <typename T>
struct Lap2D {
    int64_t n = 0;
    std::vector<int64_t> rp, ci;
    std::vector<T> vals;
    std::vector<int64_t> l_rp, l_ci;
    std::vector<T> l_vals;
    std::vector<int64_t> u_rp, u_ci;
    std::vector<T> u_vals;
};

template <typename T>
static Lap2D<T> make_laplacian_2d(int gx, int gy) {
    Lap2D<T> g;
    g.n = (int64_t)gx * gy;
    g.rp.push_back(0);
    g.l_rp.push_back(0);
    g.u_rp.push_back(0);
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int64_t row = (int64_t)y * gx + x;
            if (y > 0) {
                g.ci.push_back(row - gx); g.vals.push_back(T(-1.0));
                g.l_ci.push_back(row - gx); g.l_vals.push_back(T(-1.0));
            }
            if (x > 0) {
                g.ci.push_back(row - 1); g.vals.push_back(T(-1.0));
                g.l_ci.push_back(row - 1); g.l_vals.push_back(T(-1.0));
            }
            g.ci.push_back(row); g.vals.push_back(T(4.0));
            g.l_ci.push_back(row); g.l_vals.push_back(T(4.0));
            g.u_ci.push_back(row); g.u_vals.push_back(T(4.0));
            if (x + 1 < gx) {
                g.ci.push_back(row + 1); g.vals.push_back(T(-1.0));
                g.u_ci.push_back(row + 1); g.u_vals.push_back(T(-1.0));
            }
            if (y + 1 < gy) {
                g.ci.push_back(row + gx); g.vals.push_back(T(-1.0));
                g.u_ci.push_back(row + gx); g.u_vals.push_back(T(-1.0));
            }
            g.rp.push_back((int64_t)g.ci.size());
            g.l_rp.push_back((int64_t)g.l_ci.size());
            g.u_rp.push_back((int64_t)g.u_ci.size());
        }
    }
    return g;
}

template <typename T> struct Traits;

template <> struct Traits<double> {
    static constexpr const char* name = "f64";
    static constexpr cudaDataType cuda_type = CUDA_R_64F;
    static void gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                     int m, int n, int k, double alpha, const double* A, int lda,
                     const double* B, int ldb, double beta, double* C, int ldc) {
        CHECK_CUBLAS(cublasDgemm(h, ta, tb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
    }
    static void geam(cublasHandle_t h, int m, int n, double alpha, const double* A,
                     double beta, const double* B, double* C) {
        CHECK_CUBLAS(cublasDgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &alpha, A, m, &beta, B, m, C, m));
    }
    static void scal(cublasHandle_t h, int n, double alpha, double* x) {
        CHECK_CUBLAS(cublasDscal(h, n, &alpha, x, 1));
    }
    static void axpy(cublasHandle_t h, int n, double alpha, const double* x, double* y) {
        CHECK_CUBLAS(cublasDaxpy(h, n, &alpha, x, 1, y, 1));
    }
    static double nrm2(cublasHandle_t h, int n, const double* x) {
        double r = 0.0;
        CHECK_CUBLAS(cublasDnrm2(h, n, x, 1, &r));
        return r;
    }
    static int getrf_buf(cusolverDnHandle_t h, int n, double* A) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDgetrf_bufferSize(h, n, n, A, n, &lwork));
        return lwork;
    }
    static void getrf(cusolverDnHandle_t h, int n, double* A, double* work, int* ipiv, int* info) {
        CHECK_CUSOLVER(cusolverDnDgetrf(h, n, n, A, n, work, ipiv, info));
    }
    static void getrs(cusolverDnHandle_t h, int n, int nrhs, const double* A, const int* ipiv,
                      double* B, int* info) {
        CHECK_CUSOLVER(cusolverDnDgetrs(h, CUBLAS_OP_N, n, nrhs, A, n, ipiv, B, n, info));
    }
    static int gesvd_buf(cusolverDnHandle_t h, int m, int n) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDgesvd_bufferSize(h, m, n, &lwork));
        return lwork;
    }
    static void gesvd(cusolverDnHandle_t h, int m, int n, double* A, double* S, double* U,
                      double* VT, double* work, int lwork, double* rwork, int* info) {
        CHECK_CUSOLVER(cusolverDnDgesvd(h, 'S', 'S', m, n, A, m, S, U, m, VT, n, work, lwork, rwork, info));
    }
};

template <> struct Traits<float> {
    static constexpr const char* name = "f32";
    static constexpr cudaDataType cuda_type = CUDA_R_32F;
    static void gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                     int m, int n, int k, float alpha, const float* A, int lda,
                     const float* B, int ldb, float beta, float* C, int ldc) {
        CHECK_CUBLAS(cublasSgemm(h, ta, tb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
    }
    static void geam(cublasHandle_t h, int m, int n, float alpha, const float* A,
                     float beta, const float* B, float* C) {
        CHECK_CUBLAS(cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &alpha, A, m, &beta, B, m, C, m));
    }
    static void scal(cublasHandle_t h, int n, float alpha, float* x) {
        CHECK_CUBLAS(cublasSscal(h, n, &alpha, x, 1));
    }
    static void axpy(cublasHandle_t h, int n, float alpha, const float* x, float* y) {
        CHECK_CUBLAS(cublasSaxpy(h, n, &alpha, x, 1, y, 1));
    }
    static double nrm2(cublasHandle_t h, int n, const float* x) {
        float r = 0.0f;
        CHECK_CUBLAS(cublasSnrm2(h, n, x, 1, &r));
        return (double)r;
    }
    static int getrf_buf(cusolverDnHandle_t h, int n, float* A) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnSgetrf_bufferSize(h, n, n, A, n, &lwork));
        return lwork;
    }
    static void getrf(cusolverDnHandle_t h, int n, float* A, float* work, int* ipiv, int* info) {
        CHECK_CUSOLVER(cusolverDnSgetrf(h, n, n, A, n, work, ipiv, info));
    }
    static void getrs(cusolverDnHandle_t h, int n, int nrhs, const float* A, const int* ipiv,
                      float* B, int* info) {
        CHECK_CUSOLVER(cusolverDnSgetrs(h, CUBLAS_OP_N, n, nrhs, A, n, ipiv, B, n, info));
    }
    static int gesvd_buf(cusolverDnHandle_t h, int m, int n) {
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnSgesvd_bufferSize(h, m, n, &lwork));
        return lwork;
    }
    static void gesvd(cusolverDnHandle_t h, int m, int n, float* A, float* S, float* U,
                      float* VT, float* work, int lwork, float* rwork, int* info) {
        CHECK_CUSOLVER(cusolverDnSgesvd(h, 'S', 'S', m, n, A, m, S, U, m, VT, n, work, lwork, rwork, info));
    }
};

template <typename T>
static void bench_expm(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n) {
    constexpr bool is_f64 = sizeof(T) == 8;
    std::vector<T> a_h = make_expm_matrix<T>(n, 100 + (uint64_t)n);
    std::vector<T> eye_h((size_t)n * n, T(0));
    for (int i = 0; i < n; ++i) eye_h[(size_t)i * n + i] = T(1);

    // Compute exact ||A||_1
    double norm1 = 0.0;
    for (int c = 0; c < n; ++c) {
        double s = 0.0;
        for (int r = 0; r < n; ++r) s += std::abs((double)a_h[(size_t)c * n + r]);
        norm1 = std::max(norm1, s);
    }
    double theta = is_f64 ? 5.371920351148152 : 3.925724783138660;
    int s_sq = (norm1 > theta) ? (int)std::ceil(std::log2(norm1 / theta)) : 0;

    size_t nn = (size_t)n * n;
    T *dA, *dB, *dB2, *dB4, *dB6, *dU, *dV, *dW, *dHi, *dLhs, *dR, *dEye, *dWork;
    int *dIpiv, *dInfo;
    CHECK_CUDA(cudaMalloc(&dA, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB2, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB4, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB6, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dU, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dV, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dHi, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLhs, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dR, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA, a_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye, eye_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n, dLhs);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dB, dA, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        if (s_sq > 0) Traits<T>::scal(cublas, (int)nn, T(std::pow(0.5, s_sq)), dB);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dB, n, T(0), dB2, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dB2, n, T(0), dB4, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dB4, n, T(0), dB6, n);
        if constexpr (is_f64) {
            // [13/13] Pade
            Traits<T>::geam(cublas, n, n, T(1.0 / 64764752532480000.0), dB6, T(16380.0 / 64764752532480000.0), dB4, dHi);
            Traits<T>::axpy(cublas, (int)nn, T(40840800.0 / 64764752532480000.0), dB2, dHi);
            Traits<T>::geam(cublas, n, n, T(33522128640.0 / 64764752532480000.0), dB6, T(10559470521600.0 / 64764752532480000.0), dB4, dW);
            Traits<T>::axpy(cublas, (int)nn, T(1187353796428800.0 / 64764752532480000.0), dB2, dW);
            Traits<T>::axpy(cublas, (int)nn, T(0.5), dEye, dW);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dHi, n, T(1), dW, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW, n, T(0), dU, n);

            Traits<T>::geam(cublas, n, n, T(182.0 / 64764752532480000.0), dB6, T(960960.0 / 64764752532480000.0), dB4, dHi);
            Traits<T>::axpy(cublas, (int)nn, T(1323241920.0 / 64764752532480000.0), dB2, dHi);
            Traits<T>::geam(cublas, n, n, T(670442572800.0 / 64764752532480000.0), dB6, T(129060195264000.0 / 64764752532480000.0), dB4, dV);
            Traits<T>::axpy(cublas, (int)nn, T(7771770303897600.0 / 64764752532480000.0), dB2, dV);
            Traits<T>::axpy(cublas, (int)nn, T(1.0), dEye, dV);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dHi, n, T(1), dV, n);
        } else {
            // [7/7] Pade
            Traits<T>::geam(cublas, n, n, T(1.0 / 17297280.0), dB6, T(1512.0 / 17297280.0), dB4, dW);
            Traits<T>::axpy(cublas, (int)nn, T(277200.0 / 17297280.0), dB2, dW);
            Traits<T>::axpy(cublas, (int)nn, T(0.5), dEye, dW);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW, n, T(0), dU, n);

            Traits<T>::geam(cublas, n, n, T(56.0 / 17297280.0), dB6, T(25200.0 / 17297280.0), dB4, dV);
            Traits<T>::axpy(cublas, (int)nn, T(1995840.0 / 17297280.0), dB2, dV);
            Traits<T>::axpy(cublas, (int)nn, T(1.0), dEye, dV);
        }
        Traits<T>::geam(cublas, n, n, T(1), dV, T(-1), dU, dLhs);
        Traits<T>::geam(cublas, n, n, T(1), dV, T(1), dU, dR);
        Traits<T>::getrf(cusolver, n, dLhs, dWork, dIpiv, dInfo);
        Traits<T>::getrs(cusolver, n, n, dLhs, dIpiv, dR, dInfo);
        for (int k = 0; k < s_sq; ++k) {
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dR, n, dR, n, T(0), dW, n);
            std::swap(dR, dW);
        }
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  expm        n=%4d : %8.3f ms  (s=%d)\n", n, median(ts), s_sq);

    cudaFree(dA); cudaFree(dB); cudaFree(dB2); cudaFree(dB4); cudaFree(dB6);
    cudaFree(dU); cudaFree(dV); cudaFree(dW); cudaFree(dHi); cudaFree(dLhs);
    cudaFree(dR); cudaFree(dEye); cudaFree(dWork); cudaFree(dIpiv); cudaFree(dInfo);
}

template <typename T>
static void bench_sqrtm(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n) {
    constexpr bool is_f64 = sizeof(T) == 8;
    double tol = is_f64 ? 1e-12 : 1e-5;
    std::vector<T> a_h = make_sqrtm_matrix<T>(n, 200 + (uint64_t)n);
    std::vector<T> eye_h((size_t)n * n, T(0));
    for (int i = 0; i < n; ++i) eye_h[(size_t)i * n + i] = T(1);

    size_t nn = (size_t)n * n;
    T *dA, *dY, *dZ, *dYLu, *dZLu, *dYInv, *dZInv, *dYPrev, *dEye, *dWork;
    int *dIpivY, *dIpivZ, *dInfo;
    CHECK_CUDA(cudaMalloc(&dA, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dY, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZ, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYLu, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZLu, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYInv, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZInv, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYPrev, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpivY, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dIpivZ, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA, a_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye, eye_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n, dYLu);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    int last_iters = 0;
    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dY, dA, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(dZ, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int k = 0; k < 40; ++k) {
            last_iters = k + 1;
            CHECK_CUDA(cudaMemcpy(dYLu, dY, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(dZLu, dZ, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrf(cusolver, n, dYLu, dWork, dIpivY, dInfo);
            Traits<T>::getrf(cusolver, n, dZLu, dWork, dIpivZ, dInfo);

            // Compute determinantal gamma from LU diagonals (same as libresparse)
            std::vector<T> y_h(nn), z_h(nn);
            CHECK_CUDA(cudaMemcpy(y_h.data(), dYLu, nn * sizeof(T), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(z_h.data(), dZLu, nn * sizeof(T), cudaMemcpyDeviceToHost));
            double ly = 0.0, lz = 0.0;
            for (int i = 0; i < n; ++i) {
                ly += std::log(std::abs((double)y_h[(size_t)i * n + i]));
                lz += std::log(std::abs((double)z_h[(size_t)i * n + i]));
            }
            double gamma = std::exp(-(ly + lz) / (2.0 * n));

            CHECK_CUDA(cudaMemcpy(dYInv, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(dZInv, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrs(cusolver, n, n, dYLu, dIpivY, dYInv, dInfo);
            Traits<T>::getrs(cusolver, n, n, dZLu, dIpivZ, dZInv, dInfo);

            CHECK_CUDA(cudaMemcpy(dYPrev, dY, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            T c1 = T(0.5 * gamma), c2 = T(0.5 / gamma);
            Traits<T>::geam(cublas, n, n, c1, dYPrev, c2, dZInv, dY);
            Traits<T>::geam(cublas, n, n, c1, dZ, c2, dYInv, dZ);

            Traits<T>::axpy(cublas, (int)nn, T(-1), dY, dYPrev);
            double diff = Traits<T>::nrm2(cublas, (int)nn, dYPrev);
            double ynrm = std::max(Traits<T>::nrm2(cublas, (int)nn, dY), 1e-30);
            if (diff / ynrm <= tol) break;
        }
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  sqrtm       n=%4d : %8.3f ms  (iters=%d)\n", n, median(ts), last_iters);

    cudaFree(dA); cudaFree(dY); cudaFree(dZ); cudaFree(dYLu); cudaFree(dZLu);
    cudaFree(dYInv); cudaFree(dZInv); cudaFree(dYPrev); cudaFree(dEye);
    cudaFree(dWork); cudaFree(dIpivY); cudaFree(dIpivZ); cudaFree(dInfo);
}

template <typename T>
static void bench_polar_svd(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int m, int n) {
    std::vector<T> a_h = make_polar_matrix<T>(m, n, 300 + (uint64_t)m);
    T *dA0, *dA, *dS, *dU, *dVT, *dUpol, *dHpol, *dWork, *dRwork;
    int *dInfo;
    CHECK_CUDA(cudaMalloc(&dA0, (size_t)m * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dA, (size_t)m * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dS, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dU, (size_t)m * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dVT, (size_t)n * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dUpol, (size_t)m * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dHpol, (size_t)n * n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dRwork, std::max(1, n) * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA0, a_h.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::gesvd_buf(cusolver, m, n);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dA, dA0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
        Traits<T>::gesvd(cusolver, m, n, dA, dS, dU, dVT, dWork, lwork, dRwork, dInfo);
        // U_polar = U_svd * VT
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, T(1), dU, m, dVT, n, T(0), dUpol, m);
        // H_polar = U_polar^T * A0
        Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m, T(1), dUpol, m, dA0, m, T(0), dHpol, n);
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  polar (SVD) %3dx%-3d : %8.3f ms\n", m, n, median(ts));

    cudaFree(dA0); cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT);
    cudaFree(dUpol); cudaFree(dHpol); cudaFree(dWork); cudaFree(dRwork); cudaFree(dInfo);
}

template <typename T>
static void bench_csr64(cusparseHandle_t cusparse, cudssHandle_t cudss, int gx, int gy) {
    auto g = make_laplacian_2d<T>(gx, gy);
    int64_t n = g.n;
    int64_t nnz = (int64_t)g.vals.size();
    int64_t l_nnz = (int64_t)g.l_vals.size();

    int64_t *dRp, *dCi, *dLRp, *dLCi;
    T *dVal, *dLVal, *dX, *dY;
    CHECK_CUDA(cudaMalloc(&dRp, (n + 1) * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dCi, nnz * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dVal, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLRp, (n + 1) * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dLCi, l_nnz * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dLVal, l_nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dX, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dY, n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(dRp, g.rp.data(), (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dCi, g.ci.data(), nnz * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVal, g.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dLRp, g.l_rp.data(), (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dLCi, g.l_ci.data(), l_nnz * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dLVal, g.l_vals.data(), l_nnz * sizeof(T), cudaMemcpyHostToDevice));

    std::vector<T> x_h(n);
    for (int64_t i = 0; i < n; ++i) x_h[i] = T(1.0 + 0.001 * double(i % 97));
    CHECK_CUDA(cudaMemcpy(dX, x_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(dY, 0, n * sizeof(T)));

    cusparseSpMatDescr_t matA, matL;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, dRp, dCi, dVal,
        CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::cuda_type));
    CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, l_nnz, dLRp, dLCi, dLVal,
        CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::cuda_type));
    cusparseFillMode_t fillL = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diagNU = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fillL, sizeof(fillL)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diagNU, sizeof(diagNU)));

    cusparseDnVecDescr_t vecX, vecY;
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, dX, Traits<T>::cuda_type));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, dY, Traits<T>::cuda_type));

    // 1. SpMV (INT64)
    T alpha = T(1), beta = T(0);
    size_t bufSz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecX, &beta, vecY, Traits<T>::cuda_type, CUSPARSE_SPMV_CSR_ALG1, &bufSz));
    void* dBuf = nullptr;
    CHECK_CUDA(cudaMalloc(&dBuf, std::max((size_t)1, bufSz)));
    for (int w = 0; w < 3; ++w)
        CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, vecX, &beta, vecY, Traits<T>::cuda_type, CUSPARSE_SPMV_CSR_ALG1, dBuf));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 7; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, vecX, &beta, vecY, Traits<T>::cuda_type, CUSPARSE_SPMV_CSR_ALG1, dBuf));
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    double spmv_us = median(ts) * 1e3;
    cudaFree(dBuf);

    // 2. SpMM (INT64, k = 16)
    int64_t k_rhs = 16;
    T *dBmat, *dCmat;
    CHECK_CUDA(cudaMalloc(&dBmat, n * k_rhs * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dCmat, n * k_rhs * sizeof(T)));
    CHECK_CUDA(cudaMemset(dBmat, 0, n * k_rhs * sizeof(T)));
    CHECK_CUDA(cudaMemset(dCmat, 0, n * k_rhs * sizeof(T)));
    cusparseDnMatDescr_t matB, matC;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, k_rhs, n, dBmat, Traits<T>::cuda_type, CUSPARSE_ORDER_COL));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, k_rhs, n, dCmat, Traits<T>::cuda_type, CUSPARSE_ORDER_COL));
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, Traits<T>::cuda_type, CUSPARSE_SPMM_ALG_DEFAULT, &bufSz));
    CHECK_CUDA(cudaMalloc(&dBuf, std::max((size_t)1, bufSz)));
    for (int w = 0; w < 3; ++w)
        CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, Traits<T>::cuda_type, CUSPARSE_SPMM_ALG_DEFAULT, dBuf));
    CHECK_CUDA(cudaDeviceSynchronize());
    ts.clear();
    for (int it = 0; it < 7; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, Traits<T>::cuda_type, CUSPARSE_SPMM_ALG_DEFAULT, dBuf));
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    double spmm_us = median(ts) * 1e3;
    cudaFree(dBuf);
    cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
    cudaFree(dBmat); cudaFree(dCmat);

    // 3. SpGEMM (INT64, A * A) — note: cuSPARSE 12.8 SpGEMM only supports 32-bit indices!
    double spgemm_ms = -1.0;
    {
        cusparseSpMatDescr_t matOut;
        CHECK_CUSPARSE(cusparseCreateCsr(&matOut, n, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::cuda_type));
        cusparseSpGEMMDescr_t desc;
        CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&desc));
        size_t sz1 = 0;
        cusparseStatus_t st = cusparseSpGEMM_workEstimation(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, matOut,
            Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, desc, &sz1, nullptr);
        cusparseSpGEMM_destroyDescr(desc);
        cusparseDestroySpMat(matOut);
        if (st == CUSPARSE_STATUS_SUCCESS) {
            auto run_spgemm_once = [&]() {
                cusparseSpMatDescr_t mOut;
                CHECK_CUSPARSE(cusparseCreateCsr(&mOut, n, n, 0, nullptr, nullptr, nullptr,
                    CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::cuda_type));
                cusparseSpGEMMDescr_t d2;
                CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&d2));
                size_t s1 = 0, s2 = 0;
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, mOut,
                    Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, d2, &s1, nullptr));
                void* b1 = nullptr; CHECK_CUDA(cudaMalloc(&b1, std::max((size_t)1, s1)));
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, mOut,
                    Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, d2, &s1, b1));
                CHECK_CUSPARSE(cusparseSpGEMM_compute(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, mOut,
                    Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, d2, &s2, nullptr));
                void* b2 = nullptr; CHECK_CUDA(cudaMalloc(&b2, std::max((size_t)1, s2)));
                CHECK_CUSPARSE(cusparseSpGEMM_compute(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, mOut,
                    Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, d2, &s2, b2));
                int64_t cr, cc, cnnz;
                CHECK_CUSPARSE(cusparseSpMatGetSize(mOut, &cr, &cc, &cnnz));
                int64_t *dCRp, *dCCi; T *dCVal;
                CHECK_CUDA(cudaMalloc(&dCRp, (n + 1) * sizeof(int64_t)));
                CHECK_CUDA(cudaMalloc(&dCCi, cnnz * sizeof(int64_t)));
                CHECK_CUDA(cudaMalloc(&dCVal, cnnz * sizeof(T)));
                CHECK_CUSPARSE(cusparseCsrSetPointers(mOut, dCRp, dCCi, dCVal));
                CHECK_CUSPARSE(cusparseSpGEMM_copy(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matA, &beta, mOut,
                    Traits<T>::cuda_type, CUSPARSE_SPGEMM_DEFAULT, d2));
                CHECK_CUDA(cudaDeviceSynchronize());
                cusparseSpGEMM_destroyDescr(d2);
                cusparseDestroySpMat(mOut);
                cudaFree(b1); cudaFree(b2); cudaFree(dCRp); cudaFree(dCCi); cudaFree(dCVal);
            };
            run_spgemm_once();
            ts.clear();
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                run_spgemm_once();
                ts.push_back(elapsed_ms(t0));
            }
            spgemm_ms = median(ts);
        }
    }

    // 4. SpSV (INT64, Lower)
    double sptrsv_us = -1.0;
    {
        cusparseSpSVDescr_t spsvDescr;
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvDescr));
        cusparseStatus_t st = cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matL, vecX, vecY, Traits<T>::cuda_type, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr, &bufSz);
        if (st == CUSPARSE_STATUS_SUCCESS) {
            CHECK_CUDA(cudaMalloc(&dBuf, std::max((size_t)1, bufSz)));
            CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matL, vecX, vecY, Traits<T>::cuda_type, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr, dBuf));
            for (int w = 0; w < 3; ++w)
                CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matL, vecX, vecY, Traits<T>::cuda_type, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.clear();
            for (int it = 0; it < 7; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matL, vecX, vecY, Traits<T>::cuda_type, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(elapsed_ms(t0));
            }
            sptrsv_us = median(ts) * 1e3;
            cudaFree(dBuf);
        }
        cusparseSpSV_destroyDescr(spsvDescr);
    }

    // 5. cuDSS 0.7.0 SPD Cholesky (CUDA_R_64I upper triangle)
    int64_t u_nnz = (int64_t)g.u_vals.size();
    int64_t *dURp, *dUCi; T *dUVal;
    CHECK_CUDA(cudaMalloc(&dURp, (n + 1) * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dUCi, u_nnz * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dUVal, u_nnz * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(dURp, g.u_rp.data(), (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dUCi, g.u_ci.data(), u_nnz * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dUVal, g.u_vals.data(), u_nnz * sizeof(T), cudaMemcpyHostToDevice));

    cudssConfig_t cfg; cudssData_t data;
    CHECK_CUDSS(cudssConfigCreate(&cfg));
    CHECK_CUDSS(cudssDataCreate(cudss, &data));
    cudssMatrix_t cmA = nullptr, cmB = nullptr, cmX = nullptr;
    double cudss_fac_ms = -1.0, cudss_sol_ms = -1.0;
    cudssStatus_t cst = cudssMatrixCreateCsr(&cmA, n, n, u_nnz, dURp, nullptr, dUCi, dUVal,
        CUDA_R_64I, Traits<T>::cuda_type, CUDSS_MTYPE_SPD, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO);
    if (cst == CUDSS_STATUS_SUCCESS) {
        CHECK_CUDSS(cudssMatrixCreateDn(&cmB, n, 1, n, dX, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&cmX, n, 1, n, dY, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));

        cst = cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cmA, cmX, cmB);
        if (cst == CUDSS_STATUS_SUCCESS) {
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cmA, cmX, cmB));
            CHECK_CUDA(cudaDeviceSynchronize());

            ts.clear();
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, cmA, cmX, cmB));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(elapsed_ms(t0));
            }
            cudss_fac_ms = median(ts);

            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cmA, cmX, cmB));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.clear();
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cmA, cmX, cmB));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(elapsed_ms(t0));
            }
            cudss_sol_ms = median(ts);
        }
    }

    printf("  %dx%d (n=%6lld, nnz=%6lld) INT64 SpMV   : %7.3f us\n", gx, gy, (long long)n, (long long)nnz, spmv_us);
    printf("  %dx%d (k=16)             INT64 SpMM   : %7.3f us\n", gx, gy, spmm_us);
    if (spgemm_ms >= 0.0)
        printf("  %dx%d (A*A)              INT64 SpGEMM : %7.3f ms\n", gx, gy, spgemm_ms);
    else
        printf("  %dx%d (A*A)              INT64 SpGEMM : UNSUPPORTED (cuSPARSE 12.8 32-bit only)\n", gx, gy);
    if (sptrsv_us >= 0.0)
        printf("  %dx%d (Lower)            INT64 SpSV   : %7.3f us\n", gx, gy, sptrsv_us);
    else
        printf("  %dx%d (Lower)            INT64 SpSV   : UNSUPPORTED\n", gx, gy);
    if (cudss_fac_ms >= 0.0) {
        printf("  %dx%d (cuDSS INT64)      Chol Factor  : %7.3f ms\n", gx, gy, cudss_fac_ms);
        printf("  %dx%d (cuDSS INT64)      Chol Solve   : %7.3f ms\n", gx, gy, cudss_sol_ms);
    } else {
        printf("  %dx%d (cuDSS INT64)      Chol         : UNSUPPORTED\n", gx, gy);
    }

    if (cmA) cudssMatrixDestroy(cmA);
    if (cmB) cudssMatrixDestroy(cmB);
    if (cmX) cudssMatrixDestroy(cmX);
    cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
    cudaFree(dURp); cudaFree(dUCi); cudaFree(dUVal);
    cusparseDestroySpMat(matA); cusparseDestroySpMat(matL);
    cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
    cudaFree(dRp); cudaFree(dCi); cudaFree(dVal);
    cudaFree(dLRp); cudaFree(dLCi); cudaFree(dLVal);
    cudaFree(dX); cudaFree(dY);
}

template <typename T>
static void bench_d2d_vs_host() {
    printf("\n[Pillar 3] Native cudaMemcpyDtoD vs PCIe Host Round-Trip (%s)\n", Traits<T>::name);
    for (size_t n : {(size_t)1000000, (size_t)16000000}) {
        size_t bytes = n * sizeof(T);
        double mb = double(bytes) / (1024.0 * 1024.0);
        void *d1, *d2;
        CHECK_CUDA(cudaMalloc(&d1, bytes));
        CHECK_CUDA(cudaMalloc(&d2, bytes));
        CHECK_CUDA(cudaMemset(d1, 0, bytes));
        std::vector<uint8_t> host_buf(bytes);

        CHECK_CUDA(cudaMemcpy(d2, d1, bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ts;
        for (int it = 0; it < 7; ++it) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            CHECK_CUDA(cudaMemcpy(d2, d1, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.push_back(elapsed_ms(t0));
        }
        double d2d_ms = median(ts);
        double d2d_gbps = (2.0 * double(bytes)) / (d2d_ms * 1e6);

        ts.clear();
        for (int it = 0; it < 5; ++it) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            CHECK_CUDA(cudaMemcpy(host_buf.data(), d1, bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(d2, host_buf.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.push_back(elapsed_ms(t0));
        }
        double host_ms = median(ts);
        printf("  n=%8zu (%6.1f MB) | D2D: %6.3f ms (%6.1f GB/s) | Host RT: %6.3f ms | D2D vs Host RT: %5.1fx\n",
               n, mb, d2d_ms, d2d_gbps, host_ms, host_ms / d2d_ms);
        cudaFree(d1); cudaFree(d2);
    }
}

template <typename T>
static void run_all(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                    cusparseHandle_t cusparse, cudssHandle_t cudss) {
    printf("\n========================================================================\n"
           "Matrix Functions & 64-bit CSR Native CUDA 12.8 Baseline (%s)\n"
           "========================================================================\n",
           Traits<T>::name);
    printf("\n[Pillar 1A] Dense Matrix Functions (cuBLAS + cuSOLVER)\n");
    for (int n : {128, 256, 512}) bench_expm<T>(cublas, cusolver, n);
    for (int n : {128, 256}) bench_sqrtm<T>(cublas, cusolver, n);
    bench_polar_svd<T>(cublas, cusolver, 256, 256);
    bench_polar_svd<T>(cublas, cusolver, 512, 256);

    printf("\n[Pillar 2] 64-Bit Index cuSPARSE (CUSPARSE_INDEX_64I) + cuDSS 0.7.0\n");
    bench_csr64<T>(cusparse, cudss, 100, 100);
    bench_csr64<T>(cusparse, cudss, 256, 256);

    bench_d2d_vs_host<T>();
}

int main() {
    cublasHandle_t cublas;
    cusolverDnHandle_t cusolver;
    cusparseHandle_t cusparse;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));
    CHECK_CUDSS(cudssCreate(&cudss));

    run_all<double>(cublas, cusolver, cusparse, cudss);
    run_all<float>(cublas, cusolver, cusparse, cudss);

    cudssDestroy(cudss);
    cusparseDestroy(cusparse);
    cusolverDnDestroy(cusolver);
    cublasDestroy(cublas);
    return 0;
}
