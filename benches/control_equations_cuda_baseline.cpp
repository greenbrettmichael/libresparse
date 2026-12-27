// Native NVIDIA CUDA 12.8 (cuBLAS + cuSOLVER + cuSPARSE + cuDSS 0.7.0)
// Control & Matrix Equations baseline benchmark matching benches/control_equations.rs on identical workloads:
// 1. CARE (Roberts/Byers 2n x 2n Matrix Sign Function via cuSOLVER getrf/getrs + cuBLAS)
// 2. DARE (Structure-Preserving Doubling Algorithm SDA via cuBLAS gemm + cuSOLVER getrf/getrs)
// 3. Dense logm (Inverse scaling-and-squaring Denman-Beavers + Gauss-Legendre Pade via cuSOLVER/cuBLAS)
// 4. Dense expm_frechet (Al-Mohy & Higham 2009 coupled Pade via cuBLAS + single cuSOLVER getrf + 2x getrs)
// 5. Sparse Low-Rank EKSM & LR-ADI GPU Kernel Pipeline (cuDSS 0.7.0 SPD Cholesky + cuSPARSE SpMM + cuBLAS)
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/control_equations_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/control_equations_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/control_equations_cuda_baseline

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
static std::vector<T> make_hurwitz_matrix(int n, double diag_shift, uint64_t seed) {
    double scale = 0.5 / std::sqrt(double(n));
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = (r == c) ? (-diag_shift - 2.0 * double(r) / double(n))
                                : det_f64(seed + (uint64_t)(r * n + c)) * scale;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_schur_stable_matrix(int n, uint64_t seed) {
    double scale = 0.25 / std::sqrt(double(n));
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = (r == c) ? (0.35 + 0.15 * double(r) / double(n))
                                : det_f64(seed + (uint64_t)(r * n + c)) * scale;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_logm_matrix(int n, uint64_t seed) {
    double scale = 0.4 / std::sqrt(double(n));
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = (r == c) ? (3.5 + 2.0 * double(r) / double(n))
                                : det_f64(seed + (uint64_t)(r * n + c)) * scale;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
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
static std::vector<T> make_dense_rect(int m, int n, double scale, uint64_t seed) {
    std::vector<T> out((size_t)m * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            out[(size_t)c * m + r] = T(det_f64(seed + (uint64_t)(r * n + c)) * scale);
        }
    }
    return out;
}

template <typename T>
static std::vector<T> make_identity(int n, double diag = 1.0) {
    std::vector<T> out((size_t)n * n, T(0));
    for (int i = 0; i < n; ++i) out[(size_t)i * n + i] = T(diag);
    return out;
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
    static void geam(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                     int m, int n, double alpha, const double* A, int lda,
                     double beta, const double* B, int ldb, double* C, int ldc) {
        CHECK_CUBLAS(cublasDgeam(h, ta, tb, m, n, &alpha, A, lda, &beta, B, ldb, C, ldc));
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
    static void getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs,
                      const double* A, const int* ipiv, double* B, int* info) {
        CHECK_CUSOLVER(cusolverDnDgetrs(h, op, n, nrhs, A, n, ipiv, B, n, info));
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
    static void geam(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                     int m, int n, float alpha, const float* A, int lda,
                     float beta, const float* B, int ldb, float* C, int ldc) {
        CHECK_CUBLAS(cublasSgeam(h, ta, tb, m, n, &alpha, A, lda, &beta, B, ldb, C, ldc));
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
    static void getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs,
                      const float* A, const int* ipiv, float* B, int* info) {
        CHECK_CUSOLVER(cusolverDnSgetrs(h, op, n, nrhs, A, n, ipiv, B, n, info));
    }
};

// ============================================================================
// 1. CARE (Roberts/Byers 2n x 2n Matrix Sign Function)
// ============================================================================
template <typename T>
static void bench_care_sign(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n, int m) {
    constexpr bool is_f64 = sizeof(T) == 8;
    double tol = is_f64 ? 1e-10 : 1e-4;
    int n2 = 2 * n;
    size_t nn = (size_t)n * n;
    size_t n2n2 = (size_t)n2 * n2;

    std::vector<T> a_h = make_hurwitz_matrix<T>(n, 2.5, 600 + (uint64_t)n);
    std::vector<T> b_h = make_dense_rect<T>(n, m, 0.3, 700 + (uint64_t)n);
    std::vector<T> q_h = make_identity<T>(n, 1.0);
    std::vector<T> r_h = make_identity<T>(m, 1.0);
    std::vector<T> eye2n_h = make_identity<T>(n2, 1.0);

    // Build H = [[A, -G], [-Q, -A^T]] with G = B * R^{-1} * B^T (R = I here)
    std::vector<T> h0(n2n2, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            h0[(size_t)c * n2 + r] = a_h[(size_t)c * n + r];
            h0[(size_t)c * n2 + (n + r)] = -q_h[(size_t)c * n + r];
            h0[(size_t)(n + c) * n2 + (n + r)] = -a_h[(size_t)r * n + c];
            double g = 0.0;
            for (int k = 0; k < m; ++k) {
                g += (double)b_h[(size_t)k * n + r] * (double)b_h[(size_t)k * n + c];
            }
            h0[(size_t)(n + c) * n2 + r] = T(-g);
        }
    }

    T *dH0, *dZ, *dZlu, *dZinv, *dZprev, *dEye2n, *dWork, *dW11, *dW21, *dAtA, *dAtB;
    int *dIpiv, *dInfo;
    CHECK_CUDA(cudaMalloc(&dH0, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZ, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZlu, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZinv, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZprev, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye2n, n2n2 * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW11, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW21, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dAtA, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dAtB, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n2 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dH0, h0.data(), n2n2 * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye2n, eye2n_h.data(), n2n2 * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n2, dZlu);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    int last_iters = 0;
    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dZ, dH0, n2n2 * sizeof(T), cudaMemcpyDeviceToDevice));
        std::vector<T> zlu_h(n2n2);
        for (int it = 0; it < 60; ++it) {
            last_iters = it + 1;
            CHECK_CUDA(cudaMemcpy(dZlu, dZ, n2n2 * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrf(cusolver, n2, dZlu, dWork, dIpiv, dInfo);
            CHECK_CUDA(cudaMemcpy(zlu_h.data(), dZlu, n2n2 * sizeof(T), cudaMemcpyDeviceToHost));
            double log_det = 0.0;
            for (int i = 0; i < n2; ++i) {
                log_det += std::log(std::max(std::abs((double)zlu_h[(size_t)i * n2 + i]), 1e-30));
            }
            double gamma = std::exp(-log_det / double(n2));
            CHECK_CUDA(cudaMemcpy(dZinv, dEye2n, n2n2 * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrs(cusolver, CUBLAS_OP_N, n2, n2, dZlu, dIpiv, dZinv, dInfo);

            CHECK_CUDA(cudaMemcpy(dZprev, dZ, n2n2 * sizeof(T), cudaMemcpyDeviceToDevice));
            T c1 = T(0.5 * gamma), c2 = T(0.5 / gamma);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n2, n2, c1, dZprev, n2, c2, dZinv, n2, dZ, n2);

            Traits<T>::axpy(cublas, (int)n2n2, T(-1), dZ, dZprev);
            double diff = Traits<T>::nrm2(cublas, (int)n2n2, dZprev);
            double znrm = std::max(Traits<T>::nrm2(cublas, (int)n2n2, dZ), 1e-30);
            if (diff / znrm <= tol) break;
        }
        // Extract X via normal equations on W = Z + I (matching GPU extraction cost)
        Traits<T>::axpy(cublas, (int)n2n2, T(1), dEye2n, dZ);
        // Solve (W12^T W12 + W22^T W22) X = -(W12^T W11 + W22^T W21) via 1 n x n LU
        const T* dW12 = dZ + (size_t)n * n2;
        const T* dW22 = dZ + (size_t)n * n2 + n;
        Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, T(1), dW12, n2, dW12, n2, T(0), dAtA, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, T(1), dW22, n2, dW22, n2, T(1), dAtA, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, T(-1), dW12, n2, dZ, n2, T(0), dAtB, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, T(-1), dW22, n2, dZ + n, n2, T(1), dAtB, n);
        Traits<T>::getrf(cusolver, n, dAtA, dWork, dIpiv, dInfo);
        Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dAtA, dIpiv, dAtB, dInfo);
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  care(Sign)  n=%4d : %8.3f ms  (iters=%d)\n", n, median(ts), last_iters);

    cudaFree(dH0); cudaFree(dZ); cudaFree(dZlu); cudaFree(dZinv); cudaFree(dZprev);
    cudaFree(dEye2n); cudaFree(dWork); cudaFree(dW11); cudaFree(dW21);
    cudaFree(dAtA); cudaFree(dAtB); cudaFree(dIpiv); cudaFree(dInfo);
}

// ============================================================================
// 2. DARE (Structure-Preserving Doubling Algorithm SDA)
// ============================================================================
template <typename T>
static void bench_dare_sda(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n, int m) {
    constexpr bool is_f64 = sizeof(T) == 8;
    double tol = is_f64 ? 1e-10 : 1e-4;
    size_t nn = (size_t)n * n;

    std::vector<T> a_h = make_schur_stable_matrix<T>(n, 800 + (uint64_t)n);
    std::vector<T> b_h = make_dense_rect<T>(n, m, 0.3, 900 + (uint64_t)n);
    std::vector<T> q_h = make_identity<T>(n, 1.0);
    std::vector<T> eye_h = make_identity<T>(n, 1.0);
    std::vector<T> g_h(nn, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int k = 0; k < m; ++k)
                s += (double)b_h[(size_t)k * n + r] * (double)b_h[(size_t)k * n + c];
            g_h[(size_t)c * n + r] = T(s);
        }
    }

    T *dA0, *dG0, *dH0, *dEye, *dAk, *dGk, *dHk, *dM, *dW1, *dW2, *dNextA, *dNextG, *dNextH, *dWork;
    int *dIpiv, *dInfo;
    CHECK_CUDA(cudaMalloc(&dA0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dG0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dH0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dAk, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dGk, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dHk, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dM, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW1, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW2, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dNextA, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dNextG, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dNextH, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA0, a_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dG0, g_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dH0, q_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye, eye_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n, dM);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    int last_iters = 0;
    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dAk, dA0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(dGk, dG0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(dHk, dH0, nn * sizeof(T), cudaMemcpyDeviceToDevice));

        for (int it = 0; it < 50; ++it) {
            last_iters = it + 1;
            // M = I + G_k * H_k
            CHECK_CUDA(cudaMemcpy(dM, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dGk, n, dHk, n, T(1), dM, n);
            Traits<T>::getrf(cusolver, n, dM, dWork, dIpiv, dInfo);

            // W1 = (I + G_k H_k)^{-1} A_k
            CHECK_CUDA(cudaMemcpy(dW1, dAk, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dM, dIpiv, dW1, dInfo);

            // A_{k+1} = A_k * W1
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dAk, n, dW1, n, T(0), dNextA, n);

            // W2 = (I + G_k H_k)^{-1} G_k
            CHECK_CUDA(cudaMemcpy(dW2, dGk, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dM, dIpiv, dW2, dInfo);

            // G_{k+1} = G_k + A_k * W2 * A_k^T
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dAk, n, dW2, n, T(0), dNextG, n);
            CHECK_CUDA(cudaMemcpy(dW2, dGk, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, T(1), dNextG, n, dAk, n, T(1), dW2, n);
            CHECK_CUDA(cudaMemcpy(dNextG, dW2, nn * sizeof(T), cudaMemcpyDeviceToDevice));

            // H_{k+1} = H_k + A_k^T * H_k * W1
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dHk, n, dW1, n, T(0), dNextH, n);
            CHECK_CUDA(cudaMemcpy(dW2, dHk, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, T(1), dAk, n, dNextH, n, T(1), dW2, n);
            CHECK_CUDA(cudaMemcpy(dNextH, dW2, nn * sizeof(T), cudaMemcpyDeviceToDevice));

            // Diff = ||H_{k+1} - H_k||_F / ||H_{k+1}||_F
            Traits<T>::axpy(cublas, (int)nn, T(-1), dHk, dW2);
            double diff = Traits<T>::nrm2(cublas, (int)nn, dW2);
            double hnrm = std::max(Traits<T>::nrm2(cublas, (int)nn, dNextH), 1e-30);
            std::swap(dAk, dNextA);
            std::swap(dGk, dNextG);
            std::swap(dHk, dNextH);
            if (diff / hnrm <= tol) break;
        }
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  dare(SDA)   n=%4d : %8.3f ms  (iters=%d)\n", n, median(ts), last_iters);

    cudaFree(dA0); cudaFree(dG0); cudaFree(dH0); cudaFree(dEye);
    cudaFree(dAk); cudaFree(dGk); cudaFree(dHk); cudaFree(dM);
    cudaFree(dW1); cudaFree(dW2); cudaFree(dNextA); cudaFree(dNextG);
    cudaFree(dNextH); cudaFree(dWork); cudaFree(dIpiv); cudaFree(dInfo);
}

// ============================================================================
// 3. Dense logm (Inverse scaling-and-squaring + Gauss-Legendre Pade)
// ============================================================================
static const double GL8_NODES[8] = {
    0.01985507175123186, 0.1016667612931866, 0.2372337950418355, 0.4082826787521751,
    0.591717321247825,   0.7627662049581645, 0.8983332387068135, 0.9801449282487682
};
static const double GL8_WEIGHTS[8] = {
    0.05061426814518809, 0.1111905172266872, 0.1568533229389437, 0.181341891689181,
    0.181341891689181,   0.1568533229389437, 0.1111905172266872, 0.05061426814518809
};

template <typename T>
static void bench_logm(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n) {
    constexpr bool is_f64 = sizeof(T) == 8;
    double sqrt_tol = is_f64 ? 1e-12 : 1e-5;
    size_t nn = (size_t)n * n;

    std::vector<T> a_h = make_logm_matrix<T>(n, 1000 + (uint64_t)n);
    std::vector<T> eye_h = make_identity<T>(n, 1.0);

    T *dA0, *dCur, *dY, *dZ, *dYLu, *dZLu, *dYInv, *dZInv, *dYPrev, *dEye, *dX, *dLhs, *dRhs, *dAcc, *dWork;
    int *dIpivY, *dIpivZ, *dInfo;
    CHECK_CUDA(cudaMalloc(&dA0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dCur, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dY, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZ, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYLu, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZLu, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYInv, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dZInv, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dYPrev, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dX, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLhs, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dRhs, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dAcc, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpivY, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dIpivZ, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA0, a_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye, eye_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n, dYLu);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    const int target_steps = 3; // matches libresparse 1-norm <= 0.4 on identical matrix
    int deg = is_f64 ? 8 : 5;
    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dCur, dA0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        std::vector<T> y_h(nn), z_h(nn);
        for (int s = 0; s < target_steps; ++s) {
            // Denman-Beavers sqrtm(dCur)
            CHECK_CUDA(cudaMemcpy(dY, dCur, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(dZ, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            for (int k = 0; k < 40; ++k) {
                CHECK_CUDA(cudaMemcpy(dYLu, dY, nn * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(dZLu, dZ, nn * sizeof(T), cudaMemcpyDeviceToDevice));
                Traits<T>::getrf(cusolver, n, dYLu, dWork, dIpivY, dInfo);
                Traits<T>::getrf(cusolver, n, dZLu, dWork, dIpivZ, dInfo);
                CHECK_CUDA(cudaMemcpy(y_h.data(), dYLu, nn * sizeof(T), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(z_h.data(), dZLu, nn * sizeof(T), cudaMemcpyDeviceToHost));
                double ly = 0.0, lz = 0.0;
                for (int i = 0; i < n; ++i) {
                    ly += std::log(std::max(std::abs((double)y_h[(size_t)i * n + i]), 1e-30));
                    lz += std::log(std::max(std::abs((double)z_h[(size_t)i * n + i]), 1e-30));
                }
                double gamma = std::exp(-(ly + lz) / (2.0 * n));
                CHECK_CUDA(cudaMemcpy(dYInv, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(dZInv, dEye, nn * sizeof(T), cudaMemcpyDeviceToDevice));
                Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dYLu, dIpivY, dYInv, dInfo);
                Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dZLu, dIpivZ, dZInv, dInfo);
                CHECK_CUDA(cudaMemcpy(dYPrev, dY, nn * sizeof(T), cudaMemcpyDeviceToDevice));
                T c1 = T(0.5 * gamma), c2 = T(0.5 / gamma);
                Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, c1, dYPrev, n, c2, dZInv, n, dY, n);
                Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, c1, dZ, n, c2, dYInv, n, dZ, n);
                Traits<T>::axpy(cublas, (int)nn, T(-1), dY, dYPrev);
                double diff = Traits<T>::nrm2(cublas, (int)nn, dYPrev);
                double ynrm = std::max(Traits<T>::nrm2(cublas, (int)nn, dY), 1e-30);
                if (diff / ynrm <= sqrt_tol) break;
            }
            CHECK_CUDA(cudaMemcpy(dCur, dY, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        }
        // Gauss-Legendre [8/8] (f64) or [5/5] (f32) partial-fraction Pade on X = Cur - I
        Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dCur, n, T(-1), dEye, n, dX, n);
        CHECK_CUDA(cudaMemset(dAcc, 0, nn * sizeof(T)));
        for (int j = 0; j < deg; ++j) {
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dEye, n, T(GL8_NODES[j]), dX, n, dLhs, n);
            CHECK_CUDA(cudaMemcpy(dRhs, dX, nn * sizeof(T), cudaMemcpyDeviceToDevice));
            Traits<T>::getrf(cusolver, n, dLhs, dWork, dIpivY, dInfo);
            Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dLhs, dIpivY, dRhs, dInfo);
            Traits<T>::axpy(cublas, (int)nn, T(GL8_WEIGHTS[j]), dRhs, dAcc);
        }
        Traits<T>::scal(cublas, (int)nn, T(std::ldexp(1.0, target_steps)), dAcc);
    };

    run_once(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  logm        n=%4d : %8.3f ms  (sqrt_steps=%d, pade=[%d/%d])\n", n, median(ts), target_steps, deg, deg);

    cudaFree(dA0); cudaFree(dCur); cudaFree(dY); cudaFree(dZ);
    cudaFree(dYLu); cudaFree(dZLu); cudaFree(dYInv); cudaFree(dZInv);
    cudaFree(dYPrev); cudaFree(dEye); cudaFree(dX); cudaFree(dLhs);
    cudaFree(dRhs); cudaFree(dAcc); cudaFree(dWork);
    cudaFree(dIpivY); cudaFree(dIpivZ); cudaFree(dInfo);
}

// ============================================================================
// 4. Dense expm_frechet (Al-Mohy & Higham 2009 coupled Pade)
// ============================================================================
template <typename T>
static void bench_expm_frechet(cublasHandle_t cublas, cusolverDnHandle_t cusolver, int n) {
    constexpr bool is_f64 = sizeof(T) == 8;
    std::vector<T> a_h = make_expm_matrix<T>(n, 1100 + (uint64_t)n);
    std::vector<T> e_h = make_dense_rect<T>(n, n, 0.25 / std::sqrt(double(n)), 1200 + (uint64_t)n);
    std::vector<T> eye_h = make_identity<T>(n, 1.0);

    double norm1 = 0.0;
    for (int c = 0; c < n; ++c) {
        double s = 0.0;
        for (int r = 0; r < n; ++r) s += std::abs((double)a_h[(size_t)c * n + r]);
        norm1 = std::max(norm1, s);
    }
    double theta = is_f64 ? 5.371920351148152 : 3.925724783138660;
    int s_sq = (norm1 > theta) ? (int)std::ceil(std::log2(norm1 / theta)) : 0;

    size_t nn = (size_t)n * n;
    T *dA0, *dE0, *dB, *dB2, *dB4, *dB6, *dM, *dM2, *dM4, *dM6;
    T *dU, *dV, *dLU, *dLV, *dW, *dW2, *dLhs, *dR, *dLR, *dEye, *dWork;
    int *dIpiv, *dInfo;
    CHECK_CUDA(cudaMalloc(&dA0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dE0, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB2, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB4, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB6, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dM, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dM2, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dM4, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dM6, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dU, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dV, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLU, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLV, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW2, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLhs, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dR, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dLR, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dEye, nn * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dA0, a_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dE0, e_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dEye, eye_h.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    int lwork = Traits<T>::getrf_buf(cusolver, n, dLhs);
    CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(T)));

    auto run_once = [&]() {
        CHECK_CUDA(cudaMemcpy(dB, dA0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(dM, dE0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        if (s_sq > 0) {
            T sc = T(std::ldexp(1.0, -s_sq));
            Traits<T>::scal(cublas, (int)nn, sc, dB);
            Traits<T>::scal(cublas, (int)nn, sc, dM);
        }
        // Powers of B and coupled derivatives M2, M4, M6
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dB, n, T(0), dB2, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dB2, n, T(0), dB4, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dB4, n, T(0), dB6, n);

        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dM, n, T(0), dM2, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM, n, dB, n, T(1), dM2, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dM2, n, T(0), dM4, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM2, n, dB2, n, T(1), dM4, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB2, n, dM4, n, T(0), dM6, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM2, n, dB4, n, T(1), dM6, n);

        if constexpr (is_f64) {
            const double inv_b0 = 1.0 / 64764752532480000.0;
            // U = B*(B6*(b13*B6 + b11*B4 + b9*B2) + b7*B6 + b5*B4 + b3*B2 + b1*I)
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1.0 * inv_b0), dB6, n, T(16380.0 * inv_b0), dB4, n, dW, n);
            Traits<T>::axpy(cublas, (int)nn, T(40840800.0 * inv_b0), dB2, dW);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(33522128640.0 * inv_b0), dB6, n, T(10559470521600.0 * inv_b0), dB4, n, dW2, n);
            Traits<T>::axpy(cublas, (int)nn, T(1187353796428800.0 * inv_b0), dB2, dW2);
            Traits<T>::axpy(cublas, (int)nn, T(0.5), dEye, dW2);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dW, n, T(1), dW2, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW2, n, T(0), dU, n);

            // LU = M*W2 + B*(M6*W + B6*LW1 + LW2)
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM, n, dW2, n, T(0), dLU, n);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1.0 * inv_b0), dM6, n, T(16380.0 * inv_b0), dM4, n, dLhs, n);
            Traits<T>::axpy(cublas, (int)nn, T(40840800.0 * inv_b0), dM2, dLhs);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(33522128640.0 * inv_b0), dM6, n, T(10559470521600.0 * inv_b0), dM4, n, dW2, n);
            Traits<T>::axpy(cublas, (int)nn, T(1187353796428800.0 * inv_b0), dM2, dW2);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM6, n, dW, n, T(1), dW2, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dLhs, n, T(1), dW2, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW2, n, T(1), dLU, n);

            // V & LV
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(182.0 * inv_b0), dB6, n, T(960960.0 * inv_b0), dB4, n, dW, n);
            Traits<T>::axpy(cublas, (int)nn, T(1323241920.0 * inv_b0), dB2, dW);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(670442572800.0 * inv_b0), dB6, n, T(129060195264000.0 * inv_b0), dB4, n, dV, n);
            Traits<T>::axpy(cublas, (int)nn, T(7771770303897600.0 * inv_b0), dB2, dV);
            Traits<T>::axpy(cublas, (int)nn, T(1.0), dEye, dV);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dW, n, T(1), dV, n);

            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(182.0 * inv_b0), dM6, n, T(960960.0 * inv_b0), dM4, n, dLhs, n);
            Traits<T>::axpy(cublas, (int)nn, T(1323241920.0 * inv_b0), dM2, dLhs);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(670442572800.0 * inv_b0), dM6, n, T(129060195264000.0 * inv_b0), dM4, n, dLV, n);
            Traits<T>::axpy(cublas, (int)nn, T(7771770303897600.0 * inv_b0), dM2, dLV);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM6, n, dW, n, T(1), dLV, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB6, n, dLhs, n, T(1), dLV, n);
        } else {
            const float inv_b0 = 1.0f / 17297280.0f;
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1.0f * inv_b0), dB6, n, T(1512.0f * inv_b0), dB4, n, dW, n);
            Traits<T>::axpy(cublas, (int)nn, T(277200.0f * inv_b0), dB2, dW);
            Traits<T>::axpy(cublas, (int)nn, T(0.5f), dEye, dW);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW, n, T(0), dU, n);

            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dM, n, dW, n, T(0), dLU, n);
            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1.0f * inv_b0), dM6, n, T(1512.0f * inv_b0), dM4, n, dW2, n);
            Traits<T>::axpy(cublas, (int)nn, T(277200.0f * inv_b0), dM2, dW2);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dB, n, dW2, n, T(1), dLU, n);

            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(56.0f * inv_b0), dB6, n, T(25200.0f * inv_b0), dB4, n, dV, n);
            Traits<T>::axpy(cublas, (int)nn, T(1995840.0f * inv_b0), dB2, dV);
            Traits<T>::axpy(cublas, (int)nn, T(1.0f), dEye, dV);

            Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(56.0f * inv_b0), dM6, n, T(25200.0f * inv_b0), dM4, n, dLV, n);
            Traits<T>::axpy(cublas, (int)nn, T(1995840.0f * inv_b0), dM2, dLV);
        }

        // Single LU factorization of (V - U) reused for R and LR!
        Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dV, n, T(-1), dU, n, dLhs, n);
        Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dV, n, T(1), dU, n, dR, n);
        Traits<T>::getrf(cusolver, n, dLhs, dWork, dIpiv, dInfo);
        Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dLhs, dIpiv, dR, dInfo);

        // LR_rhs = (LU + LV) + (LU - LV) * R
        Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dLU, n, T(1), dLV, n, dLR, n);
        Traits<T>::geam(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, T(1), dLU, n, T(-1), dLV, n, dW, n);
        Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dW, n, dR, n, T(1), dLR, n);
        Traits<T>::getrs(cusolver, CUBLAS_OP_N, n, n, dLhs, dIpiv, dLR, dInfo);

        // Coupled squaring: L_{k+1} = R_k L_k + L_k R_k, R_{k+1} = R_k^2
        for (int k = 0; k < s_sq; ++k) {
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dR, n, dLR, n, T(0), dW, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dLR, n, dR, n, T(1), dW, n);
            Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, T(1), dR, n, dR, n, T(0), dW2, n);
            std::swap(dLR, dW);
            std::swap(dR, dW2);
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
    printf("  expm_frech  n=%4d : %8.3f ms  (squarings=%d)\n", n, median(ts), s_sq);

    cudaFree(dA0); cudaFree(dE0); cudaFree(dB); cudaFree(dB2); cudaFree(dB4); cudaFree(dB6);
    cudaFree(dM); cudaFree(dM2); cudaFree(dM4); cudaFree(dM6);
    cudaFree(dU); cudaFree(dV); cudaFree(dLU); cudaFree(dLV);
    cudaFree(dW); cudaFree(dW2); cudaFree(dLhs); cudaFree(dR); cudaFree(dLR);
    cudaFree(dEye); cudaFree(dWork); cudaFree(dIpiv); cudaFree(dInfo);
}

// ============================================================================
// 5. Sparse Low-Rank EKSM & LR-ADI GPU Kernel Pipeline (cuDSS 0.7.0 + cuSPARSE + cuBLAS)
// ============================================================================
template <typename T>
static void bench_sparse_low_rank(cublasHandle_t cublas, cusparseHandle_t cusparse,
                                  cudssHandle_t cudss, int gx, int gy,
                                  int eksm_iters, int adi_shifts) {
    int n = gx * gy;
    int p = 2;
    std::vector<int> rp, ci, urp, uci;
    std::vector<T> vals, uvals;
    rp.push_back(0);
    urp.push_back(0);
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int row = y * gx + x;
            if (y > 0) { ci.push_back(row - gx); vals.push_back(T(-1)); }
            if (x > 0) { ci.push_back(row - 1);  vals.push_back(T(-1)); }
            ci.push_back(row); vals.push_back(T(4));
            uci.push_back(row); uvals.push_back(T(4));
            if (x + 1 < gx) {
                ci.push_back(row + 1); vals.push_back(T(-1));
                uci.push_back(row + 1); uvals.push_back(T(-1));
            }
            if (y + 1 < gy) {
                ci.push_back(row + gx); vals.push_back(T(-1));
                uci.push_back(row + gx); uvals.push_back(T(-1));
            }
            rp.push_back((int)ci.size());
            urp.push_back((int)uci.size());
        }
    }
    int nnz = (int)vals.size();
    int unnz = (int)uvals.size();

    std::vector<T> b_h = make_dense_rect<T>(n, p, 1.0, 1300 + (uint64_t)n);
    int max_basis = (eksm_iters + 2) * 2 * p;

    int *dRp, *dCi, *dURp, *dUCi;
    T *dVal, *dUVal, *dB, *dV, *dW, *dTmp, *dGram;
    CHECK_CUDA(cudaMalloc(&dRp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dCi, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dVal, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dURp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dUCi, unnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dUVal, unnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB, (size_t)n * p * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dV, (size_t)n * max_basis * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dW, (size_t)n * 2 * p * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dTmp, (size_t)n * 2 * p * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dGram, (size_t)max_basis * 2 * p * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(dRp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dCi, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVal, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dURp, urp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dUCi, uci.data(), unnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dUVal, uvals.data(), unnz * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, b_h.data(), (size_t)n * p * sizeof(T), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA;
    cusparseDnMatDescr_t matX, matY;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, dRp, dCi, dVal,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::cuda_type));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matX, n, p, n, dB, Traits<T>::cuda_type, CUSPARSE_ORDER_COL));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matY, n, p, n, dW, Traits<T>::cuda_type, CUSPARSE_ORDER_COL));
    T alpha = T(1), beta = T(0);
    size_t spmm_buf_sz = 0;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matX, &beta, matY,
        Traits<T>::cuda_type, CUSPARSE_SPMM_ALG_DEFAULT, &spmm_buf_sz));
    void* dSpmmBuf = nullptr;
    CHECK_CUDA(cudaMalloc(&dSpmmBuf, std::max((size_t)1, spmm_buf_sz)));

    // --- EKSM pipeline: 1x cuDSS analyze+factor + eksm_iters x (SpMM + cuDSS solve + 2x MGS GEMM) ---
    auto run_eksm = [&]() {
        cudssConfig_t cfg; cudssData_t data;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));
        cudssMatrix_t cmA, cmB, cmX;
        CHECK_CUDSS(cudssMatrixCreateCsr(&cmA, n, n, unnz, dURp, nullptr, dUCi, dUVal,
            CUDA_R_32I, Traits<T>::cuda_type, CUDSS_MTYPE_SPD, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&cmB, n, p, n, dB, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&cmX, n, p, n, dW + (size_t)n * p, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cmA, cmX, cmB));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cmA, cmX, cmB));

        int k_dim = 2 * p;
        for (int it = 0; it < eksm_iters; ++it) {
            CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matX, &beta, matY,
                Traits<T>::cuda_type, CUSPARSE_SPMM_ALG_DEFAULT, dSpmmBuf));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cmA, cmX, cmB));
            // Two-pass block orthogonalization against V (n x k_dim)
            for (int pass = 0; pass < 2; ++pass) {
                Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, k_dim, 2 * p, n,
                    T(1), dV, n, dW, n, T(0), dGram, k_dim);
                Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, 2 * p, k_dim,
                    T(-1), dV, n, dGram, k_dim, T(1), dW, n);
            }
            k_dim += 2 * p;
        }
        cudssMatrixDestroy(cmA); cudssMatrixDestroy(cmB); cudssMatrixDestroy(cmX);
        cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
    };

    run_eksm(); CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ts;
    for (int it = 0; it < 3; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_eksm();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  lyap_eksm   %3dx%-3d (n=%5d, iters=%2d) : %8.3f ms  (cuDSS+cuSPARSE+cuBLAS core)\n",
           gx, gy, n, eksm_iters, median(ts));

    // --- LR-ADI pipeline: 1x cuDSS analysis + adi_shifts x (refactor + solve) ---
    auto run_adi = [&]() {
        cudssConfig_t cfg; cudssData_t data;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));
        cudssMatrix_t cmA, cmB, cmX;
        CHECK_CUDSS(cudssMatrixCreateCsr(&cmA, n, n, unnz, dURp, nullptr, dUCi, dUVal,
            CUDA_R_32I, Traits<T>::cuda_type, CUDSS_MTYPE_SPD, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&cmB, n, p, n, dB, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&cmX, n, p, n, dW, Traits<T>::cuda_type, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cmA, cmX, cmB));
        for (int s = 0; s < adi_shifts; ++s) {
            if (s == 0) {
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cmA, cmX, cmB));
            } else {
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, cmA, cmX, cmB));
            }
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cmA, cmX, cmB));
            Traits<T>::axpy(cublas, n * p, T(-2.0), dW, dTmp);
        }
        cudssMatrixDestroy(cmA); cudssMatrixDestroy(cmB); cudssMatrixDestroy(cmX);
        cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
    };

    run_adi(); CHECK_CUDA(cudaDeviceSynchronize());
    ts.clear();
    for (int it = 0; it < 3; ++it) {
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        run_adi();
        CHECK_CUDA(cudaDeviceSynchronize());
        ts.push_back(elapsed_ms(t0));
    }
    printf("  lyap_adi    %3dx%-3d (n=%5d, shifts=%2d): %8.3f ms  (cuDSS refactor+solve core)\n",
           gx, gy, n, adi_shifts, median(ts));

    cudaFree(dSpmmBuf);
    cusparseDestroySpMat(matA); cusparseDestroyDnMat(matX); cusparseDestroyDnMat(matY);
    cudaFree(dRp); cudaFree(dCi); cudaFree(dVal);
    cudaFree(dURp); cudaFree(dUCi); cudaFree(dUVal);
    cudaFree(dB); cudaFree(dV); cudaFree(dW); cudaFree(dTmp); cudaFree(dGram);
}

template <typename T>
static void run_all(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                    cusparseHandle_t cusparse, cudssHandle_t cudss) {
    printf("\n========================================================================\n"
           "Control & Matrix Equations Native CUDA 12.8 Baseline (%s)\n"
           "========================================================================\n",
           Traits<T>::name);
    printf("\n[Pillar 2] Algebraic Riccati Equations (cuBLAS + cuSOLVER)\n");
    for (int n : {128, 256}) bench_care_sign<T>(cublas, cusolver, n, 16);
    for (int n : {128, 256, 512}) bench_dare_sda<T>(cublas, cusolver, n, 16);

    printf("\n[Pillar 3] Extended Matrix Functions & Fréchet Derivatives (cuBLAS + cuSOLVER)\n");
    for (int n : {128, 256}) bench_logm<T>(cublas, cusolver, n);
    for (int n : {128, 256, 512}) bench_expm_frechet<T>(cublas, cusolver, n);

    printf("\n[Pillar 4] Sparse Low-Rank Lyapunov GPU Core (cuDSS 0.7.0 + cuSPARSE + cuBLAS)\n");
    // Exact iteration/shift counts matching libresparse convergence on the identical 64x64 & 100x100 Laplacians
    constexpr bool is_f64 = sizeof(T) == 8;
    bench_sparse_low_rank<T>(cublas, cusparse, cudss, 64, 64, is_f64 ? 13 : 9, is_f64 ? 12 : 9);
    bench_sparse_low_rank<T>(cublas, cusparse, cudss, 100, 100, is_f64 ? 16 : 11, is_f64 ? 14 : 10);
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
