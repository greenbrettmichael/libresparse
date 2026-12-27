// Native CUDA 12.8 baseline matching `benches/dense_spectral_and_rank.rs` bit-for-bit:
// 1. Non-Symmetric Eigensolver: `cusolverDnXgeev` (n = 256, 512, f64 & f32)
// 2. Dense Symmetric Indefinite: `cusolverDn{S,D}sytrf` + `cusolverDnXsytrs` (n = 512, 1024, 2048, nrhs = 32)
// 3. Full Refactorization Baseline for Low-Rank Updates: `cusolverDn{S,D}potrf` & `cusolverDn{S,D}geqrf`
// 4. Variable-Size Batched BLAS/LAPACK (1,000 blocks across 8 sizes 4..64):
//    - `cublas{S,D}gemmGroupedBatched`
//    - Best-case size-grouped `cublas{S,D}trsmBatched`, `cusolverDn{S,D}potrfBatched`,
//      `cublas{S,D}getrfBatched`, `cublas{S,D}geqrfBatched` (8 grouped calls)
// 5. Strided-Batched Spectral Solvers:
//    - `cusolverDn{S,D}syevjBatched` & `cusolverDn{S,D}gesvdjBatched`
//      (10,000 x 3x3, 4,096 x 8x8, 1,024 x 16x16, 256 x 32x32)
//
// Compile:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_ROOT/include" -L"$CUDA_ROOT/lib64" \
//     benches/dense_spectral_and_rank_cuda_baseline.cpp -lcudart -lcublas -lcusolver \
//     -o target/dense_spectral_and_rank_cuda_baseline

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
#include <cusolverDn.h>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err,                 \
                    cudaGetErrorString(err), __FILE__, __LINE__);                      \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUBLAS(call)                                                             \
    do {                                                                               \
        cublasStatus_t st = (call);                                                    \
        if (st != CUBLAS_STATUS_SUCCESS) {                                             \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__);\
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUSOLVER(call)                                                           \
    do {                                                                               \
        cusolverStatus_t st = (call);                                                  \
        if (st != CUSOLVER_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuSOLVER error %d at %s:%d\n", (int)st, __FILE__,         \
                    __LINE__);                                                         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static uint64_t splitmix64(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double det_val(uint64_t seed) {
    double u = static_cast<double>(splitmix64(seed) >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
}

static double median_ms(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    size_t mid = samples.size() / 2;
    if (samples.size() % 2 == 1) return samples[mid];
    return 0.5 * (samples[mid - 1] + samples[mid]);
}

template <typename T>
struct Traits;

template <>
struct Traits<double> {
    static constexpr const char* NAME = "f64";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_64F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_64F;
    static constexpr double TOL = 1e-12;

    static cusolverStatus_t sytrf_buf(cusolverDnHandle_t h, int n, double* A, int lda, int* lw) {
        return cusolverDnDsytrf_bufferSize(h, n, A, lda, lw);
    }
    static cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A,
                                  int lda, int* ipiv, double* w, int lw, int* info) {
        return cusolverDnDsytrf(h, u, n, A, lda, ipiv, w, lw, info);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A,
                                      int lda, int* lw) {
        return cusolverDnDpotrf_bufferSize(h, u, n, A, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A,
                                  int lda, double* w, int lw, int* info) {
        return cusolverDnDpotrf(h, u, n, A, lda, w, lw, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, double* A, int lda,
                                      int* lw) {
        return cusolverDnDgeqrf_bufferSize(h, m, n, A, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, double* A, int lda,
                                  double* tau, double* w, int lw, int* info) {
        return cusolverDnDgeqrf(h, m, n, A, lda, tau, w, lw, info);
    }
    static cublasStatus_t gemm_grouped(cublasHandle_t h, const cublasOperation_t* ta,
                                       const cublasOperation_t* tb, const int* m, const int* n,
                                       const int* k, const double* alpha, const double* const* A,
                                       const int* lda, const double* const* B, const int* ldb,
                                       const double* beta, double* const* C, const int* ldc,
                                       int gcount, const int* gsize) {
        return cublasDgemmGroupedBatched(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                         gcount, gsize);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t u,
                                       cublasOperation_t op, cublasDiagType_t d, int m, int n,
                                       const double* alpha, const double* const* A, int lda,
                                       double* const* B, int ldb, int batch) {
        return cublasDtrsmBatched(h, side, u, op, d, m, n, alpha, A, lda, B, ldb, batch);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                          double** A, int lda, int* info, int batch) {
        return cusolverDnDpotrfBatched(h, u, n, A, lda, info, batch);
    }
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, double** A, int lda, int* ipiv,
                                        int* info, int batch) {
        return cublasDgetrfBatched(h, n, A, lda, ipiv, info, batch);
    }
    static cublasStatus_t geqrf_batched(cublasHandle_t h, int m, int n, double** A, int lda,
                                        double** tau, int* info, int batch) {
        return cublasDgeqrfBatched(h, m, n, A, lda, tau, info, batch);
    }
    static cusolverStatus_t syevj_batched_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                              cublasFillMode_t u, int n, const double* A, int lda,
                                              const double* W, int* lw, syevjInfo_t p, int batch) {
        return cusolverDnDsyevjBatched_bufferSize(h, jobz, u, n, A, lda, W, lw, p, batch);
    }
    static cusolverStatus_t syevj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                          cublasFillMode_t u, int n, double* A, int lda, double* W,
                                          double* w, int lw, int* info, syevjInfo_t p, int batch) {
        return cusolverDnDsyevjBatched(h, jobz, u, n, A, lda, W, w, lw, info, p, batch);
    }
    static cusolverStatus_t gesvdj_batched_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                               int n, const double* A, int lda, const double* S,
                                               const double* U, int ldu, const double* V, int ldv,
                                               int* lw, gesvdjInfo_t p, int batch) {
        return cusolverDnDgesvdjBatched_bufferSize(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, lw, p,
                                                   batch);
    }
    static cusolverStatus_t gesvdj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                           int n, double* A, int lda, double* S, double* U, int ldu,
                                           double* V, int ldv, double* w, int lw, int* info,
                                           gesvdjInfo_t p, int batch) {
        return cusolverDnDgesvdjBatched(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p,
                                        batch);
    }
};

template <>
struct Traits<float> {
    static constexpr const char* NAME = "f32";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_32F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_32F;
    static constexpr double TOL = 1e-6;

    static cusolverStatus_t sytrf_buf(cusolverDnHandle_t h, int n, float* A, int lda, int* lw) {
        return cusolverDnSsytrf_bufferSize(h, n, A, lda, lw);
    }
    static cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A,
                                  int lda, int* ipiv, float* w, int lw, int* info) {
        return cusolverDnSsytrf(h, u, n, A, lda, ipiv, w, lw, info);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A,
                                      int lda, int* lw) {
        return cusolverDnSpotrf_bufferSize(h, u, n, A, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A,
                                  int lda, float* w, int lw, int* info) {
        return cusolverDnSpotrf(h, u, n, A, lda, w, lw, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, float* A, int lda,
                                      int* lw) {
        return cusolverDnSgeqrf_bufferSize(h, m, n, A, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, float* A, int lda,
                                  float* tau, float* w, int lw, int* info) {
        return cusolverDnSgeqrf(h, m, n, A, lda, tau, w, lw, info);
    }
    static cublasStatus_t gemm_grouped(cublasHandle_t h, const cublasOperation_t* ta,
                                       const cublasOperation_t* tb, const int* m, const int* n,
                                       const int* k, const float* alpha, const float* const* A,
                                       const int* lda, const float* const* B, const int* ldb,
                                       const float* beta, float* const* C, const int* ldc,
                                       int gcount, const int* gsize) {
        return cublasSgemmGroupedBatched(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                         gcount, gsize);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t u,
                                       cublasOperation_t op, cublasDiagType_t d, int m, int n,
                                       const float* alpha, const float* const* A, int lda,
                                       float* const* B, int ldb, int batch) {
        return cublasStrsmBatched(h, side, u, op, d, m, n, alpha, A, lda, B, ldb, batch);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, cublasFillMode_t u, int n,
                                          float** A, int lda, int* info, int batch) {
        return cusolverDnSpotrfBatched(h, u, n, A, lda, info, batch);
    }
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, float** A, int lda, int* ipiv,
                                        int* info, int batch) {
        return cublasSgetrfBatched(h, n, A, lda, ipiv, info, batch);
    }
    static cublasStatus_t geqrf_batched(cublasHandle_t h, int m, int n, float** A, int lda,
                                        float** tau, int* info, int batch) {
        return cublasSgeqrfBatched(h, m, n, A, lda, tau, info, batch);
    }
    static cusolverStatus_t syevj_batched_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                              cublasFillMode_t u, int n, const float* A, int lda,
                                              const float* W, int* lw, syevjInfo_t p, int batch) {
        return cusolverDnSsyevjBatched_bufferSize(h, jobz, u, n, A, lda, W, lw, p, batch);
    }
    static cusolverStatus_t syevj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                          cublasFillMode_t u, int n, float* A, int lda, float* W,
                                          float* w, int lw, int* info, syevjInfo_t p, int batch) {
        return cusolverDnSsyevjBatched(h, jobz, u, n, A, lda, W, w, lw, info, p, batch);
    }
    static cusolverStatus_t gesvdj_batched_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                               int n, const float* A, int lda, const float* S,
                                               const float* U, int ldu, const float* V, int ldv,
                                               int* lw, gesvdjInfo_t p, int batch) {
        return cusolverDnSgesvdjBatched_bufferSize(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, lw, p,
                                                   batch);
    }
    static cusolverStatus_t gesvdj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                           int n, float* A, int lda, float* S, float* U, int ldu,
                                           float* V, int ldv, float* w, int lw, int* info,
                                           gesvdjInfo_t p, int batch) {
        return cusolverDnSgesvdjBatched(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p,
                                        batch);
    }
};

template <typename T>
static std::vector<T> make_nonsym_host(size_t n, uint64_t seed_base) {
    double inv_sq = 1.0 / std::sqrt(static_cast<double>(n));
    std::vector<T> a(n * n, T(0));
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = 0; r < n; ++r) {
            double v = 0.4 * det_val(seed_base + r * n + c) * inv_sq;
            if (r == c) {
                v += 1.5 + 0.01 * static_cast<double>(r);
            } else if (r + 1 == c && (r % 2 == 0)) {
                v += 0.6;
            } else if (c + 1 == r && (c % 2 == 0)) {
                v -= 0.6;
            }
            a[r + c * n] = static_cast<T>(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_kkt_indefinite_host(size_t n, uint64_t seed_base) {
    size_t n_pos = (n * 6) / 10;
    size_t n_neg = n - n_pos;
    double inv_sq = 1.0 / std::sqrt(static_cast<double>(n));
    std::vector<double> a(n * n, 0.0);
    for (size_t c = 0; c < n_pos; ++c) {
        for (size_t r = c; r < n_pos; ++r) {
            double v = (r == c) ? (6.0 + 0.002 * static_cast<double>(r))
                                : (0.25 * det_val(seed_base + r * n + c) * inv_sq);
            a[r + c * n] = v;
            a[c + r * n] = v;
        }
    }
    for (size_t r = 0; r < n_neg; ++r) {
        for (size_t c = 0; c < n_pos; ++c) {
            double v = (c == r) ? 2.5
                                : (0.15 * det_val(seed_base + 1000000ULL + r * n_pos + c) * inv_sq);
            a[(n_pos + r) + c * n] = v;
            a[c + (n_pos + r) * n] = v;
        }
    }
    for (size_t r = 0; r < n_neg / 2; ++r) {
        size_t idx = n_pos + r;
        a[idx + idx * n] = -0.25;
    }
    std::vector<T> out(n * n);
    for (size_t i = 0; i < n * n; ++i) out[i] = static_cast<T>(a[i]);
    return out;
}

template <typename T>
static std::vector<T> make_spd_host(size_t n, uint64_t seed_base) {
    double inv_sq = 1.0 / std::sqrt(static_cast<double>(n));
    std::vector<double> a(n * n, 0.0);
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = c; r < n; ++r) {
            double v = (r == c) ? (std::sqrt(static_cast<double>(n)) + 4.0 + 0.001 * static_cast<double>(r))
                                : (0.2 * det_val(seed_base + r * n + c) * inv_sq);
            a[r + c * n] = v;
            a[c + r * n] = v;
        }
    }
    std::vector<T> out(n * n);
    for (size_t i = 0; i < n * n; ++i) out[i] = static_cast<T>(a[i]);
    return out;
}

template <typename T>
static void bench_geev(cusolverDnHandle_t cs) {
    printf("\n--- 1. Native cuSOLVER cusolverDnXgeev (%s) ---\n", Traits<T>::NAME);
    cusolverDnParams_t params;
    CHECK_CUSOLVER(cusolverDnCreateParams(&params));

    const size_t sizes[2] = {256, 512};
    for (size_t n : sizes) {
        auto a_h = make_nonsym_host<T>(n, 10000ULL + n * 17ULL);
        T *d_a_orig = nullptr, *d_a = nullptr, *d_vr = nullptr;
        void* d_w = nullptr;
        int* d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a_orig, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_vr, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, 2 * n * sizeof(T))); // complex W
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a_orig, a_h.data(), n * n * sizeof(T), cudaMemcpyHostToDevice));

        auto run_mode = [&](cusolverEigMode_t jobvr) -> double {
            size_t ws_dev = 0, ws_host = 0;
            CHECK_CUSOLVER(cusolverDnXgeev_bufferSize(
                cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n, Traits<T>::REAL_TYPE,
                d_a, (int64_t)n, Traits<T>::CPLX_TYPE, d_w, Traits<T>::REAL_TYPE, nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, jobvr == CUSOLVER_EIG_MODE_VECTOR ? d_vr : nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, &ws_dev, &ws_host));
            void* buf_dev = nullptr;
            std::vector<uint8_t> buf_host(std::max<size_t>(ws_host, 1));
            if (ws_dev > 0) CHECK_CUDA(cudaMalloc(&buf_dev, ws_dev));

            // Warmup
            CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(cusolverDnXgeev(
                cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n, Traits<T>::REAL_TYPE,
                d_a, (int64_t)n, Traits<T>::CPLX_TYPE, d_w, Traits<T>::REAL_TYPE, nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, jobvr == CUSOLVER_EIG_MODE_VECTOR ? d_vr : nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, buf_dev, ws_dev, buf_host.data(), ws_host,
                d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> samples;
            for (int r = 0; r < 3; ++r) {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::high_resolution_clock::now();
                CHECK_CUSOLVER(cusolverDnXgeev(
                    cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n,
                    Traits<T>::REAL_TYPE, d_a, (int64_t)n, Traits<T>::CPLX_TYPE, d_w,
                    Traits<T>::REAL_TYPE, nullptr, (int64_t)n, Traits<T>::REAL_TYPE,
                    jobvr == CUSOLVER_EIG_MODE_VECTOR ? d_vr : nullptr, (int64_t)n,
                    Traits<T>::REAL_TYPE, buf_dev, ws_dev, buf_host.data(), ws_host, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t1 = std::chrono::high_resolution_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            if (buf_dev) CHECK_CUDA(cudaFree(buf_dev));
            return median_ms(samples);
        };

        double ms_val = run_mode(CUSOLVER_EIG_MODE_NOVECTOR);
        double ms_vr = run_mode(CUSOLVER_EIG_MODE_VECTOR);
        printf("[NATIVE GEEV n=%4zu %s] geev(val)=%7.2f ms | geev(VR)=%7.2f ms\n",
               n, Traits<T>::NAME, ms_val, ms_vr);

        CHECK_CUDA(cudaFree(d_a_orig));
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_vr));
        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_info));
    }
    CHECK_CUSOLVER(cusolverDnDestroyParams(params));
}

template <typename T>
static void bench_sytrf(cusolverDnHandle_t cs) {
    printf("\n--- 2. Native cuSOLVER sytrf + Xsytrs (%s, nrhs=32) ---\n", Traits<T>::NAME);
    const size_t nrhs = 32;
    const size_t sizes[3] = {512, 1024, 2048};
    const int reps_arr[3] = {5, 5, 3};

    for (int si = 0; si < 3; ++si) {
        size_t n = sizes[si];
        int reps = reps_arr[si];
        auto a_h = make_kkt_indefinite_host<T>(n, 20000ULL + n * 31ULL);
        std::vector<T> b_h(n * nrhs);
        for (size_t i = 0; i < n * nrhs; ++i) b_h[i] = static_cast<T>(det_val(25000ULL + i));

        T *d_a_orig = nullptr, *d_a = nullptr, *d_b_orig = nullptr, *d_b = nullptr;
        int *d_ipiv32 = nullptr, *d_info = nullptr;
        int64_t* d_ipiv64 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a_orig, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b_orig, n * nrhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * nrhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ipiv32, n * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ipiv64, n * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a_orig, a_h.data(), n * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_orig, b_h.data(), n * nrhs * sizeof(T), cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(Traits<T>::sytrf_buf(cs, (int)n, d_a, (int)n, &lwork));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, std::max(lwork, 1) * sizeof(T)));

        // Warmup sytrf
        CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::sytrf(cs, CUBLAS_FILL_MODE_LOWER, (int)n, d_a, (int)n, d_ipiv32,
                                        d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_fac;
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(Traits<T>::sytrf(cs, CUBLAS_FILL_MODE_LOWER, (int)n, d_a, (int)n,
                                            d_ipiv32, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            t_fac.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        // Convert 32-bit ipiv to 64-bit for cusolverDnXsytrs (outside timing loop)
        std::vector<int> h_ipiv32(n);
        std::vector<int64_t> h_ipiv64(n);
        CHECK_CUDA(cudaMemcpy(h_ipiv32.data(), d_ipiv32, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) h_ipiv64[i] = static_cast<int64_t>(h_ipiv32[i]);
        CHECK_CUDA(cudaMemcpy(d_ipiv64, h_ipiv64.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));

        size_t ws_dev = 0, ws_host = 0;
        CHECK_CUSOLVER(cusolverDnXsytrs_bufferSize(
            cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs, Traits<T>::REAL_TYPE, d_a,
            (int64_t)n, d_ipiv64, Traits<T>::REAL_TYPE, d_b, (int64_t)n, &ws_dev, &ws_host));
        void* d_sbuf = nullptr;
        if (ws_dev > 0) CHECK_CUDA(cudaMalloc(&d_sbuf, ws_dev));
        std::vector<uint8_t> h_sbuf(std::max<size_t>(ws_host, 1));

        // Warmup sytrs
        CHECK_CUDA(cudaMemcpy(d_b, d_b_orig, n * nrhs * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnXsytrs(
            cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs, Traits<T>::REAL_TYPE, d_a,
            (int64_t)n, d_ipiv64, Traits<T>::REAL_TYPE, d_b, (int64_t)n, d_sbuf, ws_dev,
            h_sbuf.data(), ws_host, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_solve;
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_b, d_b_orig, n * nrhs * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(cusolverDnXsytrs(
                cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs, Traits<T>::REAL_TYPE, d_a,
                (int64_t)n, d_ipiv64, Traits<T>::REAL_TYPE, d_b, (int64_t)n, d_sbuf, ws_dev,
                h_sbuf.data(), ws_host, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            t_solve.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        printf("[NATIVE SYTRF n=%4zu %s] sytrf=%7.2f ms | sytrs(nrhs=32)=%6.2f ms\n",
               n, Traits<T>::NAME, median_ms(t_fac), median_ms(t_solve));

        if (d_sbuf) CHECK_CUDA(cudaFree(d_sbuf));
        CHECK_CUDA(cudaFree(d_work));
        CHECK_CUDA(cudaFree(d_a_orig));
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_b_orig));
        CHECK_CUDA(cudaFree(d_b));
        CHECK_CUDA(cudaFree(d_ipiv32));
        CHECK_CUDA(cudaFree(d_ipiv64));
        CHECK_CUDA(cudaFree(d_info));
    }
}

template <typename T>
static void bench_full_refactor_baseline(cusolverDnHandle_t cs) {
    printf("\n--- 3. Native cuSOLVER Full Refactorization Baseline (potrf / geqrf, %s) ---\n",
           Traits<T>::NAME);
    const size_t sizes[3] = {512, 1024, 2048};
    const int reps_arr[3] = {5, 5, 3};

    for (int si = 0; si < 3; ++si) {
        size_t n = sizes[si];
        int reps = reps_arr[si];
        auto a_h = make_spd_host<T>(n, 30000ULL + n * 13ULL);
        T *d_a_orig = nullptr, *d_a = nullptr, *d_tau = nullptr;
        int* d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a_orig, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a_orig, a_h.data(), n * n * sizeof(T), cudaMemcpyHostToDevice));

        int lw_pot = 0, lw_qr = 0;
        CHECK_CUSOLVER(Traits<T>::potrf_buf(cs, CUBLAS_FILL_MODE_LOWER, (int)n, d_a, (int)n, &lw_pot));
        CHECK_CUSOLVER(Traits<T>::geqrf_buf(cs, (int)n, (int)n, d_a, (int)n, &lw_qr));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, std::max({lw_pot, lw_qr, 1}) * sizeof(T)));

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::potrf(cs, CUBLAS_FILL_MODE_LOWER, (int)n, d_a, (int)n, d_work, lw_pot, d_info));
        CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::geqrf(cs, (int)n, (int)n, d_a, (int)n, d_tau, d_work, lw_qr, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_pot, t_qr;
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(Traits<T>::potrf(cs, CUBLAS_FILL_MODE_LOWER, (int)n, d_a, (int)n, d_work, lw_pot, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            t_pot.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            CHECK_CUDA(cudaMemcpy(d_a, d_a_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(Traits<T>::geqrf(cs, (int)n, (int)n, d_a, (int)n, d_tau, d_work, lw_qr, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t1 = std::chrono::high_resolution_clock::now();
            t_qr.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        printf("[NATIVE REFAC n=%4zu %s] potrf=%6.3f ms | geqrf=%6.3f ms\n",
               n, Traits<T>::NAME, median_ms(t_pot), median_ms(t_qr));

        CHECK_CUDA(cudaFree(d_work));
        CHECK_CUDA(cudaFree(d_a_orig));
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_tau));
        CHECK_CUDA(cudaFree(d_info));
    }
}

template <typename T>
static void bench_vbatched(cublasHandle_t cb, cusolverDnHandle_t cs) {
    printf("\n--- 4. Native CUDA Grouped-Batched BLAS/LAPACK (1,000 blocks 4..64, %s) ---\n",
           Traits<T>::NAME);
    const size_t batch = 1000;
    const int table[8] = {4, 8, 12, 16, 24, 32, 48, 64};
    const int nrhs_trsm = 16;

    // Group blocks by size (8 size buckets = best-case native CUDA representation)
    std::vector<int> group_indices[8];
    for (size_t bi = 0; bi < batch; ++bi) group_indices[bi % 8].push_back((int)bi);

    std::vector<T> h_spd, h_gen, h_bsq, h_brhs, h_csq;
    std::vector<size_t> off_sq(batch), off_rhs(batch), off_tau(batch);
    size_t tot_sq = 0, tot_rhs = 0, tot_tau = 0;
    for (int g = 0; g < 8; ++g) {
        int s = table[g];
        for (int bi : group_indices[g]) {
            off_sq[bi] = tot_sq;
            off_rhs[bi] = tot_rhs;
            off_tau[bi] = tot_tau;
            auto spd = make_spd_host<T>(s, 40000ULL + (uint64_t)bi * 131ULL);
            auto gen = make_nonsym_host<T>(s, 50000ULL + (uint64_t)bi * 137ULL);
            h_spd.insert(h_spd.end(), spd.begin(), spd.end());
            h_gen.insert(h_gen.end(), gen.begin(), gen.end());
            for (int i = 0; i < s * s; ++i)
                h_bsq.push_back(static_cast<T>(det_val(60000ULL + (uint64_t)bi * 4096ULL + i)));
            for (int i = 0; i < s * nrhs_trsm; ++i)
                h_brhs.push_back(static_cast<T>(det_val(70000ULL + (uint64_t)bi * 1024ULL + i)));
            tot_sq += (size_t)s * s;
            tot_rhs += (size_t)s * nrhs_trsm;
            tot_tau += (size_t)s;
        }
    }
    h_csq.assign(tot_sq, T(0));

    T *d_spd_orig = nullptr, *d_spd = nullptr, *d_l = nullptr;
    T *d_gen_orig = nullptr, *d_gen = nullptr;
    T *d_bsq = nullptr, *d_brhs_orig = nullptr, *d_brhs = nullptr, *d_csq = nullptr, *d_tau = nullptr;
    int *d_ipiv = nullptr, *d_info = nullptr;
    CHECK_CUDA(cudaMalloc(&d_spd_orig, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_spd, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_l, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_gen_orig, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_gen, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_bsq, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_brhs_orig, tot_rhs * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_brhs, tot_rhs * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_csq, tot_sq * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tau, tot_tau * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ipiv, tot_tau * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_info, batch * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(d_spd_orig, h_spd.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gen_orig, h_gen.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bsq, h_bsq.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_brhs_orig, h_brhs.data(), tot_rhs * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_csq, h_csq.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));

    // Build device pointer arrays ordered by group
    std::vector<T*> hp_spd(batch), hp_l(batch), hp_gen(batch), hp_bsq(batch), hp_brhs(batch),
        hp_csq(batch), hp_tau(batch);
    int g_offset[8], g_size[8];
    int cursor = 0;
    for (int g = 0; g < 8; ++g) {
        g_offset[g] = cursor;
        g_size[g] = (int)group_indices[g].size();
        for (int bi : group_indices[g]) {
            hp_spd[cursor] = d_spd + off_sq[bi];
            hp_l[cursor] = d_l + off_sq[bi];
            hp_gen[cursor] = d_gen + off_sq[bi];
            hp_bsq[cursor] = d_bsq + off_sq[bi];
            hp_brhs[cursor] = d_brhs + off_rhs[bi];
            hp_csq[cursor] = d_csq + off_sq[bi];
            hp_tau[cursor] = d_tau + off_tau[bi];
            ++cursor;
        }
    }
    T **dp_spd = nullptr, **dp_l = nullptr, **dp_gen = nullptr, **dp_bsq = nullptr,
      **dp_brhs = nullptr, **dp_csq = nullptr, **dp_tau = nullptr;
    CHECK_CUDA(cudaMalloc(&dp_spd, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_l, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_gen, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_bsq, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_brhs, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_csq, batch * sizeof(T*)));
    CHECK_CUDA(cudaMalloc(&dp_tau, batch * sizeof(T*)));
    CHECK_CUDA(cudaMemcpy(dp_spd, hp_spd.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_l, hp_l.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_gen, hp_gen.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_bsq, hp_bsq.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_brhs, hp_brhs.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_csq, hp_csq.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dp_tau, hp_tau.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));

    // Pre-factorize d_l for trsm
    CHECK_CUDA(cudaMemcpy(d_l, d_spd_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int g = 0; g < 8; ++g) {
        CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, table[g],
                                                dp_l + g_offset[g], table[g], d_info + g_offset[g],
                                                g_size[g]));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cublasOperation_t ops_n[8];
    int m_arr[8], n_arr[8], k_arr[8], ld_arr[8];
    T alpha_arr[8], beta_arr[8];
    for (int g = 0; g < 8; ++g) {
        ops_n[g] = CUBLAS_OP_N;
        m_arr[g] = n_arr[g] = k_arr[g] = ld_arr[g] = table[g];
        alpha_arr[g] = T(1);
        beta_arr[g] = T(0);
    }
    T one = T(1);

    // Warmup
    CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
    CHECK_CUBLAS(Traits<T>::gemm_grouped(cb, ops_n, ops_n, m_arr, n_arr, k_arr, alpha_arr,
                                         dp_gen, ld_arr, dp_bsq, ld_arr, beta_arr, dp_csq, ld_arr,
                                         8, g_size));
    CHECK_CUDA(cudaMemcpy(d_brhs, d_brhs_orig, tot_rhs * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int g = 0; g < 8; ++g)
        CHECK_CUBLAS(Traits<T>::trsm_batched(cb, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                             CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, table[g], nrhs_trsm,
                                             &one, dp_l + g_offset[g], table[g],
                                             dp_brhs + g_offset[g], table[g], g_size[g]));
    CHECK_CUDA(cudaMemcpy(d_spd, d_spd_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int g = 0; g < 8; ++g)
        CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, table[g],
                                                dp_spd + g_offset[g], table[g],
                                                d_info + g_offset[g], g_size[g]));
    CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
    {
        int ipiv_off = 0;
        for (int g = 0; g < 8; ++g) {
            CHECK_CUBLAS(Traits<T>::getrf_batched(cb, table[g], dp_gen + g_offset[g], table[g],
                                                  d_ipiv + ipiv_off,
                                                  d_info + g_offset[g], g_size[g]));
            ipiv_off += g_size[g] * table[g];
        }
    }
    CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int g = 0; g < 8; ++g) {
        int info_g = 0;
        CHECK_CUBLAS(Traits<T>::geqrf_batched(cb, table[g], table[g], dp_gen + g_offset[g],
                                              table[g], dp_tau + g_offset[g], &info_g, g_size[g]));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> t_gemm, t_trsm, t_potrf, t_getrf, t_geqrf;
    for (int r = 0; r < 5; ++r) {
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        CHECK_CUBLAS(Traits<T>::gemm_grouped(cb, ops_n, ops_n, m_arr, n_arr, k_arr, alpha_arr,
                                             dp_gen, ld_arr, dp_bsq, ld_arr, beta_arr, dp_csq,
                                             ld_arr, 8, g_size));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        t_gemm.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        CHECK_CUDA(cudaMemcpy(d_brhs, d_brhs_orig, tot_rhs * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        for (int g = 0; g < 8; ++g)
            CHECK_CUBLAS(Traits<T>::trsm_batched(cb, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                                 CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, table[g],
                                                 nrhs_trsm, &one, dp_l + g_offset[g], table[g],
                                                 dp_brhs + g_offset[g], table[g], g_size[g]));
        CHECK_CUDA(cudaDeviceSynchronize());
        t1 = std::chrono::high_resolution_clock::now();
        t_trsm.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        CHECK_CUDA(cudaMemcpy(d_spd, d_spd_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        for (int g = 0; g < 8; ++g)
            CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, table[g],
                                                    dp_spd + g_offset[g], table[g],
                                                    d_info + g_offset[g], g_size[g]));
        CHECK_CUDA(cudaDeviceSynchronize());
        t1 = std::chrono::high_resolution_clock::now();
        t_potrf.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        int ipiv_off = 0;
        for (int g = 0; g < 8; ++g) {
            CHECK_CUBLAS(Traits<T>::getrf_batched(cb, table[g], dp_gen + g_offset[g], table[g],
                                                  d_ipiv + ipiv_off, d_info + g_offset[g],
                                                  g_size[g]));
            ipiv_off += g_size[g] * table[g];
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        t1 = std::chrono::high_resolution_clock::now();
        t_getrf.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        for (int g = 0; g < 8; ++g) {
            int info_g = 0;
            CHECK_CUBLAS(Traits<T>::geqrf_batched(cb, table[g], table[g], dp_gen + g_offset[g],
                                                  table[g], dp_tau + g_offset[g], &info_g,
                                                  g_size[g]));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        t1 = std::chrono::high_resolution_clock::now();
        t_geqrf.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    printf("[NATIVE VBAT 1000x(4..64) %s] gemm=%6.3f ms | trsm=%6.3f ms | potrf=%6.3f ms | getrf=%6.3f ms | geqrf=%6.3f ms\n",
           Traits<T>::NAME, median_ms(t_gemm), median_ms(t_trsm), median_ms(t_potrf),
           median_ms(t_getrf), median_ms(t_geqrf));

    CHECK_CUDA(cudaFree(d_spd_orig));
    CHECK_CUDA(cudaFree(d_spd));
    CHECK_CUDA(cudaFree(d_l));
    CHECK_CUDA(cudaFree(d_gen_orig));
    CHECK_CUDA(cudaFree(d_gen));
    CHECK_CUDA(cudaFree(d_bsq));
    CHECK_CUDA(cudaFree(d_brhs_orig));
    CHECK_CUDA(cudaFree(d_brhs));
    CHECK_CUDA(cudaFree(d_csq));
    CHECK_CUDA(cudaFree(d_tau));
    CHECK_CUDA(cudaFree(d_ipiv));
    CHECK_CUDA(cudaFree(d_info));
    CHECK_CUDA(cudaFree(dp_spd));
    CHECK_CUDA(cudaFree(dp_l));
    CHECK_CUDA(cudaFree(dp_gen));
    CHECK_CUDA(cudaFree(dp_bsq));
    CHECK_CUDA(cudaFree(dp_brhs));
    CHECK_CUDA(cudaFree(dp_csq));
    CHECK_CUDA(cudaFree(dp_tau));
}

template <typename T>
static void bench_batched_spectral(cusolverDnHandle_t cs) {
    printf("\n--- 5. Native cuSOLVER syevjBatched & gesvdjBatched (%s) ---\n", Traits<T>::NAME);
    syevjInfo_t sy_info;
    gesvdjInfo_t sv_info;
    CHECK_CUSOLVER(cusolverDnCreateSyevjInfo(&sy_info));
    CHECK_CUSOLVER(cusolverDnXsyevjSetTolerance(sy_info, Traits<T>::TOL));
    CHECK_CUSOLVER(cusolverDnXsyevjSetMaxSweeps(sy_info, 50));
    CHECK_CUSOLVER(cusolverDnXsyevjSetSortEig(sy_info, 1));

    CHECK_CUSOLVER(cusolverDnCreateGesvdjInfo(&sv_info));
    CHECK_CUSOLVER(cusolverDnXgesvdjSetTolerance(sv_info, Traits<T>::TOL));
    CHECK_CUSOLVER(cusolverDnXgesvdjSetMaxSweeps(sv_info, 50));
    CHECK_CUSOLVER(cusolverDnXgesvdjSetSortEig(sv_info, 1));

    const struct {
        int batch;
        int n;
    } cases[4] = {{10000, 3}, {4096, 8}, {1024, 16}, {256, 32}};

    for (auto tc : cases) {
        size_t batch = tc.batch, n = tc.n;
        std::vector<T> sym_h(batch * n * n), gen_h(batch * n * n);
        for (size_t bi = 0; bi < batch; ++bi) {
            auto spd = make_spd_host<T>(n, 80000ULL + bi * 97ULL);
            auto gen = make_nonsym_host<T>(n, 90000ULL + bi * 101ULL);
            std::memcpy(sym_h.data() + bi * n * n, spd.data(), n * n * sizeof(T));
            std::memcpy(gen_h.data() + bi * n * n, gen.data(), n * n * sizeof(T));
        }

        T *d_sym_orig = nullptr, *d_sym = nullptr, *d_w = nullptr;
        T *d_gen_orig = nullptr, *d_gen = nullptr, *d_s = nullptr, *d_u = nullptr, *d_v = nullptr;
        int* d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sym_orig, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sym, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, batch * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen_orig, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_s, batch * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_u, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_v, batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, batch * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_sym_orig, sym_h.data(), batch * n * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gen_orig, gen_h.data(), batch * n * n * sizeof(T), cudaMemcpyHostToDevice));

        int lw_sy = 0, lw_sv = 0;
        CHECK_CUSOLVER(Traits<T>::syevj_batched_buf(
            cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, (int)n, d_sym, (int)n, d_w,
            &lw_sy, sy_info, (int)batch));
        CHECK_CUSOLVER(Traits<T>::gesvdj_batched_buf(
            cs, CUSOLVER_EIG_MODE_VECTOR, (int)n, (int)n, d_gen, (int)n, d_s, d_u, (int)n, d_v,
            (int)n, &lw_sv, sv_info, (int)batch));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, std::max({lw_sy, lw_sv, 1}) * sizeof(T)));

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_sym, d_sym_orig, batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::syevj_batched(
            cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, (int)n, d_sym, (int)n, d_w,
            d_work, lw_sy, d_info, sy_info, (int)batch));
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::gesvdj_batched(
            cs, CUSOLVER_EIG_MODE_VECTOR, (int)n, (int)n, d_gen, (int)n, d_s, d_u, (int)n, d_v,
            (int)n, d_work, lw_sv, d_info, sv_info, (int)batch));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_sy, t_sv;
        for (int r = 0; r < 5; ++r) {
            CHECK_CUDA(cudaMemcpy(d_sym, d_sym_orig, batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(Traits<T>::syevj_batched(
                cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, (int)n, d_sym, (int)n, d_w,
                d_work, lw_sy, d_info, sy_info, (int)batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            t_sy.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            CHECK_CUDA(cudaMemcpy(d_gen, d_gen_orig, batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::high_resolution_clock::now();
            CHECK_CUSOLVER(Traits<T>::gesvdj_batched(
                cs, CUSOLVER_EIG_MODE_VECTOR, (int)n, (int)n, d_gen, (int)n, d_s, d_u, (int)n, d_v,
                (int)n, d_work, lw_sv, d_info, sv_info, (int)batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t1 = std::chrono::high_resolution_clock::now();
            t_sv.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        printf("[NATIVE BSPEC %5zux(%2zux%-2zu) %s] syevjBatched=%7.3f ms | gesvdjBatched=%7.3f ms\n",
               batch, n, n, Traits<T>::NAME, median_ms(t_sy), median_ms(t_sv));

        CHECK_CUDA(cudaFree(d_work));
        CHECK_CUDA(cudaFree(d_sym_orig));
        CHECK_CUDA(cudaFree(d_sym));
        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_gen_orig));
        CHECK_CUDA(cudaFree(d_gen));
        CHECK_CUDA(cudaFree(d_s));
        CHECK_CUDA(cudaFree(d_u));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_info));
    }

    CHECK_CUSOLVER(cusolverDnDestroySyevjInfo(sy_info));
    CHECK_CUSOLVER(cusolverDnDestroyGesvdjInfo(sv_info));
}

template <typename T>
static void run_all(cublasHandle_t cb, cusolverDnHandle_t cs) {
    printf("\n======================================================================\n");
    printf("  Dense Spectral, Bunch-Kaufman & Rank Updates Native CUDA 12.8 Baseline (%s)\n", Traits<T>::NAME);
    printf("======================================================================\n");
    bench_geev<T>(cs);
    bench_sytrf<T>(cs);
    bench_full_refactor_baseline<T>(cs);
    bench_vbatched<T>(cb, cs);
    bench_batched_spectral<T>(cs);
}

int main() {
    cublasHandle_t cb;
    cusolverDnHandle_t cs;
    CHECK_CUBLAS(cublasCreate(&cb));
    CHECK_CUSOLVER(cusolverDnCreate(&cs));

    run_all<double>(cb, cs);
    run_all<float>(cb, cs);

    CHECK_CUSOLVER(cusolverDnDestroy(cs));
    CHECK_CUBLAS(cublasDestroy(cb));
    return 0;
}
