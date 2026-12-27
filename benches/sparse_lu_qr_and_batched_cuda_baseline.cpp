// Native NVIDIA cuBLAS + cuSOLVER + cuDSS reference benchmark matching
// benches/sparse_lu_qr_and_batched.rs on identical workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/sparse_lu_qr_and_batched_cuda_baseline.cpp -lcudart -lcublas -lcusolver -lcudss \
//     -o target/sparse_lu_qr_and_batched_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/sparse_lu_qr_and_batched_cuda_baseline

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

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CHECK_CUBLAS(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUSOLVER(x) do { cusolverStatus_t e = (x); if (e != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUDSS(x) do { cudssStatus_t e = (x); if (e != CUDSS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuDSS err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)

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

static double det_val(uint64_t seed) {
    double u = double(splitmix64(seed) >> 11) * (1.0 / double(1ULL << 53));
    return 2.0 * u - 1.0;
}

template <typename T> constexpr cudaDataType cuda_dtype();
template <> constexpr cudaDataType cuda_dtype<double>() { return CUDA_R_64F; }
template <> constexpr cudaDataType cuda_dtype<float>() { return CUDA_R_32F; }

template <typename T> constexpr const char* type_name();
template <> constexpr const char* type_name<double>() { return "f64"; }
template <> constexpr const char* type_name<float>() { return "f32"; }

// Typed wrappers
static cusolverStatus_t call_sygvd_buf(
    cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const double* a, int lda, const double* b, int ldb, const double* w, int* lwork) {
    return cusolverDnDsygvd_bufferSize(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork);
}
static cusolverStatus_t call_sygvd_buf(
    cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const float* a, int lda, const float* b, int ldb, const float* w, int* lwork) {
    return cusolverDnSsygvd_bufferSize(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork);
}
static cusolverStatus_t call_sygvd(
    cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, double* a, int lda, double* b, int ldb, double* w, double* work, int lwork, int* info) {
    return cusolverDnDsygvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info);
}
static cusolverStatus_t call_sygvd(
    cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, float* a, int lda, float* b, int ldb, float* w, float* work, int lwork, int* info) {
    return cusolverDnSsygvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info);
}

static cublasStatus_t call_getrf_batched(
    cublasHandle_t h, int n, double* const a[], int lda, int* piv, int* info, int batch) {
    return cublasDgetrfBatched(h, n, a, lda, piv, info, batch);
}
static cublasStatus_t call_getrf_batched(
    cublasHandle_t h, int n, float* const a[], int lda, int* piv, int* info, int batch) {
    return cublasSgetrfBatched(h, n, a, lda, piv, info, batch);
}
static cublasStatus_t call_getrs_batched(
    cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
    const double* const a[], int lda, const int* piv, double* const b[], int ldb, int* info, int batch) {
    return cublasDgetrsBatched(h, trans, n, nrhs, a, lda, piv, b, ldb, info, batch);
}
static cublasStatus_t call_getrs_batched(
    cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
    const float* const a[], int lda, const int* piv, float* const b[], int ldb, int* info, int batch) {
    return cublasSgetrsBatched(h, trans, n, nrhs, a, lda, piv, b, ldb, info, batch);
}
static cublasStatus_t call_geqrf_batched(
    cublasHandle_t h, int m, int n, double* const a[], int lda, double* const tau[], int* info, int batch) {
    return cublasDgeqrfBatched(h, m, n, a, lda, tau, info, batch);
}
static cublasStatus_t call_geqrf_batched(
    cublasHandle_t h, int m, int n, float* const a[], int lda, float* const tau[], int* info, int batch) {
    return cublasSgeqrfBatched(h, m, n, a, lda, tau, info, batch);
}

template <typename T>
static void build_convdiff_2d(int g, double bx, double by,
                              std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0 - by)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0 - bx)); }
            ci.push_back(u); vals.push_back(T(4.5 + std::abs(bx) + std::abs(by)));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0 + bx)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0 + by)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_convdiff_3d(int nx, int ny, int nz,
                              std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = nx * ny * nz;
    auto idx = [&](int x, int y, int z) { return x + nx * (y + ny * z); };
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(7 * n); vals.reserve(7 * n);
    rp.push_back(0);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int u = idx(x, y, z);
                std::vector<std::pair<int, double>> row;
                if (z > 0) row.push_back({idx(x, y, z - 1), -1.3});
                if (y > 0) row.push_back({idx(x, y - 1, z), -1.2});
                if (x > 0) row.push_back({idx(x - 1, y, z), -1.1});
                row.push_back({u, 7.2});
                if (x + 1 < nx) row.push_back({idx(x + 1, y, z), -0.7});
                if (y + 1 < ny) row.push_back({idx(x, y + 1, z), -0.6});
                if (z + 1 < nz) row.push_back({idx(x, y, z + 1), -0.5});
                std::sort(row.begin(), row.end());
                for (auto& kv : row) { ci.push_back(kv.first); vals.push_back(T(kv.second)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void bench_sygvd(cusolverDnHandle_t sol) {
    printf("\n=== 1. cuSOLVER sygvd (%s) ===\n", type_name<T>());
    for (int n : {512, 1024}) {
        std::vector<T> a_host((size_t)n * n), b_host((size_t)n * n);
        double diag_b = double(n) * 1.5 + 10.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                double va = det_val((uint64_t)i * 53 + (uint64_t)j * 293 + 7);
                double vb = (i == j) ? diag_b : 0.25 * det_val((uint64_t)i * 131 + (uint64_t)j * 997 + 11);
                a_host[i + (size_t)j * n] = T(va);
                a_host[j + (size_t)i * n] = T(va);
                b_host[i + (size_t)j * n] = T(vb);
                b_host[j + (size_t)i * n] = T(vb);
            }
        }
        T *d_a0 = nullptr, *d_b0 = nullptr, *d_a = nullptr, *d_b = nullptr, *d_w = nullptr;
        int *d_info = nullptr;
        size_t bytes = (size_t)n * n * sizeof(T);
        CHECK_CUDA(cudaMalloc(&d_a0, bytes));
        CHECK_CUDA(cudaMalloc(&d_b0, bytes));
        CHECK_CUDA(cudaMalloc(&d_a, bytes));
        CHECK_CUDA(cudaMalloc(&d_b, bytes));
        CHECK_CUDA(cudaMalloc(&d_w, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a0, a_host.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b0, b_host.data(), bytes, cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(call_sygvd_buf(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                      CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_b, n, d_w, &lwork));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_a, d_a0, bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, d_b0, bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_sygvd(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_b, n, d_w, d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        int iters = (n <= 512) ? 5 : 3;
        std::vector<double> samples;
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, d_b0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(call_sygvd(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                      CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_b, n, d_w, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        printf("  cuSOLVER sygvd (Ax=lBx, Vec, Lower) n=%4d: %8.2f ms\n", n, median(samples));
        cudaFree(d_work); cudaFree(d_info); cudaFree(d_w);
        cudaFree(d_b); cudaFree(d_a); cudaFree(d_b0); cudaFree(d_a0);
    }
}

template <typename T>
static void bench_batched_lu(cublasHandle_t blas) {
    printf("\n=== 2. cuBLAS Batched LU (%s) ===\n", type_name<T>());
    struct Case { int batch, n, nrhs; };
    for (Case cs : {Case{65536, 6, 1}, Case{16384, 16, 4}, Case{4096, 32, 4}, Case{512, 64, 4}}) {
        int batch = cs.batch, n = cs.n, nrhs = cs.nrhs;
        size_t a_elems = (size_t)batch * n * n;
        size_t b_elems = (size_t)batch * n * nrhs;
        std::vector<T> a_host(a_elems), b_host(b_elems);
        for (int b = 0; b < batch; ++b) {
            uint64_t sb = (uint64_t)b * 9973;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    double v = det_val(sb + (uint64_t)j * 131 + (uint64_t)i * 17 + 3);
                    if (i == j) v += double(n) + 2.0;
                    a_host[(size_t)b * n * n + i + (size_t)j * n] = T(v);
                }
            }
            for (int j = 0; j < nrhs; ++j) {
                for (int i = 0; i < n; ++i) {
                    b_host[(size_t)b * n * nrhs + i + (size_t)j * n] =
                        T(det_val(sb + (uint64_t)j * 53 + (uint64_t)i * 7 + 1));
                }
            }
        }
        T *d_a0 = nullptr, *d_a = nullptr, *d_b0 = nullptr, *d_b = nullptr;
        T **d_aptr = nullptr, **d_bptr = nullptr;
        int *d_piv = nullptr, *d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a0, a_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, a_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b0, b_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, b_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_aptr, (size_t)batch * sizeof(T*)));
        CHECK_CUDA(cudaMalloc(&d_bptr, (size_t)batch * sizeof(T*)));
        CHECK_CUDA(cudaMalloc(&d_piv, (size_t)batch * n * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_info, (size_t)batch * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a0, a_host.data(), a_elems * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b0, b_host.data(), b_elems * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T*> h_aptr(batch), h_bptr(batch);
        for (int b = 0; b < batch; ++b) {
            h_aptr[b] = d_a + (size_t)b * n * n;
            h_bptr[b] = d_b + (size_t)b * n * nrhs;
        }
        CHECK_CUDA(cudaMemcpy(d_aptr, h_aptr.data(), (size_t)batch * sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bptr, h_bptr.data(), (size_t)batch * sizeof(T*), cudaMemcpyHostToDevice));

        int h_info = 0;
        // Warmup
        CHECK_CUDA(cudaMemcpy(d_a, d_a0, a_elems * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(call_getrf_batched(blas, n, d_aptr, n, d_piv, d_info, batch));
        CHECK_CUDA(cudaMemcpy(d_b, d_b0, b_elems * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(call_getrs_batched(blas, CUBLAS_OP_N, n, nrhs, d_aptr, n, d_piv, d_bptr, n, &h_info, batch));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_f, t_s;
        for (int it = 0; it < 7; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a0, a_elems * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUBLAS(call_getrf_batched(blas, n, d_aptr, n, d_piv, d_info, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            t_f.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            CHECK_CUDA(cudaMemcpy(d_b, d_b0, b_elems * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t2 = std::chrono::steady_clock::now();
            CHECK_CUBLAS(call_getrs_batched(blas, CUBLAS_OP_N, n, nrhs, d_aptr, n, d_piv, d_bptr, n, &h_info, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t3 = std::chrono::steady_clock::now();
            t_s.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        }
        double mf = median(t_f), ms = median(t_s);
        double gf = double(batch) * (2.0 / 3.0) * double(n) * n * n / (mf * 1e6);
        printf("  cuBLAS batched LU batch=%5d n=%2d nrhs=%d: getrf=%7.3f ms (%6.1f GFLOP/s) | getrs=%7.3f ms\n",
               batch, n, nrhs, mf, gf, ms);

        cudaFree(d_info); cudaFree(d_piv); cudaFree(d_bptr); cudaFree(d_aptr);
        cudaFree(d_b); cudaFree(d_b0); cudaFree(d_a); cudaFree(d_a0);
    }
}

template <typename T>
static void bench_batched_qr(cublasHandle_t blas) {
    printf("\n=== 3. cuBLAS Batched QR (%s) ===\n", type_name<T>());
    struct Case { int batch, m, n; };
    for (Case cs : {Case{16384, 16, 8}, Case{4096, 32, 16}, Case{512, 64, 32}}) {
        int batch = cs.batch, m = cs.m, n = cs.n;
        size_t a_elems = (size_t)batch * m * n;
        size_t t_elems = (size_t)batch * n;
        std::vector<T> a_host(a_elems);
        for (int b = 0; b < batch; ++b) {
            uint64_t sb = (uint64_t)b * 7919;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    double v = det_val(sb + (uint64_t)j * 131 + (uint64_t)i * 17 + 5);
                    if (i == j) v += 3.0;
                    a_host[(size_t)b * m * n + i + (size_t)j * m] = T(v);
                }
            }
        }
        T *d_a0 = nullptr, *d_a = nullptr, *d_tau = nullptr;
        T **d_aptr = nullptr, **d_tptr = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a0, a_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, a_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, t_elems * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_aptr, (size_t)batch * sizeof(T*)));
        CHECK_CUDA(cudaMalloc(&d_tptr, (size_t)batch * sizeof(T*)));
        CHECK_CUDA(cudaMemcpy(d_a0, a_host.data(), a_elems * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T*> h_aptr(batch), h_tptr(batch);
        for (int b = 0; b < batch; ++b) {
            h_aptr[b] = d_a + (size_t)b * m * n;
            h_tptr[b] = d_tau + (size_t)b * n;
        }
        CHECK_CUDA(cudaMemcpy(d_aptr, h_aptr.data(), (size_t)batch * sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tptr, h_tptr.data(), (size_t)batch * sizeof(T*), cudaMemcpyHostToDevice));

        int h_info = 0;
        CHECK_CUDA(cudaMemcpy(d_a, d_a0, a_elems * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(call_geqrf_batched(blas, m, n, d_aptr, m, d_tptr, &h_info, batch));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_qr;
        for (int it = 0; it < 7; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a0, a_elems * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUBLAS(call_geqrf_batched(blas, m, n, d_aptr, m, d_tptr, &h_info, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            t_qr.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double mq = median(t_qr);
        double gf = double(batch) * (2.0 * m * n * n - (2.0 / 3.0) * n * n * n) / (mq * 1e6);
        printf("  cuBLAS batched QR batch=%5d %2dx%2d: geqrf=%7.3f ms (%6.1f GFLOP/s)\n",
               batch, m, n, mq, gf);

        cudaFree(d_tptr); cudaFree(d_aptr); cudaFree(d_tau); cudaFree(d_a); cudaFree(d_a0);
    }
}

template <typename T>
static void bench_cudss_lu(cudssHandle_t cudss) {
    printf("\n=== 4. cuDSS Unsymmetric LU (%s) ===\n", type_name<T>());
    struct Grid { const char* name; int kind, a, b, c; };
    for (Grid g : {
        Grid{"2D 128x128", 2, 128, 128, 1},
        Grid{"2D 256x256", 2, 256, 256, 1},
        Grid{"3D 24x24x24", 3, 24, 24, 24},
    }) {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        if (g.kind == 2) build_convdiff_2d(g.a, 0.6, -0.4, rp, ci, vals);
        else build_convdiff_3d(g.a, g.b, g.c, rp, ci, vals);
        int n = (int)rp.size() - 1;
        int nnz = (int)vals.size();

        int *d_rp = nullptr, *d_ci = nullptr;
        T *d_vals = nullptr, *d_b1 = nullptr, *d_x1 = nullptr, *d_b4 = nullptr, *d_x4 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b1, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x1, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b4, (size_t)n * 4 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x4, (size_t)n * 4 * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T> hb1(n), hb4((size_t)n * 4);
        for (int i = 0; i < n; ++i) hb1[i] = T(det_val((uint64_t)i * 17 + 3));
        for (int i = 0; i < n * 4; ++i) hb4[i] = T(det_val((uint64_t)i * 31 + 5));
        CHECK_CUDA(cudaMemcpy(d_b1, hb1.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b4, hb4.data(), (size_t)n * 4 * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg;
        cudssData_t data;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));

        cudssMatrix_t matA, matB1, matX1, matB4, matX4;
        CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_vals,
                                         CUDA_R_32I, cuda_dtype<T>(), CUDSS_MTYPE_GENERAL,
                                         CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&matB1, n, 1, n, d_b1, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&matX1, n, 1, n, d_x1, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&matB4, n, 4, n, d_b4, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&matX4, n, 4, n, d_x4, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

        auto t_sym0 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX1, matB1));
        CHECK_CUDA(cudaDeviceSynchronize());
        double ms_sym = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sym0).count();

        // Warmup
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX1, matB1));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX1, matB1));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX4, matB4));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> tf, ts1, ts4;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX1, matB1));
            CHECK_CUDA(cudaDeviceSynchronize());
            tf.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            auto t1 = std::chrono::steady_clock::now();
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX1, matB1));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts1.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());

            auto t2 = std::chrono::steady_clock::now();
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX4, matB4));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts4.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count());
        }
        printf("  cuDSS LU %-12s n=%6d | sym=%6.1fms fac=%7.2fms sol1=%6.2fms sol4=%6.2fms\n",
               g.name, n, ms_sym, median(tf), median(ts1), median(ts4));

        cudssMatrixDestroy(matX4); cudssMatrixDestroy(matB4);
        cudssMatrixDestroy(matX1); cudssMatrixDestroy(matB1); cudssMatrixDestroy(matA);
        cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
        cudaFree(d_x4); cudaFree(d_b4); cudaFree(d_x1); cudaFree(d_b1);
        cudaFree(d_vals); cudaFree(d_ci); cudaFree(d_rp);
    }
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Native CUDA Sparse LU/QR & Batched Solvers Baseline on %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    cublasHandle_t blas;
    cusolverDnHandle_t sol;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));
    CHECK_CUDSS(cudssCreate(&cudss));

    bench_sygvd<double>(sol);
    bench_batched_lu<double>(blas);
    bench_batched_qr<double>(blas);
    bench_cudss_lu<double>(cudss);

    bench_sygvd<float>(sol);
    bench_batched_lu<float>(blas);
    bench_batched_qr<float>(blas);
    bench_cudss_lu<float>(cudss);

    cudssDestroy(cudss);
    cusolverDnDestroy(sol);
    cublasDestroy(blas);
    return 0;
}
