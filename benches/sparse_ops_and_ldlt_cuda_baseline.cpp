// Native NVIDIA cuSPARSE + cuSOLVER + cuDSS reference benchmark matching
// benches/sparse_ops_and_ldlt.rs on identical workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/sparse_ops_and_ldlt_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/sparse_ops_and_ldlt_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/sparse_ops_and_ldlt_cuda_baseline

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

// Matrix builders matching benches/sparse_ops_and_ldlt.rs identically
template <typename T>
static void build_poisson_2d(int g, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0)); }
            ci.push_back(u); vals.push_back(T(4.0 + shift));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_poisson_3d(int nx, int ny, int nz, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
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
                if (z > 0) row.push_back({idx(x, y, z - 1), -1.0});
                if (y > 0) row.push_back({idx(x, y - 1, z), -1.0});
                if (x > 0) row.push_back({idx(x - 1, y, z), -1.0});
                row.push_back({u, 6.0 + shift});
                if (x + 1 < nx) row.push_back({idx(x + 1, y, z), -1.0});
                if (y + 1 < ny) row.push_back({idx(x, y + 1, z), -1.0});
                if (z + 1 < nz) row.push_back({idx(x, y, z + 1), -1.0});
                std::sort(row.begin(), row.end());
                for (auto& kv : row) { ci.push_back(kv.first); vals.push_back(T(kv.second)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void build_bsr_grid(int mb, int b, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(mb + 1); ci.reserve(mb * 7); vals.reserve((size_t)mb * 7 * b * b);
    rp.push_back(0);
    const int offsets[7] = {-128, -16, -1, 0, 1, 16, 128};
    for (int r = 0; r < mb; ++r) {
        for (int off : offsets) {
            int c = r + off;
            if (c >= 0 && c < mb) {
                ci.push_back(c);
                for (int bc = 0; bc < b; ++bc) {
                    for (int br = 0; br < b; ++br) {
                        double v = (off == 0 && br == bc)
                            ? 10.0
                            : 0.25 * det_val(((uint64_t)(r * 31 + c) * 17 + br * b + bc));
                        vals.push_back(T(v));
                    }
                }
            }
        }
        rp.push_back((int)ci.size());
    }
}

template <typename T>
static void build_rect_jacobian(int m, int k, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(m + 1); ci.reserve(m * 5); vals.reserve(m * 5);
    rp.push_back(0);
    for (int r = 0; r < m; ++r) {
        int base = (int)(((int64_t)r * k) / m);
        int cols[5] = {base % k, (base + 1) % k, (base + 3) % k, (base + 17) % k, (base + 63) % k};
        std::sort(cols, cols + 5);
        int prev = -1;
        for (int c : cols) {
            if (c != prev) {
                ci.push_back(c);
                vals.push_back(T(det_val((uint64_t)(r * 13 + c + 1))));
                prev = c;
            }
        }
        rp.push_back((int)ci.size());
    }
}

template <typename T>
static std::vector<T> make_spd_dense(int n) {
    std::vector<T> a((size_t)n * n, T(0));
    double diag = double(n) * 1.5 + 10.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            double v = (i == j) ? diag : 0.25 * det_val((uint64_t)i * 131 + (uint64_t)j * 997 + 7);
            a[i + (size_t)j * n] = T(v);
            a[j + (size_t)i * n] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_nonsym_dense(int m, int n, uint64_t seed_off) {
    std::vector<T> a((size_t)m * n, T(0));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double v = det_val((uint64_t)i * 131 + (uint64_t)j * 997 + seed_off);
            if (i == j) v += std::sqrt(double(std::min(m, n))) + 2.0;
            a[i + (size_t)j * m] = T(v);
        }
    }
    return a;
}

// Overloads for cuSOLVER & cuSPARSE typed calls
static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* a, int lda, int* sz) {
    return cusolverDnDpotrf_bufferSize(h, uplo, n, a, lda, sz);
}
static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* a, int lda, int* sz) {
    return cusolverDnSpotrf_bufferSize(h, uplo, n, a, lda, sz);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* a, int lda, double* w, int wsz, int* info) {
    return cusolverDnDpotrf(h, uplo, n, a, lda, w, wsz, info);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* a, int lda, float* w, int wsz, int* info) {
    return cusolverDnSpotrf(h, uplo, n, a, lda, w, wsz, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const double* a, int lda, double* b, int ldb, int* info) {
    return cusolverDnDpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const float* a, int lda, float* b, int ldb, int* info) {
    return cusolverDnSpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
}

static cusparseStatus_t call_bsrmv(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
    int mb, int nb, int nnzb, const double* alpha, cusparseMatDescr_t d,
    const double* val, const int* rp, const int* ci, int b, const double* x, const double* beta, double* y) {
    return cusparseDbsrmv(h, dir, op, mb, nb, nnzb, alpha, d, val, rp, ci, b, x, beta, y);
}
static cusparseStatus_t call_bsrmv(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
    int mb, int nb, int nnzb, const float* alpha, cusparseMatDescr_t d,
    const float* val, const int* rp, const int* ci, int b, const float* x, const float* beta, float* y) {
    return cusparseSbsrmv(h, dir, op, mb, nb, nnzb, alpha, d, val, rp, ci, b, x, beta, y);
}

static cusparseStatus_t call_csrgeam2_buf(cusparseHandle_t h, int m, int n, const double* a, cusparseMatDescr_t da, int nnza,
    const double* va, const int* rpa, const int* cia, const double* b, cusparseMatDescr_t db, int nnzb,
    const double* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, const double* vc, const int* rpc, const int* cic, size_t* sz) {
    return cusparseDcsrgeam2_bufferSizeExt(h, m, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, sz);
}
static cusparseStatus_t call_csrgeam2_buf(cusparseHandle_t h, int m, int n, const float* a, cusparseMatDescr_t da, int nnza,
    const float* va, const int* rpa, const int* cia, const float* b, cusparseMatDescr_t db, int nnzb,
    const float* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, const float* vc, const int* rpc, const int* cic, size_t* sz) {
    return cusparseScsrgeam2_bufferSizeExt(h, m, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, sz);
}
static cusparseStatus_t call_csrgeam2(cusparseHandle_t h, int m, int n, const double* a, cusparseMatDescr_t da, int nnza,
    const double* va, const int* rpa, const int* cia, const double* b, cusparseMatDescr_t db, int nnzb,
    const double* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, double* vc, int* rpc, int* cic, void* buf) {
    return cusparseDcsrgeam2(h, m, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, buf);
}
static cusparseStatus_t call_csrgeam2(cusparseHandle_t h, int m, int n, const float* a, cusparseMatDescr_t da, int nnza,
    const float* va, const int* rpa, const int* cia, const float* b, cusparseMatDescr_t db, int nnzb,
    const float* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, float* vc, int* rpc, int* cic, void* buf) {
    return cusparseScsrgeam2(h, m, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, buf);
}

static cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n, double* a, int lda, int* sz) {
    return cusolverDnDgetrf_bufferSize(h, m, n, a, lda, sz);
}
static cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n, float* a, int lda, int* sz) {
    return cusolverDnSgetrf_bufferSize(h, m, n, a, lda, sz);
}
static cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n, double* a, int lda, double* w, int* ipiv, int* info) {
    return cusolverDnDgetrf(h, m, n, a, lda, w, ipiv, info);
}
static cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n, float* a, int lda, float* w, int* ipiv, int* info) {
    return cusolverDnSgetrf(h, m, n, a, lda, w, ipiv, info);
}
static cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs, const double* a, int lda, const int* ipiv, double* b, int ldb, int* info) {
    return cusolverDnDgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}
static cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op, int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb, int* info) {
    return cusolverDnSgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}

static cusolverStatus_t call_syevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const double* a, int lda, const double* w, int* sz) {
    return cusolverDnDsyevd_bufferSize(h, jobz, uplo, n, a, lda, w, sz);
}
static cusolverStatus_t call_syevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const float* a, int lda, const float* w, int* sz) {
    return cusolverDnSsyevd_bufferSize(h, jobz, uplo, n, a, lda, w, sz);
}
static cusolverStatus_t call_syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, double* a, int lda, double* w, double* work, int lwork, int* info) {
    return cusolverDnDsyevd(h, jobz, uplo, n, a, lda, w, work, lwork, info);
}
static cusolverStatus_t call_syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, float* a, int lda, float* w, float* work, int lwork, int* info) {
    return cusolverDnSsyevd(h, jobz, uplo, n, a, lda, w, work, lwork, info);
}

static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* sz, double*) {
    return cusolverDnDgesvd_bufferSize(h, m, n, sz);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* sz, float*) {
    return cusolverDnSgesvd_bufferSize(h, m, n, sz);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m, int n,
    double* a, int lda, double* s, double* u, int ldu, double* vt, int ldvt, double* work, int lwork, double* rwork, int* info) {
    return cusolverDnDgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m, int n,
    float* a, int lda, float* s, float* u, int ldu, float* vt, int ldvt, float* work, int lwork, float* rwork, int* info) {
    return cusolverDnSgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);
}

template <typename T>
static void run_suite(cusparseHandle_t sp, cusolverDnHandle_t sol, cudssHandle_t dss) {
    using clock = std::chrono::steady_clock;
    auto elapsed_s = [](auto t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };

    printf("\n======================================================================\n");
    printf(" Native CUDA 12.8 Baseline (cuSPARSE/cuSOLVER/cuDSS) — dtype=%s\n", type_name<T>());
    printf("======================================================================\n");

    int* d_info = nullptr;
    CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));

    // ------------------------------------------------------------------------
    // [1] Upper Cholesky (potrf(U) & potrs(U))
    // ------------------------------------------------------------------------
    printf("\n[1] Upper Cholesky (cusolverDn*potrf(U) / potrs(U))\n");
    for (int n : {1024, 2048}) {
        int nrhs = 32;
        auto a_h = make_spd_dense<T>(n);
        auto b_h = make_nonsym_dense<T>(n, nrhs, 55);
        T *d_a_src, *d_a, *d_b_src, *d_b;
        CHECK_CUDA(cudaMalloc(&d_a_src, sizeof(T) * n * n));
        CHECK_CUDA(cudaMalloc(&d_a, sizeof(T) * n * n));
        CHECK_CUDA(cudaMalloc(&d_b_src, sizeof(T) * n * nrhs));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * n * nrhs));
        CHECK_CUDA(cudaMemcpy(d_a_src, a_h.data(), sizeof(T) * n * n, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_src, b_h.data(), sizeof(T) * n * nrhs, cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(call_potrf_buf(sol, CUBLAS_FILL_MODE_UPPER, n, d_a, n, &lwork));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, sizeof(T) * std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T) * n * n, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_potrf(sol, CUBLAS_FILL_MODE_UPPER, n, d_a, n, d_work, lwork, d_info));
        CHECK_CUDA(cudaMemcpy(d_b, d_b_src, sizeof(T) * n * nrhs, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_potrs(sol, CUBLAS_FILL_MODE_UPPER, n, nrhs, d_a, n, d_b, n, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        int iters = (n >= 2048) ? 5 : 7;
        std::vector<double> t_rf, t_rs;
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T) * n * n, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_potrf(sol, CUBLAS_FILL_MODE_UPPER, n, d_a, n, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_rf.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, sizeof(T) * n * nrhs, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_potrs(sol, CUBLAS_FILL_MODE_UPPER, n, nrhs, d_a, n, d_b, n, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_rs.push_back(elapsed_s(t0));
        }
        double rf_ms = median(t_rf) * 1e3;
        double rs_ms = median(t_rs) * 1e3;
        printf("  potrf(U) n=%4d: %7.3f ms (%7.1f GFLOP/s) | potrs(U) nrhs=%d: %6.3f ms (%6.1f GFLOP/s)\n",
               n, rf_ms, (double(n)*n*n/3.0)/(rf_ms*1e6), nrhs, rs_ms, (2.0*n*n*nrhs)/(rs_ms*1e6));
        cudaFree(d_work); cudaFree(d_a_src); cudaFree(d_a); cudaFree(d_b_src); cudaFree(d_b);
    }

    // ------------------------------------------------------------------------
    // [2] 64-bit CSR SpMV (cusparseSpMV with CUSPARSE_INDEX_64I)
    // ------------------------------------------------------------------------
    printf("\n[2] 64-bit CSR SpMV (cusparseSpMV CUSPARSE_INDEX_64I)\n");
    for (int g : {200, 400}) {
        std::vector<int> rp32, ci32; std::vector<T> vals;
        build_poisson_2d(g, 0.1, rp32, ci32, vals);
        int64_t n = (int64_t)g * g, nnz = (int64_t)vals.size();
        std::vector<int64_t> rp64(rp32.begin(), rp32.end()), ci64(ci32.begin(), ci32.end());
        std::vector<T> xh(n);
        for (int64_t i = 0; i < n; ++i) xh[i] = T(det_val(i));

        int64_t *d_rp, *d_ci; T *d_v, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int64_t) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int64_t) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp64.data(), sizeof(int64_t) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci64.data(), sizeof(int64_t) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA; cusparseDnVecDescr_t vecX, vecY;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
            CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, cuda_dtype<T>()));
        T alpha = T(1.0), beta = T(0.0);
        size_t bsz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
            cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &bsz));
        void* d_buf = nullptr;
        if (bsz > 0) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        for (int w = 0; w < 3; ++w)
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 15; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        double ms = median(times) * 1e3;
        double bytes = double((n + 1) * 8 + nnz * (8 + sizeof(T)) + 2 * n * sizeof(T));
        printf("  csr_spmv_i64 %dx%d (n=%6lld, nnz=%7lld): %6.3f ms (%6.1f GB/s)\n",
               g, g, (long long)n, (long long)nnz, ms, bytes / (ms * 1e6));
        if (d_buf) cudaFree(d_buf);
        cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_x); cudaFree(d_y);
    }

    // ------------------------------------------------------------------------
    // [3] BSR SpMV (cusparse*bsrmv, b = 3, 4, 6)
    // ------------------------------------------------------------------------
    printf("\n[3] Block-Sparse Row SpMV (cusparse*bsrmv)\n");
    cusparseMatDescr_t descr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr));
    CHECK_CUSPARSE(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));
    for (auto [mb, b] : std::vector<std::pair<int,int>>{{30000, 3}, {25000, 4}, {15000, 6}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        build_bsr_grid(mb, b, rp, ci, vals);
        int nnzb = (int)ci.size();
        int n = mb * b;
        std::vector<T> xh(n);
        for (int i = 0; i < n; ++i) xh[i] = T(det_val(i + 19));

        int *d_rp, *d_ci; T *d_v, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (mb + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnzb));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * vals.size()));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (mb + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnzb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * vals.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

        T alpha = T(1.0), beta = T(0.0);
        for (int w = 0; w < 3; ++w)
            CHECK_CUSPARSE(call_bsrmv(sp, CUSPARSE_DIRECTION_COLUMN, CUSPARSE_OPERATION_NON_TRANSPOSE,
                mb, mb, nnzb, &alpha, descr, d_v, d_rp, d_ci, b, d_x, &beta, d_y));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 15; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(call_bsrmv(sp, CUSPARSE_DIRECTION_COLUMN, CUSPARSE_OPERATION_NON_TRANSPOSE,
                mb, mb, nnzb, &alpha, descr, d_v, d_rp, d_ci, b, d_x, &beta, d_y));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        double ms = median(times) * 1e3;
        size_t snnz = (size_t)nnzb * b * b;
        double bytes = double((mb + 1) * 4 + nnzb * 4 + snnz * sizeof(T) + 2 * n * sizeof(T));
        printf("  bsr_spmv b=%d (mb=%5d, nnzb=%6d, nnz=%7zu): %6.3f ms (%6.1f GB/s)\n",
               b, mb, nnzb, snnz, ms, bytes / (ms * 1e6));
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_x); cudaFree(d_y);
    }

    // ------------------------------------------------------------------------
    // [4] CSR GEAM (cusparse*csrgeam2)
    // ------------------------------------------------------------------------
    printf("\n[4] Sparse Matrix Addition (cusparse*csrgeam2)\n");
    {
        int g = 150, n = g * g;
        std::vector<int> rpa, cia, rpb, cib; std::vector<T> va, vb;
        build_poisson_2d(g, 0.5, rpa, cia, va);
        rpb.push_back(0);
        for (int i = 0; i < n; ++i) {
            if (i >= 2) { cib.push_back(i - 2); vb.push_back(T(-0.25)); }
            cib.push_back(i); vb.push_back(T(1.5));
            if (i + 2 < n) { cib.push_back(i + 2); vb.push_back(T(-0.25)); }
            rpb.push_back((int)cib.size());
        }
        int nnza = (int)va.size(), nnzb = (int)vb.size();
        int *d_rpa, *d_cia, *d_rpb, *d_cib, *d_rpc, *d_cic = nullptr;
        T *d_va, *d_vb, *d_vc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rpa, sizeof(int)*(n+1))); CHECK_CUDA(cudaMalloc(&d_cia, sizeof(int)*nnza)); CHECK_CUDA(cudaMalloc(&d_va, sizeof(T)*nnza));
        CHECK_CUDA(cudaMalloc(&d_rpb, sizeof(int)*(n+1))); CHECK_CUDA(cudaMalloc(&d_cib, sizeof(int)*nnzb)); CHECK_CUDA(cudaMalloc(&d_vb, sizeof(T)*nnzb));
        CHECK_CUDA(cudaMalloc(&d_rpc, sizeof(int)*(n+1)));
        CHECK_CUDA(cudaMemcpy(d_rpa, rpa.data(), sizeof(int)*(n+1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cia, cia.data(), sizeof(int)*nnza, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_va, va.data(), sizeof(T)*nnza, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rpb, rpb.data(), sizeof(int)*(n+1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cib, cib.data(), sizeof(int)*nnzb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vb, vb.data(), sizeof(T)*nnzb, cudaMemcpyHostToDevice));

        T alpha = T(1.0), beta = T(0.5);
        size_t bsz = 0;
        CHECK_CUSPARSE(call_csrgeam2_buf(sp, n, n, &alpha, descr, nnza, d_va, d_rpa, d_cia,
            &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, &bsz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max(bsz, (size_t)1)));
        int nnzc = 0;
        CHECK_CUSPARSE(cusparseXcsrgeam2Nnz(sp, n, n, descr, nnza, d_rpa, d_cia, descr, nnzb, d_rpb, d_cib, descr, d_rpc, &nnzc, d_buf));
        CHECK_CUDA(cudaMalloc(&d_cic, sizeof(int)*nnzc));
        CHECK_CUDA(cudaMalloc(&d_vc, sizeof(T)*nnzc));
        CHECK_CUSPARSE(call_csrgeam2(sp, n, n, &alpha, descr, nnza, d_va, d_rpa, d_cia,
            &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_full, t_val;
        for (int it = 0; it < 11; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(cusparseXcsrgeam2Nnz(sp, n, n, descr, nnza, d_rpa, d_cia, descr, nnzb, d_rpb, d_cib, descr, d_rpc, &nnzc, d_buf));
            CHECK_CUSPARSE(call_csrgeam2(sp, n, n, &alpha, descr, nnza, d_va, d_rpa, d_cia,
                &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_full.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 15; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(call_csrgeam2(sp, n, n, &alpha, descr, nnza, d_va, d_rpa, d_cia,
                &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_val.push_back(elapsed_s(t0));
        }
        printf("  csr_geam n=%d (nnz_c=%d): full=%6.3f ms | numeric_only=%6.3f ms\n",
               n, nnzc, median(t_full)*1e3, median(t_val)*1e3);
        cudaFree(d_buf); cudaFree(d_rpa); cudaFree(d_cia); cudaFree(d_va);
        cudaFree(d_rpb); cudaFree(d_cib); cudaFree(d_vb); cudaFree(d_rpc); cudaFree(d_cic); cudaFree(d_vc);
    }

    // ------------------------------------------------------------------------
    // [5] CSR SpGEMM (cusparseSpGEMM)
    // ------------------------------------------------------------------------
    printf("\n[5] Sparse SpGEMM (cusparseSpGEMM A*A)\n");
    {
        int g = 120, n = g * g;
        std::vector<int> rp, ci; std::vector<T> vals;
        build_poisson_2d(g, 0.25, rp, ci, vals);
        int nnz = (int)vals.size();
        int *d_rp, *d_ci; T *d_v;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int)*(n+1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int)*nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T)*nnz));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int)*(n+1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int)*nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T)*nnz, cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA, matC;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        T alpha = T(1.0), beta = T(0.0);

        auto run_spgemm_full = [&](int64_t& out_nnzc) {
            cusparseSpGEMMDescr_t gdesc;
            CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&gdesc));
            size_t bsz1 = 0, bsz2 = 0;
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz1, nullptr));
            void* b1 = nullptr; if (bsz1) CHECK_CUDA(cudaMalloc(&b1, bsz1));
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz1, b1));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz2, nullptr));
            void* b2 = nullptr; if (bsz2) CHECK_CUDA(cudaMalloc(&b2, bsz2));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz2, b2));
            int64_t cr, cc, cnnz;
            CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &cr, &cc, &cnnz));
            out_nnzc = cnnz;
            int *crp, *cci; T *cv;
            CHECK_CUDA(cudaMalloc(&crp, sizeof(int)*(n+1)));
            CHECK_CUDA(cudaMalloc(&cci, sizeof(int)*cnnz));
            CHECK_CUDA(cudaMalloc(&cv, sizeof(T)*cnnz));
            CHECK_CUSPARSE(cusparseCsrSetPointers(matC, crp, cci, cv));
            CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
            CHECK_CUDA(cudaDeviceSynchronize());
            cudaFree(crp); cudaFree(cci); cudaFree(cv);
            if (b1) cudaFree(b1); if (b2) cudaFree(b2);
            cusparseSpGEMM_destroyDescr(gdesc);
        };

        int64_t nnzc = 0;
        run_spgemm_full(nnzc);
        std::vector<double> t_full;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            run_spgemm_full(nnzc);
            t_full.push_back(elapsed_s(t0));
        }

        // Reuse (pre-analyzed gdesc + pre-allocated C)
        cusparseSpGEMMDescr_t gdesc;
        CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&gdesc));
        size_t bsz1 = 0, bsz2 = 0;
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz1, nullptr));
        void* b1 = nullptr; if (bsz1) CHECK_CUDA(cudaMalloc(&b1, bsz1));
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz1, b1));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz2, nullptr));
        void* b2 = nullptr; if (bsz2) CHECK_CUDA(cudaMalloc(&b2, bsz2));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz2, b2));
        int *crp, *cci; T *cv;
        CHECK_CUDA(cudaMalloc(&crp, sizeof(int)*(n+1)));
        CHECK_CUDA(cudaMalloc(&cci, sizeof(int)*nnzc));
        CHECK_CUDA(cudaMalloc(&cv, sizeof(T)*nnzc));
        CHECK_CUSPARSE(cusparseCsrSetPointers(matC, crp, cci, cv));
        CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_reuse;
        for (int it = 0; it < 11; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &bsz2, b2));
            CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_reuse.push_back(elapsed_s(t0));
        }
        printf("  csr_spgemm A*A (n=%d, nnz_a=%d, nnz_c=%lld): full=%6.3f ms | reuse=%6.3f ms\n",
               n, nnz, (long long)nnzc, median(t_full)*1e3, median(t_reuse)*1e3);
        cudaFree(crp); cudaFree(cci); cudaFree(cv);
        if (b1) cudaFree(b1); if (b2) cudaFree(b2);
        cusparseSpGEMM_destroyDescr(gdesc);
        cusparseDestroySpMat(matA); cusparseDestroySpMat(matC);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
    }

    // ------------------------------------------------------------------------
    // [7] Sparse Symmetric Indefinite L D L^T (Native NVIDIA cuDSS 0.7.0)
    // ------------------------------------------------------------------------
    printf("\n[7] Sparse Symmetric Indefinite L D L^T (Native cuDSS CUDSS_MTYPE_SYMMETRIC)\n");
    struct LdltCase { const char* label; int kind; int g; double shift; };
    for (auto c : std::vector<LdltCase>{
            {"2D Helmholtz 64x64", 2, 64, -0.8},
            {"2D Helmholtz 80x80", 2, 80, -0.8},
            {"3D Indefinite 16^3", 3, 16, -1.0}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        if (c.kind == 2) build_poisson_2d(c.g, c.shift, rp, ci, vals);
        else build_poisson_3d(c.g, c.g, c.g, c.shift, rp, ci, vals);
        int n = (int)rp.size() - 1;
        int nnz = (int)vals.size();
        std::vector<T> bh(n), xh(n, T(0));
        for (int i = 0; i < n; ++i) bh[i] = T(det_val(i + 333));

        int *d_rp, *d_ci; T *d_v, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int)*(n+1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int)*nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T)*nnz));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T)*n));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T)*n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int)*(n+1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int)*nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T)*nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, bh.data(), sizeof(T)*n, cudaMemcpyHostToDevice));

        cudssConfig_t cfg; cudssData_t data;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(dss, &data));
        cudssMatrix_t matA, matB, matX;
        CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_v,
            CUDA_R_32I, cuda_dtype<T>(), CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&matB, n, 1, n, d_b, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&matX, n, 1, n, d_x, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

        auto t_an0 = clock::now();
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        double an_ms = elapsed_s(t_an0) * 1e3;

        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_fac, t_slv;
        for (int it = 0; it < 5; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_fac.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 7; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_slv.push_back(elapsed_s(t0));
        }
        printf("  %-18s (n=%4d): analyze=%5.1f ms, factorize=%6.2f ms, solve=%5.2f ms\n",
               c.label, n, an_ms, median(t_fac)*1e3, median(t_slv)*1e3);

        cudssMatrixDestroy(matA); cudssMatrixDestroy(matB); cudssMatrixDestroy(matX);
        cudssDataDestroy(dss, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }

    // ------------------------------------------------------------------------
    // [8] Dense LU (cusolverDn*getrf & getrs)
    // ------------------------------------------------------------------------
    printf("\n[8] Dense LU (cusolverDn*getrf & getrs)\n");
    for (int n : {512, 1024, 2048}) {
        int nrhs = 32;
        auto a_h = make_nonsym_dense<T>(n, n, 101);
        auto b_h = make_nonsym_dense<T>(n, nrhs, 202);
        T *d_a_src, *d_a, *d_b_src, *d_b; int *d_ipiv;
        CHECK_CUDA(cudaMalloc(&d_a_src, sizeof(T)*n*n));
        CHECK_CUDA(cudaMalloc(&d_a, sizeof(T)*n*n));
        CHECK_CUDA(cudaMalloc(&d_b_src, sizeof(T)*n*nrhs));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T)*n*nrhs));
        CHECK_CUDA(cudaMalloc(&d_ipiv, sizeof(int)*n));
        CHECK_CUDA(cudaMemcpy(d_a_src, a_h.data(), sizeof(T)*n*n, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_src, b_h.data(), sizeof(T)*n*nrhs, cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(call_getrf_buf(sol, n, n, d_a, n, &lwork));
        T* d_work; CHECK_CUDA(cudaMalloc(&d_work, sizeof(T)*std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*n*n, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_getrf(sol, n, n, d_a, n, d_work, d_ipiv, d_info));
        CHECK_CUDA(cudaMemcpy(d_b, d_b_src, sizeof(T)*n*nrhs, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_getrs(sol, CUBLAS_OP_N, n, nrhs, d_a, n, d_ipiv, d_b, n, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        int iters = (n >= 2048) ? 5 : 7;
        std::vector<double> t_rf, t_rs;
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*n*n, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_getrf(sol, n, n, d_a, n, d_work, d_ipiv, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_rf.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_b, d_b_src, sizeof(T)*n*nrhs, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_getrs(sol, CUBLAS_OP_N, n, nrhs, d_a, n, d_ipiv, d_b, n, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_rs.push_back(elapsed_s(t0));
        }
        double rf_ms = median(t_rf)*1e3, rs_ms = median(t_rs)*1e3;
        printf("  getrf n=%4d: %7.3f ms (%7.1f GFLOP/s) | getrs nrhs=%d: %6.3f ms (%6.1f GFLOP/s)\n",
               n, rf_ms, (2.0/3.0*double(n)*n*n)/(rf_ms*1e6), nrhs, rs_ms, (2.0*n*n*nrhs)/(rs_ms*1e6));
        cudaFree(d_work); cudaFree(d_ipiv); cudaFree(d_a_src); cudaFree(d_a); cudaFree(d_b_src); cudaFree(d_b);
    }

    // ------------------------------------------------------------------------
    // [9] Dense Symmetric Eigensolver (cusolverDn*syevd)
    // ------------------------------------------------------------------------
    printf("\n[9] Dense Symmetric Eigensolver (cusolverDn*syevd)\n");
    for (int n : {256, 512, 1024}) {
        auto a_h = make_spd_dense<T>(n);
        T *d_a_src, *d_a, *d_w;
        CHECK_CUDA(cudaMalloc(&d_a_src, sizeof(T)*n*n));
        CHECK_CUDA(cudaMalloc(&d_a, sizeof(T)*n*n));
        CHECK_CUDA(cudaMalloc(&d_w, sizeof(T)*n));
        CHECK_CUDA(cudaMemcpy(d_a_src, a_h.data(), sizeof(T)*n*n, cudaMemcpyHostToDevice));
        int lwork = 0;
        CHECK_CUSOLVER(call_syevd_buf(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_w, &lwork));
        T* d_work; CHECK_CUDA(cudaMalloc(&d_work, sizeof(T)*std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*n*n, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_syevd(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_w, d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        int iters = (n >= 1024) ? 3 : 5;
        std::vector<double> times;
        for (int it = 0; it < iters; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*n*n, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_syevd(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_w, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        printf("  syevd n=%4d: %8.3f ms\n", n, median(times)*1e3);
        cudaFree(d_work); cudaFree(d_w); cudaFree(d_a); cudaFree(d_a_src);
    }

    // ------------------------------------------------------------------------
    // [10] Dense Thin SVD (cusolverDn*gesvd)
    // ------------------------------------------------------------------------
    printf("\n[10] Dense Thin SVD (cusolverDn*gesvd, jobu='S', jobvt='S')\n");
    for (auto [m, n] : std::vector<std::pair<int,int>>{{512, 512}, {2048, 256}}) {
        auto a_h = make_nonsym_dense<T>(m, n, 404);
        int k = std::min(m, n);
        T *d_a_src, *d_a, *d_s, *d_u, *d_vt, *d_rwork;
        CHECK_CUDA(cudaMalloc(&d_a_src, sizeof(T)*m*n));
        CHECK_CUDA(cudaMalloc(&d_a, sizeof(T)*m*n));
        CHECK_CUDA(cudaMalloc(&d_s, sizeof(T)*k));
        CHECK_CUDA(cudaMalloc(&d_u, sizeof(T)*m*k));
        CHECK_CUDA(cudaMalloc(&d_vt, sizeof(T)*k*n));
        CHECK_CUDA(cudaMalloc(&d_rwork, sizeof(T)*std::max(k, 1)));
        CHECK_CUDA(cudaMemcpy(d_a_src, a_h.data(), sizeof(T)*m*n, cudaMemcpyHostToDevice));
        int lwork = 0;
        CHECK_CUSOLVER(call_gesvd_buf(sol, m, n, &lwork, (T*)nullptr));
        T* d_work; CHECK_CUDA(cudaMalloc(&d_work, sizeof(T)*std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*m*n, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_gesvd(sol, 'S', 'S', m, n, d_a, m, d_s, d_u, m, d_vt, k, d_work, lwork, d_rwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_a_src, sizeof(T)*m*n, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_gesvd(sol, 'S', 'S', m, n, d_a, m, d_s, d_u, m, d_vt, k, d_work, lwork, d_rwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        printf("  gesvd %4dx%-4d: %8.3f ms\n", m, n, median(times)*1e3);
        cudaFree(d_work); cudaFree(d_rwork); cudaFree(d_vt); cudaFree(d_u); cudaFree(d_s); cudaFree(d_a); cudaFree(d_a_src);
    }

    cusparseDestroyMatDescr(descr);
    cudaFree(d_info);
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    cusparseHandle_t sp; CHECK_CUSPARSE(cusparseCreate(&sp));
    cusolverDnHandle_t sol; CHECK_CUSOLVER(cusolverDnCreate(&sol));
    cudssHandle_t dss; CHECK_CUDSS(cudssCreate(&dss));

    run_suite<double>(sp, sol, dss);
    run_suite<float>(sp, sol, dss);

    cudssDestroy(dss);
    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    return 0;
}
