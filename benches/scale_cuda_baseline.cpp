// Native NVIDIA CUDA 12.8 (cuBLAS + cuSPARSE + cuSOLVER) + cuDSS 0.7.0
// scaled-up baseline benchmark matching benches/scale.rs on identical workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/scale_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/scale_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/scale_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusolverDn.h>
#include <cusparse.h>
#ifdef __CUDACC__
#include <cub/cub.cuh>
#endif

static bool should_run(int sec) {
    const char* env = std::getenv("SCALE_ONLY");
    if (!env || env[0] == '\0') return true;
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty() && std::atoi(tok.c_str()) == sec) return true;
    }
    return false;
}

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

// Matrix builders matching benches/scale.rs identically
template <typename T>
static void build_poisson_2d(int g, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)5 * n); vals.reserve((size_t)5 * n);
    rp.push_back(0);
    T neg_one = T(-1.0);
    T diag = T(4.0 + shift);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(neg_one); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(neg_one); }
            ci.push_back(u); vals.push_back(diag);
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(neg_one); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(neg_one); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_poisson_3d(int nx, int ny, int nz, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = nx * ny * nz;
    auto idx = [&](int x, int y, int z) { return x + nx * (y + ny * z); };
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)7 * n); vals.reserve((size_t)7 * n);
    rp.push_back(0);
    T neg_one = T(-1.0);
    T diag = T(6.0 + shift);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int u = idx(x, y, z);
                if (z > 0) { ci.push_back(idx(x, y, z - 1)); vals.push_back(neg_one); }
                if (y > 0) { ci.push_back(idx(x, y - 1, z)); vals.push_back(neg_one); }
                if (x > 0) { ci.push_back(idx(x - 1, y, z)); vals.push_back(neg_one); }
                ci.push_back(u); vals.push_back(diag);
                if (x + 1 < nx) { ci.push_back(idx(x + 1, y, z)); vals.push_back(neg_one); }
                if (y + 1 < ny) { ci.push_back(idx(x, y + 1, z)); vals.push_back(neg_one); }
                if (z + 1 < nz) { ci.push_back(idx(x, y, z + 1)); vals.push_back(neg_one); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void build_bsr_banded(int mb, int b, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    const int offsets[7] = {-128, -16, -1, 0, 1, 16, 128};
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)mb + 1); ci.reserve((size_t)mb * 7); vals.reserve((size_t)mb * 7 * b * b);
    rp.push_back(0);
    for (int br = 0; br < mb; ++br) {
        for (int off : offsets) {
            int bc = br + off;
            if (bc >= 0 && bc < mb) {
                ci.push_back(bc);
                uint64_t base = ((uint64_t)br * 131ULL) ^ (uint64_t)bc;
                for (int lr = 0; lr < b; ++lr) {
                    for (int lc = 0; lc < b; ++lc) {
                        double v = (off == 0 && lr == lc)
                            ? 10.0
                            : 0.1 * det_val(base + (uint64_t)(lr * b + lc));
                        vals.push_back(T(v));
                    }
                }
            }
        }
        rp.push_back((int)ci.size());
    }
}

template <typename T>
static std::vector<T> make_spd_dense(int n) {
    std::vector<T> a((size_t)n * n, T(0));
    double scale = 1.0 / std::sqrt(double(n));
    T diag = T(double(n) * 0.5 + 10.0);
    for (int c = 0; c < n; ++c) {
        a[c + (size_t)c * n] = diag;
        for (int r = c + 1; r < n; ++r) {
            T v = T(det_val((uint64_t)r * 131542391ULL + (uint64_t)c) * scale);
            a[r + (size_t)c * n] = v;
            a[c + (size_t)r * n] = v;
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_nonsym_dense(int m, int n, uint64_t seed_off) {
    std::vector<T> a((size_t)m * n, T(0));
    double scale = 1.0 / std::sqrt(double(n));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            double v = det_val(seed_off + (uint64_t)r * 1000003ULL + (uint64_t)c) * scale;
            if (r == c) v += 2.0;
            a[r + (size_t)c * m] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_batched_spd(int batch, int n) {
    size_t stride = (size_t)n * n;
    std::vector<T> out((size_t)batch * stride, T(0));
    for (int b = 0; b < batch; ++b) {
        size_t base = (size_t)b * stride;
        for (int c = 0; c < n; ++c) {
            out[base + c + c * n] = T(double(n) + 2.0);
            for (int r = c + 1; r < n; ++r) {
                T v = T(0.2 * det_val((uint64_t)b * 997ULL + (uint64_t)(r * n + c)));
                out[base + r + c * n] = v;
                out[base + c + r * n] = v;
            }
        }
    }
    return out;
}

template <typename T>
static std::vector<T> make_batched_rect(int batch, int m, int n, uint64_t seed_off) {
    size_t stride = (size_t)m * n;
    std::vector<T> out((size_t)batch * stride, T(0));
    for (int b = 0; b < batch; ++b) {
        size_t base = (size_t)b * stride;
        for (size_t i = 0; i < stride; ++i) {
            out[base + i] = T(det_val(seed_off + base + i));
        }
    }
    return out;
}

// Typed BLAS / cuSOLVER / cuSPARSE overloads
static cublasStatus_t call_gemm(cublasHandle_t h, int n, const double* a, const double* b, double* c) {
    double one = 1.0, zero = 0.0;
    return cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n);
}
static cublasStatus_t call_gemm(cublasHandle_t h, int n, const float* a, const float* b, float* c) {
    float one = 1.0f, zero = 0.0f;
    return cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n);
}
static cublasStatus_t call_syrk(cublasHandle_t h, int n, const double* a, double* c) {
    double one = 1.0, zero = 0.0;
    return cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, a, n, &zero, c, n);
}
static cublasStatus_t call_syrk(cublasHandle_t h, int n, const float* a, float* c) {
    float one = 1.0f, zero = 0.0f;
    return cublasSsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, a, n, &zero, c, n);
}
static cublasStatus_t call_gemm_batched(cublasHandle_t h, int n, const double* a, const double* b, double* c, int batch) {
    double one = 1.0, zero = 0.0;
    return cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
        a, n, (long long)n * n, b, n, (long long)n * n, &zero, c, n, (long long)n * n, batch);
}
static cublasStatus_t call_gemm_batched(cublasHandle_t h, int n, const float* a, const float* b, float* c, int batch) {
    float one = 1.0f, zero = 0.0f;
    return cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
        a, n, (long long)n * n, b, n, (long long)n * n, &zero, c, n, (long long)n * n, batch);
}
static cublasStatus_t call_trsm_batched(cublasHandle_t h, cublasOperation_t op, int n, int nrhs,
    const double* const* a, double* const* b, int batch) {
    double one = 1.0;
    return cublasDtrsmBatched(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, op,
        CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a, n, b, n, batch);
}
static cublasStatus_t call_trsm_batched(cublasHandle_t h, cublasOperation_t op, int n, int nrhs,
    const float* const* a, float* const* b, int batch) {
    float one = 1.0f;
    return cublasStrsmBatched(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, op,
        CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a, n, b, n, batch);
}

static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, int n, double* a, int* sz) {
    return cusolverDnDpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, a, n, sz);
}
static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, int n, float* a, int* sz) {
    return cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, a, n, sz);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, int n, double* a, double* w, int lwork, int* info) {
    return cusolverDnDpotrf(h, CUBLAS_FILL_MODE_LOWER, n, a, n, w, lwork, info);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, int n, float* a, float* w, int lwork, int* info) {
    return cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, n, a, n, w, lwork, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, int n, int nrhs, const double* a, double* b, int* info) {
    return cusolverDnDpotrs(h, CUBLAS_FILL_MODE_LOWER, n, nrhs, a, n, b, n, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, int n, int nrhs, const float* a, float* b, int* info) {
    return cusolverDnSpotrs(h, CUBLAS_FILL_MODE_LOWER, n, nrhs, a, n, b, n, info);
}
static cusolverStatus_t call_potrf_batched(cusolverDnHandle_t h, int n, double** a, int* info, int batch) {
    return cusolverDnDpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, a, n, info, batch);
}
static cusolverStatus_t call_potrf_batched(cusolverDnHandle_t h, int n, float** a, int* info, int batch) {
    return cusolverDnSpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, a, n, info, batch);
}

static cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int n, double* a, int* sz) {
    return cusolverDnDgetrf_bufferSize(h, n, n, a, n, sz);
}
static cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int n, float* a, int* sz) {
    return cusolverDnSgetrf_bufferSize(h, n, n, a, n, sz);
}
static cusolverStatus_t call_getrf(cusolverDnHandle_t h, int n, double* a, double* w, int* piv, int* info) {
    return cusolverDnDgetrf(h, n, n, a, n, w, piv, info);
}
static cusolverStatus_t call_getrf(cusolverDnHandle_t h, int n, float* a, float* w, int* piv, int* info) {
    return cusolverDnSgetrf(h, n, n, a, n, w, piv, info);
}
static cusolverStatus_t call_getrs(cusolverDnHandle_t h, int n, int nrhs, const double* a, const int* piv, double* b, int* info) {
    return cusolverDnDgetrs(h, CUBLAS_OP_N, n, nrhs, a, n, piv, b, n, info);
}
static cusolverStatus_t call_getrs(cusolverDnHandle_t h, int n, int nrhs, const float* a, const int* piv, float* b, int* info) {
    return cusolverDnSgetrs(h, CUBLAS_OP_N, n, nrhs, a, n, piv, b, n, info);
}

static cusolverStatus_t call_geqrf_buf(cusolverDnHandle_t h, int m, int n, double* a, int* sz) {
    return cusolverDnDgeqrf_bufferSize(h, m, n, a, m, sz);
}
static cusolverStatus_t call_geqrf_buf(cusolverDnHandle_t h, int m, int n, float* a, int* sz) {
    return cusolverDnSgeqrf_bufferSize(h, m, n, a, m, sz);
}
static cusolverStatus_t call_geqrf(cusolverDnHandle_t h, int m, int n, double* a, double* tau, double* w, int lwork, int* info) {
    return cusolverDnDgeqrf(h, m, n, a, m, tau, w, lwork, info);
}
static cusolverStatus_t call_geqrf(cusolverDnHandle_t h, int m, int n, float* a, float* tau, float* w, int lwork, int* info) {
    return cusolverDnSgeqrf(h, m, n, a, m, tau, w, lwork, info);
}

static cusolverStatus_t call_syevd_buf(cusolverDnHandle_t h, int n, const double* a, const double* w, int* sz) {
    return cusolverDnDsyevd_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, sz);
}
static cusolverStatus_t call_syevd_buf(cusolverDnHandle_t h, int n, const float* a, const float* w, int* sz) {
    return cusolverDnSsyevd_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, sz);
}
static cusolverStatus_t call_syevd(cusolverDnHandle_t h, int n, double* a, double* w, double* work, int lwork, int* info) {
    return cusolverDnDsyevd(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, work, lwork, info);
}
static cusolverStatus_t call_syevd(cusolverDnHandle_t h, int n, float* a, float* w, float* work, int lwork, int* info) {
    return cusolverDnSsyevd(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n, w, work, lwork, info);
}

static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* sz, double*) {
    return cusolverDnDgesvd_bufferSize(h, m, n, sz);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* sz, float*) {
    return cusolverDnSgesvd_bufferSize(h, m, n, sz);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, int m, int n,
    double* a, double* s, double* u, double* vt, double* work, int lwork, double* rwork, int* info) {
    int k = std::min(m, n);
    return cusolverDnDgesvd(h, 'S', 'S', m, n, a, m, s, u, m, vt, k, work, lwork, rwork, info);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, int m, int n,
    float* a, float* s, float* u, float* vt, float* work, int lwork, float* rwork, int* info) {
    int k = std::min(m, n);
    return cusolverDnSgesvd(h, 'S', 'S', m, n, a, m, s, u, m, vt, k, work, lwork, rwork, info);
}

static cusparseStatus_t call_bsrmv(cusparseHandle_t h, int mb, int nnzb, const double* alpha, cusparseMatDescr_t d,
    const double* val, const int* rp, const int* ci, int b, const double* x, const double* beta, double* y) {
    return cusparseDbsrmv(h, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
        mb, mb, nnzb, alpha, d, val, rp, ci, b, x, beta, y);
}
static cusparseStatus_t call_bsrmv(cusparseHandle_t h, int mb, int nnzb, const float* alpha, cusparseMatDescr_t d,
    const float* val, const int* rp, const int* ci, int b, const float* x, const float* beta, float* y) {
    return cusparseSbsrmv(h, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
        mb, mb, nnzb, alpha, d, val, rp, ci, b, x, beta, y);
}

static cusparseStatus_t call_csrgeam2_buf(cusparseHandle_t h, int n, const double* a, cusparseMatDescr_t da, int nnza,
    const double* va, const int* rpa, const int* cia, const double* b, cusparseMatDescr_t db, int nnzb,
    const double* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, const double* vc, const int* rpc, const int* cic, size_t* sz) {
    return cusparseDcsrgeam2_bufferSizeExt(h, n, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, sz);
}
static cusparseStatus_t call_csrgeam2_buf(cusparseHandle_t h, int n, const float* a, cusparseMatDescr_t da, int nnza,
    const float* va, const int* rpa, const int* cia, const float* b, cusparseMatDescr_t db, int nnzb,
    const float* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, const float* vc, const int* rpc, const int* cic, size_t* sz) {
    return cusparseScsrgeam2_bufferSizeExt(h, n, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, sz);
}
static cusparseStatus_t call_csrgeam2(cusparseHandle_t h, int n, const double* a, cusparseMatDescr_t da, int nnza,
    const double* va, const int* rpa, const int* cia, const double* b, cusparseMatDescr_t db, int nnzb,
    const double* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, double* vc, int* rpc, int* cic, void* buf) {
    return cusparseDcsrgeam2(h, n, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, buf);
}
static cusparseStatus_t call_csrgeam2(cusparseHandle_t h, int n, const float* a, cusparseMatDescr_t da, int nnza,
    const float* va, const int* rpa, const int* cia, const float* b, cusparseMatDescr_t db, int nnzb,
    const float* vb, const int* rpb, const int* cib, cusparseMatDescr_t dc, float* vc, int* rpc, int* cic, void* buf) {
    return cusparseScsrgeam2(h, n, n, a, da, nnza, va, rpa, cia, b, db, nnzb, vb, rpb, cib, dc, vc, rpc, cic, buf);
}

static cusparseStatus_t call_csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseDcsric02_bufferSize(h, n, nnz, d, v, rp, ci, info, sz);
}
static cusparseStatus_t call_csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseScsric02_bufferSize(h, n, nnz, d, v, rp, ci, info, sz);
}
static cusparseStatus_t call_csric02_an(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const double* v, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseDcsric02_analysis(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csric02_an(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const float* v, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseScsric02_analysis(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csric02_fac(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseDcsric02(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csric02_fac(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseScsric02(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

// Extra builders matching benches/scale.rs
template <typename T>
static void build_convdiff_2d(int g, double shift, double conv, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)5 * n); vals.reserve((size_t)5 * n);
    rp.push_back(0);
    T diag = T(4.0 + shift);
    T wm = T(-1.0 - conv);
    T wp = T(-1.0 + conv);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(wm); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(wm); }
            ci.push_back(u); vals.push_back(diag);
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(wp); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(wp); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void extract_lower_csr(int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<T>& vals,
                              std::vector<int>& l_rp, std::vector<int>& l_ci, std::vector<T>& l_vals) {
    l_rp.clear(); l_ci.clear(); l_vals.clear();
    l_rp.reserve((size_t)n + 1);
    l_rp.push_back(0);
    for (int r = 0; r < n; ++r) {
        for (int k = rp[r]; k < rp[r + 1]; ++k) {
            if (ci[k] <= r) {
                l_ci.push_back(ci[k]);
                l_vals.push_back(vals[k]);
            }
        }
        l_rp.push_back((int)l_ci.size());
    }
}

// BLAS-1 overloads
static cublasStatus_t call_dot(cublasHandle_t h, int n, const double* x, const double* y, double* out) {
    return cublasDdot(h, n, x, 1, y, 1, out);
}
static cublasStatus_t call_dot(cublasHandle_t h, int n, const float* x, const float* y, float* out) {
    return cublasSdot(h, n, x, 1, y, 1, out);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, const double* a, const double* x, double* y) {
    return cublasDaxpy(h, n, a, x, 1, y, 1);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, const float* a, const float* x, float* y) {
    return cublasSaxpy(h, n, a, x, 1, y, 1);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, const double* a, double* x) {
    return cublasDscal(h, n, a, x, 1);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, const float* a, float* x) {
    return cublasSscal(h, n, a, x, 1);
}
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const double* x, double* out) {
    return cublasDnrm2(h, n, x, 1, out);
}
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const float* x, float* out) {
    return cublasSnrm2(h, n, x, 1, out);
}
static cublasStatus_t call_iamax(cublasHandle_t h, int n, const double* x, int* out) {
    return cublasIdamax(h, n, x, 1, out);
}
static cublasStatus_t call_iamax(cublasHandle_t h, int n, const float* x, int* out) {
    return cublasIsamax(h, n, x, 1, out);
}

// BLAS-2 / TRSM / Upper Cholesky / ormqr / csrilu02 overloads
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int n, const double* a, const double* x, double* y) {
    double one = 1.0, zero = 0.0;
    return cublasDgemv(h, op, n, n, &one, a, n, x, 1, &zero, y, 1);
}
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int n, const float* a, const float* x, float* y) {
    float one = 1.0f, zero = 0.0f;
    return cublasSgemv(h, op, n, n, &one, a, n, x, 1, &zero, y, 1);
}
static cublasStatus_t call_trsv(cublasHandle_t h, int n, const double* a, double* x) {
    return cublasDtrsv(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, a, n, x, 1);
}
static cublasStatus_t call_trsv(cublasHandle_t h, int n, const float* a, float* x) {
    return cublasStrsv(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, a, n, x, 1);
}
static cublasStatus_t call_trsm(cublasHandle_t h, int n, int nrhs, const double* a, double* b) {
    double one = 1.0;
    return cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a, n, b, n);
}
static cublasStatus_t call_trsm(cublasHandle_t h, int n, int nrhs, const float* a, float* b) {
    float one = 1.0f;
    return cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a, n, b, n);
}
static cusolverStatus_t call_potrf_u_buf(cusolverDnHandle_t h, int n, double* a, int* sz) {
    return cusolverDnDpotrf_bufferSize(h, CUBLAS_FILL_MODE_UPPER, n, a, n, sz);
}
static cusolverStatus_t call_potrf_u_buf(cusolverDnHandle_t h, int n, float* a, int* sz) {
    return cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_UPPER, n, a, n, sz);
}
static cusolverStatus_t call_potrf_u(cusolverDnHandle_t h, int n, double* a, double* w, int lwork, int* info) {
    return cusolverDnDpotrf(h, CUBLAS_FILL_MODE_UPPER, n, a, n, w, lwork, info);
}
static cusolverStatus_t call_potrf_u(cusolverDnHandle_t h, int n, float* a, float* w, int lwork, int* info) {
    return cusolverDnSpotrf(h, CUBLAS_FILL_MODE_UPPER, n, a, n, w, lwork, info);
}
static cusolverStatus_t call_potrs_u(cusolverDnHandle_t h, int n, int nrhs, const double* a, double* b, int* info) {
    return cusolverDnDpotrs(h, CUBLAS_FILL_MODE_UPPER, n, nrhs, a, n, b, n, info);
}
static cusolverStatus_t call_potrs_u(cusolverDnHandle_t h, int n, int nrhs, const float* a, float* b, int* info) {
    return cusolverDnSpotrs(h, CUBLAS_FILL_MODE_UPPER, n, nrhs, a, n, b, n, info);
}
static cusolverStatus_t call_ormqr_buf(cusolverDnHandle_t h, int m, int n, int k, const double* a, const double* tau, const double* c, int* sz) {
    return cusolverDnDormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, k, a, m, tau, c, m, sz);
}
static cusolverStatus_t call_ormqr_buf(cusolverDnHandle_t h, int m, int n, int k, const float* a, const float* tau, const float* c, int* sz) {
    return cusolverDnSormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, k, a, m, tau, c, m, sz);
}
static cusolverStatus_t call_ormqr(cusolverDnHandle_t h, int m, int n, int k, const double* a, const double* tau, double* c, double* w, int lwork, int* info) {
    return cusolverDnDormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, k, a, m, tau, c, m, w, lwork, info);
}
static cusolverStatus_t call_ormqr(cusolverDnHandle_t h, int m, int n, int k, const float* a, const float* tau, float* c, float* w, int lwork, int* info) {
    return cusolverDnSormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, k, a, m, tau, c, m, w, lwork, info);
}
static cusparseStatus_t call_csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseDcsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, sz);
}
static cusparseStatus_t call_csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseScsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, sz);
}
static cusparseStatus_t call_csrilu02_an(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const double* v, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseDcsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csrilu02_an(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const float* v, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseScsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csrilu02_fac(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseDcsrilu02(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
static cusparseStatus_t call_csrilu02_fac(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseScsrilu02(h, n, nnz, d, v, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

template <typename T>
static void run_suite(cublasHandle_t blas, cusparseHandle_t sp, cusolverDnHandle_t sol, cudssHandle_t dss) {
    using clock = std::chrono::steady_clock;
    auto elapsed_s = [](auto t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };

    printf("\n======================================================================\n");
    printf(" Scaled-Up Native CUDA 12.8 + cuDSS 0.7.0 Baseline — dtype=%s\n", type_name<T>());
    printf("======================================================================\n");

    int* d_info = nullptr;
    CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));

    cusparseMatDescr_t descr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr));
    CHECK_CUSPARSE(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));

    struct SpMvCase { const char* label; int kind; int g; };
    struct DirectCase { const char* label; int kind; int g; double shift; };

    // ------------------------------------------------------------------------
    // [1] Large Dense BLAS-3 (gemm & syrk at n = 4096, 8192)
    // ------------------------------------------------------------------------
    if (should_run(1)) {
    printf("\n[1] Large Dense BLAS-3 (cublas*gemm & syrk)\n");
    for (int n : {4096, 8192}) {
        auto a_h = make_nonsym_dense<T>(n, n, 11);
        auto b_h = make_nonsym_dense<T>(n, n, 22);
        size_t bytes = sizeof(T) * (size_t)n * n;
        T *d_a, *d_b, *d_c;
        CHECK_CUDA(cudaMalloc(&d_a, bytes));
        CHECK_CUDA(cudaMalloc(&d_b, bytes));
        CHECK_CUDA(cudaMalloc(&d_c, bytes));
        CHECK_CUDA(cudaMemcpy(d_a, a_h.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), bytes, cudaMemcpyHostToDevice));

        int iters = (n >= 8192 && sizeof(T) == 8) ? 3 : 5;
        CHECK_CUBLAS(call_gemm(blas, n, d_a, d_b, d_c));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> t_g, t_s;
        for (int it = 0; it < iters; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_gemm(blas, n, d_a, d_b, d_c));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_g.push_back(elapsed_s(t0));
        }
        CHECK_CUBLAS(call_syrk(blas, n, d_a, d_c));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int it = 0; it < iters; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_syrk(blas, n, d_a, d_c));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_s.push_back(elapsed_s(t0));
        }
        double gs = median(t_g), ss = median(t_s);
        printf("  n=%4d: gemm=%8.3f ms (%7.1f GF/s) | syrk(L)=%8.3f ms (%7.1f GF/s)\n",
               n, gs * 1e3, (2.0 * double(n) * n * n) / gs / 1e9,
               ss * 1e3, (double(n) * n * n) / ss / 1e9);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }

    // ------------------------------------------------------------------------
    // [2] Large Dense Direct Solvers (potrf/potrs & getrf/getrs, nrhs=64)
    } // end [1]

    // ------------------------------------------------------------------------
    if (should_run(2)) {
    printf("\n[2] Large Dense Direct Solvers (potrf/potrs & getrf/getrs, nrhs=64)\n");
    for (int n : {4096, 8192}) {
        int nrhs = 64;
        int iters = (n >= 8192 && sizeof(T) == 8) ? 3 : 5;
        size_t abytes = sizeof(T) * (size_t)n * n;
        size_t bbytes = sizeof(T) * (size_t)n * nrhs;

        // Cholesky
        {
            auto a_h = make_spd_dense<T>(n);
            auto b_h = make_nonsym_dense<T>(n, nrhs, 33);
            T *d_as, *d_a, *d_bs, *d_b;
            CHECK_CUDA(cudaMalloc(&d_as, abytes));
            CHECK_CUDA(cudaMalloc(&d_a, abytes));
            CHECK_CUDA(cudaMalloc(&d_bs, bbytes));
            CHECK_CUDA(cudaMalloc(&d_b, bbytes));
            CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), bbytes, cudaMemcpyHostToDevice));

            int lwork = 0;
            CHECK_CUSOLVER(call_potrf_buf(sol, n, d_a, &lwork));
            T* d_w = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * std::max(lwork, 1)));

            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_potrf(sol, n, d_a, d_w, lwork, d_info));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_potrs(sol, n, nrhs, d_a, d_b, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> tf, ts;
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_potrf(sol, n, d_a, d_w, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                tf.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_potrs(sol, n, nrhs, d_a, d_b, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(elapsed_s(t0));
            }
            double fs = median(tf), ss = median(ts);
            printf("  potrf(L) n=%4d: %8.3f ms (%7.1f GF/s) | potrs: %7.3f ms (%6.1f GF/s)\n",
                   n, fs * 1e3, (double(n) * n * n / 3.0) / fs / 1e9,
                   ss * 1e3, (2.0 * double(n) * n * nrhs) / ss / 1e9);
            cudaFree(d_w); cudaFree(d_as); cudaFree(d_a); cudaFree(d_bs); cudaFree(d_b);
        }

        // LU
        {
            auto a_h = make_nonsym_dense<T>(n, n, 44);
            auto b_h = make_nonsym_dense<T>(n, nrhs, 55);
            T *d_as, *d_a, *d_bs, *d_b;
            int* d_piv = nullptr;
            CHECK_CUDA(cudaMalloc(&d_as, abytes));
            CHECK_CUDA(cudaMalloc(&d_a, abytes));
            CHECK_CUDA(cudaMalloc(&d_bs, bbytes));
            CHECK_CUDA(cudaMalloc(&d_b, bbytes));
            CHECK_CUDA(cudaMalloc(&d_piv, sizeof(int) * n));
            CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), bbytes, cudaMemcpyHostToDevice));

            int lwork = 0;
            CHECK_CUSOLVER(call_getrf_buf(sol, n, d_a, &lwork));
            T* d_w = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * std::max(lwork, 1)));

            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_getrf(sol, n, d_a, d_w, d_piv, d_info));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_getrs(sol, n, nrhs, d_a, d_piv, d_b, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> tf, ts;
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_getrf(sol, n, d_a, d_w, d_piv, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                tf.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_getrs(sol, n, nrhs, d_a, d_piv, d_b, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(elapsed_s(t0));
            }
            double fs = median(tf), ss = median(ts);
            printf("  getrf    n=%4d: %8.3f ms (%7.1f GF/s) | getrs: %7.3f ms (%6.1f GF/s)\n",
                   n, fs * 1e3, (2.0 / 3.0 * double(n) * n * n) / fs / 1e9,
                   ss * 1e3, (2.0 * double(n) * n * nrhs) / ss / 1e9);
            cudaFree(d_w); cudaFree(d_piv); cudaFree(d_as); cudaFree(d_a); cudaFree(d_bs); cudaFree(d_b);
        }
    }

    // ------------------------------------------------------------------------
    // [3] Large Dense Householder QR (cusolverDn*geqrf)
    } // end [2]

    // ------------------------------------------------------------------------
    if (should_run(3)) {
    printf("\n[3] Large Dense Householder QR (cusolverDn*geqrf)\n");
    for (auto [m, n] : std::vector<std::pair<int,int>>{{4096, 4096}, {8192, 2048}}) {
        auto a_h = make_nonsym_dense<T>(m, n, 66);
        size_t abytes = sizeof(T) * (size_t)m * n;
        T *d_as, *d_a, *d_tau;
        CHECK_CUDA(cudaMalloc(&d_as, abytes));
        CHECK_CUDA(cudaMalloc(&d_a, abytes));
        CHECK_CUDA(cudaMalloc(&d_tau, sizeof(T) * std::min(m, n)));
        CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(call_geqrf_buf(sol, m, n, d_a, &lwork));
        T* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_geqrf(sol, m, n, d_a, d_tau, d_w, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_geqrf(sol, m, n, d_a, d_tau, d_w, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        double s = median(times);
        double flops = 2.0 * double(m) * n * n - (2.0 / 3.0) * double(n) * n * n;
        printf("  geqrf %4dx%-4d: %8.3f ms (%7.1f GF/s)\n", m, n, s * 1e3, flops / s / 1e9);
        cudaFree(d_w); cudaFree(d_tau); cudaFree(d_a); cudaFree(d_as);
    }

    // ------------------------------------------------------------------------
    // [4] Large Dense Spectral Decompositions (syevd & gesvd)
    } // end [3]

    // ------------------------------------------------------------------------
    if (should_run(4)) {
    printf("\n[4] Large Dense Spectral Decompositions (syevd & gesvd)\n");
    {
        int n = 2048;
        auto a_h = make_spd_dense<T>(n);
        size_t abytes = sizeof(T) * (size_t)n * n;
        T *d_as, *d_a, *d_w;
        CHECK_CUDA(cudaMalloc(&d_as, abytes));
        CHECK_CUDA(cudaMalloc(&d_a, abytes));
        CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));
        int lwork = 0;
        CHECK_CUSOLVER(call_syevd_buf(sol, n, d_a, d_w, &lwork));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, sizeof(T) * std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_syevd(sol, n, d_a, d_w, d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_syevd(sol, n, d_a, d_w, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        printf("  syevd n=%4d (ValuesAndVectors): %8.3f ms\n", n, median(times) * 1e3);
        cudaFree(d_work); cudaFree(d_w); cudaFree(d_a); cudaFree(d_as);
    }
    for (auto [m, n] : std::vector<std::pair<int,int>>{{1024, 1024}, {8192, 512}}) {
        auto a_h = make_nonsym_dense<T>(m, n, 77);
        int k = std::min(m, n);
        size_t abytes = sizeof(T) * (size_t)m * n;
        T *d_as, *d_a, *d_s, *d_u, *d_vt, *d_rwork;
        CHECK_CUDA(cudaMalloc(&d_as, abytes));
        CHECK_CUDA(cudaMalloc(&d_a, abytes));
        CHECK_CUDA(cudaMalloc(&d_s, sizeof(T) * k));
        CHECK_CUDA(cudaMalloc(&d_u, sizeof(T) * (size_t)m * k));
        CHECK_CUDA(cudaMalloc(&d_vt, sizeof(T) * (size_t)k * n));
        CHECK_CUDA(cudaMalloc(&d_rwork, sizeof(T) * std::max(k, 1)));
        CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));
        int lwork = 0;
        CHECK_CUSOLVER(call_gesvd_buf(sol, m, n, &lwork, (T*)nullptr));
        T* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, sizeof(T) * std::max(lwork, 1)));

        CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_gesvd(sol, m, n, d_a, d_s, d_u, d_vt, d_work, lwork, d_rwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_gesvd(sol, m, n, d_a, d_s, d_u, d_vt, d_work, lwork, d_rwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        printf("  gesvd %4dx%-4d (Thin)          : %8.3f ms\n", m, n, median(times) * 1e3);
        cudaFree(d_work); cudaFree(d_rwork); cudaFree(d_vt); cudaFree(d_u); cudaFree(d_s); cudaFree(d_a); cudaFree(d_as);
    }

    // ------------------------------------------------------------------------
    // [5] Out-of-L2 Large Sparse SpMV (CSR i32 / i64 & BSR)
    } // end [4]

    // ------------------------------------------------------------------------
    if (should_run(5)) {
    printf("\n[5] Out-of-L2 Large Sparse SpMV (CSR i32 / i64 & BSR)\n");
    for (auto sc : std::vector<SpMvCase>{{"2D 2000^2", 2, 2000}, {"3D 150^3 ", 3, 150}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        if (sc.kind == 2) build_poisson_2d(sc.g, 0.1, rp, ci, vals);
        else build_poisson_3d(sc.g, sc.g, sc.g, 0.1, rp, ci, vals);
        int64_t n = (int64_t)rp.size() - 1;
        int64_t nnz = (int64_t)vals.size();
        std::vector<T> xh((size_t)n);
        for (int64_t i = 0; i < n; ++i) xh[i] = T(det_val((uint64_t)i + 1));

        T *d_v, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

        cusparseDnVecDescr_t vecX, vecY;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, cuda_dtype<T>()));
        T alpha = T(1.0), beta = T(0.0);

        // i32
        {
            int *d_rp, *d_ci;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
            cusparseSpMatDescr_t matA;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &bsz));
            void* d_buf = nullptr;
            if (bsz) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 7; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(elapsed_s(t0));
            }
            double s = median(times);
            double bytes = double(nnz * (sizeof(T) + 4) + (n + 1) * 4 + 2 * n * sizeof(T));
            printf("  csr_spmv     %s (n=%7lld, nnz=%8lld): %7.3f ms (%6.1f GB/s)\n",
                   sc.label, (long long)n, (long long)nnz, s * 1e3, bytes / s / 1e9);
            if (d_buf) cudaFree(d_buf);
            cusparseDestroySpMat(matA);
            cudaFree(d_rp); cudaFree(d_ci);
        }

        // i64
        {
            std::vector<int64_t> rp64(rp.begin(), rp.end()), ci64(ci.begin(), ci.end());
            int64_t *d_rp, *d_ci;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int64_t) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int64_t) * nnz));
            CHECK_CUDA(cudaMemcpy(d_rp, rp64.data(), sizeof(int64_t) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci64.data(), sizeof(int64_t) * nnz, cudaMemcpyHostToDevice));
            cusparseSpMatDescr_t matA;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &bsz));
            void* d_buf = nullptr;
            if (bsz) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 7; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(elapsed_s(t0));
            }
            double s = median(times);
            double bytes = double(nnz * (sizeof(T) + 8) + (n + 1) * 8 + 2 * n * sizeof(T));
            printf("  csr_spmv_i64 %s (n=%7lld, nnz=%8lld): %7.3f ms (%6.1f GB/s)\n",
                   sc.label, (long long)n, (long long)nnz, s * 1e3, bytes / s / 1e9);
            if (d_buf) cudaFree(d_buf);
            cusparseDestroySpMat(matA);
            cudaFree(d_rp); cudaFree(d_ci);
        }

        cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
        cudaFree(d_v); cudaFree(d_x); cudaFree(d_y);
    }

    for (auto [b, mb] : std::vector<std::pair<int,int>>{{3, 300000}, {6, 150000}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        build_bsr_banded(mb, b, rp, ci, vals);
        int nnzb = (int)ci.size();
        size_t nnz = vals.size();
        int n = mb * b;
        std::vector<T> xh(n);
        for (int i = 0; i < n; ++i) xh[i] = T(det_val((uint64_t)i + 9));
        int *d_rp, *d_ci; T *d_v, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (mb + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnzb));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (mb + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnzb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

        T alpha = T(1.0), beta = T(0.0);
        CHECK_CUSPARSE(call_bsrmv(sp, mb, nnzb, &alpha, descr, d_v, d_rp, d_ci, b, d_x, &beta, d_y));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> times;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(call_bsrmv(sp, mb, nnzb, &alpha, descr, d_v, d_rp, d_ci, b, d_x, &beta, d_y));
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(elapsed_s(t0));
        }
        double s = median(times);
        double bytes = double(nnz * sizeof(T) + (size_t)nnzb * 4 + (size_t)(mb + 1) * 4 + 2 * (size_t)n * sizeof(T));
        printf("  bsr_spmv     b=%d (mb=%6d, nnz=%8zu): %7.3f ms (%6.1f GB/s)\n",
               b, mb, nnz, s * 1e3, bytes / s / 1e9);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_x); cudaFree(d_y);
    }

    // ------------------------------------------------------------------------
    // [6] Large Sparse SpMM, GeAM & SpGEMM
    } // end [5]

    // ------------------------------------------------------------------------
    if (should_run(6)) {
    printf("\n[6] Large Sparse SpMM, GeAM & SpGEMM\n");
    {
        int g = 500, n = g * g, ncols = 64;
        std::vector<int> rp, ci; std::vector<T> vals;
        build_poisson_2d(g, 0.1, rp, ci, vals);
        int nnz = (int)vals.size();
        int *d_rp, *d_ci; T *d_v;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));

        // SpMM
        {
            auto b_h = make_nonsym_dense<T>(n, ncols, 88);
            T *d_b, *d_c;
            CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * (size_t)n * ncols));
            CHECK_CUDA(cudaMalloc(&d_c, sizeof(T) * (size_t)n * ncols));
            CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), sizeof(T) * (size_t)n * ncols, cudaMemcpyHostToDevice));
            cusparseSpMatDescr_t matA; cusparseDnMatDescr_t matB, matC;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, ncols, n, d_b, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, ncols, n, d_c, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            T alpha = T(1.0), beta = T(0.0);
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &bsz));
            void* d_buf = nullptr;
            if (bsz) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(elapsed_s(t0));
            }
            double s = median(times);
            printf("  csr_spmm   500^2 x 64 (n=%6d, nnz=%7d): %7.3f ms (%6.1f GF/s)\n",
                   n, nnz, s * 1e3, (2.0 * double(nnz) * ncols) / s / 1e9);
            if (d_buf) cudaFree(d_buf);
            cusparseDestroySpMat(matA); cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
            cudaFree(d_b); cudaFree(d_c);
        }

        // csr_geam
        {
            std::vector<int> rpb, cib; std::vector<T> vb;
            rpb.push_back(0);
            for (int i = 0; i < n; ++i) {
                if (i >= 2) { cib.push_back(i - 2); vb.push_back(T(0.25)); }
                cib.push_back(i); vb.push_back(T(1.5));
                if (i + 2 < n) { cib.push_back(i + 2); vb.push_back(T(0.25)); }
                rpb.push_back((int)cib.size());
            }
            int nnzb = (int)vb.size();
            int *d_rpb, *d_cib, *d_rpc, *d_cic = nullptr; T *d_vb, *d_vc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_rpb, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_cib, sizeof(int) * nnzb));
            CHECK_CUDA(cudaMalloc(&d_vb, sizeof(T) * nnzb));
            CHECK_CUDA(cudaMalloc(&d_rpc, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMemcpy(d_rpb, rpb.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cib, cib.data(), sizeof(int) * nnzb, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vb, vb.data(), sizeof(T) * nnzb, cudaMemcpyHostToDevice));
            T alpha = T(1.2), beta = T(-0.7);
            size_t bsz = 0;
            CHECK_CUSPARSE(call_csrgeam2_buf(sp, n, &alpha, descr, nnz, d_v, d_rp, d_ci,
                &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, &bsz));
            void* d_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_buf, std::max(bsz, (size_t)1)));
            int nnzc = 0;
            CHECK_CUSPARSE(cusparseXcsrgeam2Nnz(sp, n, n, descr, nnz, d_rp, d_ci, descr, nnzb, d_rpb, d_cib, descr, d_rpc, &nnzc, d_buf));
            CHECK_CUDA(cudaMalloc(&d_cic, sizeof(int) * nnzc));
            CHECK_CUDA(cudaMalloc(&d_vc, sizeof(T) * nnzc));
            CHECK_CUSPARSE(call_csrgeam2(sp, n, &alpha, descr, nnz, d_v, d_rp, d_ci,
                &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> t_full, t_num;
            for (int it = 0; it < 5; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseXcsrgeam2Nnz(sp, n, n, descr, nnz, d_rp, d_ci, descr, nnzb, d_rpb, d_cib, descr, d_rpc, &nnzc, d_buf));
                CHECK_CUSPARSE(call_csrgeam2(sp, n, &alpha, descr, nnz, d_v, d_rp, d_ci,
                    &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_full.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < 7; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(call_csrgeam2(sp, n, &alpha, descr, nnz, d_v, d_rp, d_ci,
                    &beta, descr, nnzb, d_vb, d_rpb, d_cib, descr, d_vc, d_rpc, d_cic, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_num.push_back(elapsed_s(t0));
            }
            printf("  csr_geam   500^2 (n=%6d, nnz_c=%7d): full=%6.3f ms | num=%6.3f ms\n",
                   n, nnzc, median(t_full) * 1e3, median(t_num) * 1e3);
            cudaFree(d_buf); cudaFree(d_rpb); cudaFree(d_cib); cudaFree(d_vb);
            cudaFree(d_rpc); cudaFree(d_cic); cudaFree(d_vc);
        }
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
    }

    // SpGEMM A*A on 2D 400^2 and 3D 50^3
    for (auto sc : std::vector<SpMvCase>{{"2D 400^2", 2, 400}, {"3D 50^3 ", 3, 50}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        if (sc.kind == 2) build_poisson_2d(sc.g, 0.25, rp, ci, vals);
        else build_poisson_3d(sc.g, sc.g, sc.g, 0.25, rp, ci, vals);
        int n = (int)rp.size() - 1, nnz = (int)vals.size();
        int *d_rp, *d_ci; T *d_v;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA, matC;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        T alpha = T(1.0), beta = T(0.0);

        auto run_full = [&](int64_t& out_nnzc) {
            cusparseSpGEMMDescr_t gdesc;
            CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&gdesc));
            size_t b1 = 0, b2 = 0;
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, nullptr));
            void* p1 = nullptr; if (b1) CHECK_CUDA(cudaMalloc(&p1, b1));
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, p1));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, nullptr));
            void* p2 = nullptr; if (b2) CHECK_CUDA(cudaMalloc(&p2, b2));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, p2));
            int64_t cr, cc, cnnz;
            CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &cr, &cc, &cnnz));
            out_nnzc = cnnz;
            int *crp, *cci; T *cv;
            CHECK_CUDA(cudaMalloc(&crp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&cci, sizeof(int) * cnnz));
            CHECK_CUDA(cudaMalloc(&cv, sizeof(T) * cnnz));
            CHECK_CUSPARSE(cusparseCsrSetPointers(matC, crp, cci, cv));
            CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
            CHECK_CUDA(cudaDeviceSynchronize());
            cudaFree(crp); cudaFree(cci); cudaFree(cv);
            if (p1) cudaFree(p1); if (p2) cudaFree(p2);
            cusparseSpGEMM_destroyDescr(gdesc);
        };

        int64_t nnzc = 0;
        run_full(nnzc);
        std::vector<double> t_full;
        for (int it = 0; it < 5; ++it) {
            auto t0 = clock::now();
            run_full(nnzc);
            t_full.push_back(elapsed_s(t0));
        }

        // Reuse
        cusparseSpGEMMDescr_t gdesc;
        CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&gdesc));
        size_t b1 = 0, b2 = 0;
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, nullptr));
        void* p1 = nullptr; if (b1) CHECK_CUDA(cudaMalloc(&p1, b1));
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, p1));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, nullptr));
        void* p2 = nullptr; if (b2) CHECK_CUDA(cudaMalloc(&p2, b2));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, p2));
        int *crp, *cci; T *cv;
        CHECK_CUDA(cudaMalloc(&crp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&cci, sizeof(int) * nnzc));
        CHECK_CUDA(cudaMalloc(&cv, sizeof(T) * nnzc));
        CHECK_CUSPARSE(cusparseCsrSetPointers(matC, crp, cci, cv));
        CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_reuse;
        for (int it = 0; it < 5; ++it) {
            auto t0 = clock::now();
            CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, p2));
            CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_reuse.push_back(elapsed_s(t0));
        }
        printf("  csr_spgemm %s (n=%6d, nnz_a=%7d, nnz_c=%7lld): full=%6.3f ms | reuse=%6.3f ms\n",
               sc.label, n, nnz, (long long)nnzc, median(t_full) * 1e3, median(t_reuse) * 1e3);
        cudaFree(crp); cudaFree(cci); cudaFree(cv);
        if (p1) cudaFree(p1); if (p2) cudaFree(p2);
        cusparseSpGEMM_destroyDescr(gdesc);
        cusparseDestroySpMat(matA); cusparseDestroySpMat(matC);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
    }

    // ------------------------------------------------------------------------
    // [7] Large Strided-Batched Dense (gemm, potrf, potrs)
    } // end [6]

    // ------------------------------------------------------------------------
    if (should_run(7)) {
    printf("\n[7] Large Strided-Batched Dense (gemm, potrfBatched, trsmBatched x2)\n");
    for (auto [batch, n] : std::vector<std::pair<int,int>>{{65536, 6}, {32768, 9}, {4096, 32}}) {
        size_t stride = (size_t)n * n;
        size_t total = (size_t)batch * stride;
        auto a_h = make_batched_spd<T>(batch, n);
        auto b_h = make_batched_rect<T>(batch, n, n, 1001);
        T *d_as, *d_a, *d_bs, *d_b, *d_c;
        CHECK_CUDA(cudaMalloc(&d_as, sizeof(T) * total));
        CHECK_CUDA(cudaMalloc(&d_a, sizeof(T) * total));
        CHECK_CUDA(cudaMalloc(&d_bs, sizeof(T) * total));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * total));
        CHECK_CUDA(cudaMalloc(&d_c, sizeof(T) * total));
        CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), sizeof(T) * total, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), sizeof(T) * total, cudaMemcpyHostToDevice));

        std::vector<T*> a_ptrs_h(batch), b_ptrs_h(batch);
        for (int b = 0; b < batch; ++b) {
            a_ptrs_h[b] = d_a + (size_t)b * stride;
            b_ptrs_h[b] = d_b + (size_t)b * stride;
        }
        T **d_a_ptrs, **d_b_ptrs;
        int* d_binfo;
        CHECK_CUDA(cudaMalloc(&d_a_ptrs, sizeof(T*) * batch));
        CHECK_CUDA(cudaMalloc(&d_b_ptrs, sizeof(T*) * batch));
        CHECK_CUDA(cudaMalloc(&d_binfo, sizeof(int) * batch));
        CHECK_CUDA(cudaMemcpy(d_a_ptrs, a_ptrs_h.data(), sizeof(T*) * batch, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_ptrs, b_ptrs_h.data(), sizeof(T*) * batch, cudaMemcpyHostToDevice));

        CHECK_CUBLAS(call_gemm_batched(blas, n, d_as, d_bs, d_c, batch));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> t_g, t_pf, t_ps;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_gemm_batched(blas, n, d_as, d_bs, d_c, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_g.push_back(elapsed_s(t0));
        }

        CHECK_CUDA(cudaMemcpy(d_a, d_as, sizeof(T) * total, cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(call_potrf_batched(sol, n, d_a_ptrs, d_binfo, batch));
        CHECK_CUDA(cudaMemcpy(d_b, d_bs, sizeof(T) * total, cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
        CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_T, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
        CHECK_CUDA(cudaDeviceSynchronize());

        for (int it = 0; it < 7; ++it) {
            CHECK_CUDA(cudaMemcpy(d_a, d_as, sizeof(T) * total, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSOLVER(call_potrf_batched(sol, n, d_a_ptrs, d_binfo, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_pf.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 7; ++it) {
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, sizeof(T) * total, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_T, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_ps.push_back(elapsed_s(t0));
        }
        double gm = median(t_g), pf = median(t_pf), ps = median(t_ps);
        printf("  %5d x %2dx%-2d: gemm=%6.3f ms (%6.1f GF/s) | potrf=%6.3f ms | potrs=%6.3f ms\n",
               batch, n, n, gm * 1e3, (double(batch) * 2.0 * n * n * n) / gm / 1e9, pf * 1e3, ps * 1e3);
        cudaFree(d_binfo); cudaFree(d_a_ptrs); cudaFree(d_b_ptrs);
        cudaFree(d_as); cudaFree(d_a); cudaFree(d_bs); cudaFree(d_b); cudaFree(d_c);
    }

    // ------------------------------------------------------------------------
    // [8] Large Sparse Direct SPD Cholesky (cuDSS 0.7.0 CUDSS_MTYPE_SPD)
    } // end [7]

    // ------------------------------------------------------------------------
    if (should_run(8)) {
    printf("\n[8] Large Sparse Direct SPD Cholesky (Native cuDSS CUDSS_MTYPE_SPD)\n");
    for (auto c : std::vector<DirectCase>{
            {"2D 500x500", 2, 500, 0.1},
            {"3D 32x32x32", 3, 32, 0.1},
            {"3D 40x40x40", 3, 40, 0.1}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        if (c.kind == 2) build_poisson_2d(c.g, c.shift, rp, ci, vals);
        else build_poisson_3d(c.g, c.g, c.g, c.shift, rp, ci, vals);
        int n = (int)rp.size() - 1, nnz = (int)vals.size();
        std::vector<T> bh(n);
        for (int i = 0; i < n; ++i) bh[i] = T(det_val((uint64_t)i + 77));

        int *d_rp, *d_ci; T *d_v, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, bh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

        cudssConfig_t cfg; cudssData_t data;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(dss, &data));
        cudssMatrix_t matA, matB, matX;
        CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_v,
            CUDA_R_32I, cuda_dtype<T>(), CUDSS_MTYPE_SPD, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&matB, n, 1, n, d_b, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&matX, n, 1, n, d_x, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

        auto t_an0 = clock::now();
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        double an_ms = elapsed_s(t_an0) * 1e3;

        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());

        int iters = (c.g == 40 && sizeof(T) == 8) ? 3 : 5;
        std::vector<double> t_fac, t_refac, t_slv;
        for (int it = 0; it < iters; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_fac.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < iters; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_refac.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 5; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_slv.push_back(elapsed_s(t0));
        }
        printf("  %-11s (n=%6d): analyze=%7.1f ms, fac=%7.2f ms, refac=%7.2f ms, solve=%6.2f ms\n",
               c.label, n, an_ms, median(t_fac) * 1e3, median(t_refac) * 1e3, median(t_slv) * 1e3);

        cudssMatrixDestroy(matA); cudssMatrixDestroy(matB); cudssMatrixDestroy(matX);
        cudssDataDestroy(dss, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }

    // ------------------------------------------------------------------------
    // [9] Large Sparse Indefinite L D L^T (cuDSS 0.7.0 CUDSS_MTYPE_SYMMETRIC)
    } // end [8]

    // ------------------------------------------------------------------------
    if (should_run(9)) {
    printf("\n[9] Large Sparse Indefinite L D L^T (Native cuDSS CUDSS_MTYPE_SYMMETRIC)\n");
    for (auto c : std::vector<DirectCase>{
            {"2D Helmholtz 200^2", 2, 200, -0.8},
            {"3D Indefinite 24^3", 3, 24, -1.0}}) {
        std::vector<int> rp, ci; std::vector<T> vals;
        if (c.kind == 2) build_poisson_2d(c.g, c.shift, rp, ci, vals);
        else build_poisson_3d(c.g, c.g, c.g, c.shift, rp, ci, vals);
        int n = (int)rp.size() - 1, nnz = (int)vals.size();
        std::vector<T> bh(n);
        for (int i = 0; i < n; ++i) bh[i] = T(det_val((uint64_t)i + 333));

        int *d_rp, *d_ci; T *d_v, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * n));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, bh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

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

        std::vector<double> t_fac, t_refac, t_slv;
        for (int it = 0; it < 3; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_fac.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 3; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_refac.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 5; ++it) {
            auto t0 = clock::now();
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_slv.push_back(elapsed_s(t0));
        }
        printf("  %-18s (n=%5d): analyze=%6.1f ms, fac=%7.2f ms, refac=%7.2f ms, solve=%5.2f ms\n",
               c.label, n, an_ms, median(t_fac) * 1e3, median(t_refac) * 1e3, median(t_slv) * 1e3);

        cudssMatrixDestroy(matA); cudssMatrixDestroy(matB); cudssMatrixDestroy(matX);
        cudssDataDestroy(dss, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }

    // ------------------------------------------------------------------------
    // [10] Large IC(0) Refactorization (cusparse*csric02 on 400^2)
    } // end [9]

    // ------------------------------------------------------------------------
    if (should_run(10)) {
    printf("\n[10] Large IC(0) Factorization (cusparse*csric02 on 400^2)\n");
    {
        int g = 400, n = g * g;
        std::vector<int> rp, ci; std::vector<T> vals;
        build_poisson_2d(g, 1e-3, rp, ci, vals);
        int nnz = (int)vals.size();
        int *d_rp, *d_ci; T *d_vs, *d_v;
        CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
        CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_vs, sizeof(T) * nnz));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vs, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));

        cusparseMatDescr_t m_ic;
        CHECK_CUSPARSE(cusparseCreateMatDescr(&m_ic));
        CHECK_CUSPARSE(cusparseSetMatType(m_ic, CUSPARSE_MATRIX_TYPE_GENERAL));
        CHECK_CUSPARSE(cusparseSetMatFillMode(m_ic, CUSPARSE_FILL_MODE_LOWER));
        CHECK_CUSPARSE(cusparseSetMatDiagType(m_ic, CUSPARSE_DIAG_TYPE_NON_UNIT));
        CHECK_CUSPARSE(cusparseSetMatIndexBase(m_ic, CUSPARSE_INDEX_BASE_ZERO));

        csric02Info_t info;
        CHECK_CUSPARSE(cusparseCreateCsric02Info(&info));
        int bsz = 0;
        CHECK_CUSPARSE(call_csric02_buf(sp, n, nnz, m_ic, d_v, d_rp, d_ci, info, &bsz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max(bsz, 1)));
        CHECK_CUDA(cudaMemcpy(d_v, d_vs, sizeof(T) * nnz, cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(call_csric02_an(sp, n, nnz, m_ic, d_v, d_rp, d_ci, info, d_buf));
        CHECK_CUSPARSE(call_csric02_fac(sp, n, nnz, m_ic, d_v, d_rp, d_ci, info, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_fac;
        for (int it = 0; it < 5; ++it) {
            CHECK_CUDA(cudaMemcpy(d_v, d_vs, sizeof(T) * nnz, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = clock::now();
            CHECK_CUSPARSE(call_csric02_fac(sp, n, nnz, m_ic, d_v, d_rp, d_ci, info, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_fac.push_back(elapsed_s(t0));
        }
        printf("  csric02 400^2 (n=%6d, nnz=%7d): fac=%5.2f ms\n", n, nnz, median(t_fac) * 1e3);
        cusparseDestroyCsric02Info(info);
        cusparseDestroyMatDescr(m_ic);
        cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vs); cudaFree(d_v);
    }
    } // end [10]

    // ------------------------------------------------------------------------
    // [12] Out-of-L2 BLAS-1 (dot, axpy, scal, nrm2, iamax)
    // ------------------------------------------------------------------------
    if (should_run(12)) {
        printf("\n[12] Out-of-L2 BLAS-1 (cuBLAS, CUBLAS_POINTER_MODE_DEVICE)\n");
        int n_vec = (sizeof(T) == 8) ? 16777216 : 33554432;
        std::vector<T> xh(n_vec), yh(n_vec);
        for (int i = 0; i < n_vec; ++i) {
            xh[i] = T(det_val((uint64_t)i + 17));
            yh[i] = T(det_val((uint64_t)i + 101));
        }
        T *d_x, *d_y, *d_alpha, *d_out;
        int *d_idx;
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * (size_t)n_vec));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * (size_t)n_vec));
        CHECK_CUDA(cudaMalloc(&d_alpha, sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_idx, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * (size_t)n_vec, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, yh.data(), sizeof(T) * (size_t)n_vec, cudaMemcpyHostToDevice));
        T alpha_h = T(1.375);
        CHECK_CUDA(cudaMemcpy(d_alpha, &alpha_h, sizeof(T), cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(call_dot(blas, n_vec, d_x, d_y, d_out));
        CHECK_CUBLAS(call_axpy(blas, n_vec, d_alpha, d_x, d_y));
        CHECK_CUBLAS(call_scal(blas, n_vec, d_alpha, d_y));
        CHECK_CUBLAS(call_nrm2(blas, n_vec, d_x, d_out));
        CHECK_CUBLAS(call_iamax(blas, n_vec, d_x, d_idx));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> td, ta, ts, tn, tm;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_dot(blas, n_vec, d_x, d_y, d_out));
            CHECK_CUDA(cudaDeviceSynchronize());
            td.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_axpy(blas, n_vec, d_alpha, d_x, d_y));
            CHECK_CUDA(cudaDeviceSynchronize());
            ta.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_scal(blas, n_vec, d_alpha, d_y));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_nrm2(blas, n_vec, d_x, d_out));
            CHECK_CUDA(cudaDeviceSynchronize());
            tn.push_back(elapsed_s(t0));
        }
        for (int it = 0; it < 9; ++it) {
            auto t0 = clock::now();
            CHECK_CUBLAS(call_iamax(blas, n_vec, d_x, d_idx));
            CHECK_CUDA(cudaDeviceSynchronize());
            tm.push_back(elapsed_s(t0));
        }
        CHECK_CUBLAS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));

        double vb = double((size_t)n_vec * sizeof(T));
        double sd = median(td), sa = median(ta), ss = median(ts), sn = median(tn), sm = median(tm);
        printf("  n=%d (%.0f MB/vec):\n", n_vec, vb / 1e6);
        printf("    dot   (2R  ): %6.3f ms (%5.1f GB/s)\n", sd * 1e3, 2.0 * vb / sd / 1e9);
        printf("    axpy  (2R1W): %6.3f ms (%5.1f GB/s)\n", sa * 1e3, 3.0 * vb / sa / 1e9);
        printf("    scal  (1R1W): %6.3f ms (%5.1f GB/s)\n", ss * 1e3, 2.0 * vb / ss / 1e9);
        printf("    nrm2  (1R  ): %6.3f ms (%5.1f GB/s)\n", sn * 1e3, 1.0 * vb / sn / 1e9);
        printf("    iamax (1R  ): %6.3f ms (%5.1f GB/s)\n", sm * 1e3, 1.0 * vb / sm / 1e9);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_alpha); cudaFree(d_out); cudaFree(d_idx);
    }

    // ------------------------------------------------------------------------
    // [13] Large Dense BLAS-2, TRSM, ormqr & Upper Cholesky
    // ------------------------------------------------------------------------
    if (should_run(13)) {
        printf("\n[13] Large Dense BLAS-2, TRSM, ormqr & Upper Cholesky (n=4096, 8192)\n");
        int nrhs = 64;
        for (int n : {4096, 8192}) {
            int iters = (n >= 8192 && sizeof(T) == 8) ? 3 : 5;
            size_t abytes = sizeof(T) * (size_t)n * n;
            size_t bbytes = sizeof(T) * (size_t)n * nrhs;
            auto a_h = make_spd_dense<T>(n);
            auto b_h = make_nonsym_dense<T>(n, nrhs, 29);
            std::vector<T> xh(n);
            for (int i = 0; i < n; ++i) xh[i] = T(det_val((uint64_t)i + 19));

            T *d_as, *d_a, *d_xs, *d_x, *d_y, *d_bs, *d_b;
            CHECK_CUDA(cudaMalloc(&d_as, abytes));
            CHECK_CUDA(cudaMalloc(&d_a, abytes));
            CHECK_CUDA(cudaMalloc(&d_xs, sizeof(T) * n));
            CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
            CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
            CHECK_CUDA(cudaMalloc(&d_bs, bbytes));
            CHECK_CUDA(cudaMalloc(&d_b, bbytes));
            CHECK_CUDA(cudaMemcpy(d_as, a_h.data(), abytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xs, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), bbytes, cudaMemcpyHostToDevice));

            CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_N, n, d_as, d_xs, d_y));
            CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_T, n, d_as, d_xs, d_y));
            CHECK_CUDA(cudaMemcpy(d_x, d_xs, sizeof(T) * n, cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(call_trsv(blas, n, d_as, d_x));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(call_trsm(blas, n, nrhs, d_as, d_b));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> tgn, tgt, ttv, ttm;
            for (int it = 0; it < iters; ++it) {
                auto t0 = clock::now();
                CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_N, n, d_as, d_xs, d_y));
                CHECK_CUDA(cudaDeviceSynchronize());
                tgn.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                auto t0 = clock::now();
                CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_T, n, d_as, d_xs, d_y));
                CHECK_CUDA(cudaDeviceSynchronize());
                tgt.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_x, d_xs, sizeof(T) * n, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUBLAS(call_trsv(blas, n, d_as, d_x));
                CHECK_CUDA(cudaDeviceSynchronize());
                ttv.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUBLAS(call_trsm(blas, n, nrhs, d_as, d_b));
                CHECK_CUDA(cudaDeviceSynchronize());
                ttm.push_back(elapsed_s(t0));
            }
            double sgn = median(tgn), sgt = median(tgt), stv = median(ttv), stm = median(ttm);
            double mb = double(abytes);
            printf("  n=%4d: gemv(N)=%6.3f ms (%5.1f GB/s) | gemv(T)=%6.3f ms (%5.1f GB/s) | trsv(L)=%6.3f ms | trsm(L,64)=%6.3f ms (%6.1f GF/s)\n",
                   n, sgn * 1e3, mb / sgn / 1e9, sgt * 1e3, mb / sgt / 1e9, stv * 1e3, stm * 1e3, (double(n) * n * nrhs) / stm / 1e9);

            // potrf(U) & potrs(U)
            int lwork = 0;
            CHECK_CUSOLVER(call_potrf_u_buf(sol, n, d_a, &lwork));
            T* d_w = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * std::max(lwork, 1)));
            CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_potrf_u(sol, n, d_a, d_w, lwork, d_info));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_potrs_u(sol, n, nrhs, d_a, d_b, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> tpf, tps;
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_a, d_as, abytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_potrf_u(sol, n, d_a, d_w, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                tpf.push_back(elapsed_s(t0));
            }
            for (int it = 0; it < iters; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_potrs_u(sol, n, nrhs, d_a, d_b, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                tps.push_back(elapsed_s(t0));
            }
            double spf = median(tpf), sps = median(tps);
            printf("  potrf(U) n=%4d: %8.3f ms (%7.1f GF/s) | potrs(U): %7.3f ms (%6.1f GF/s)\n",
                   n, spf * 1e3, (double(n) * n * n / 3.0) / spf / 1e9, sps * 1e3, (2.0 * double(n) * n * nrhs) / sps / 1e9);
            cudaFree(d_w); cudaFree(d_as); cudaFree(d_a); cudaFree(d_xs); cudaFree(d_x); cudaFree(d_y); cudaFree(d_bs); cudaFree(d_b);
        }

        // ormqr(T) at 4096x4096 & 8192x2048 (nrhs=64)
        for (auto [m, n] : std::vector<std::pair<int,int>>{{4096, 4096}, {8192, 2048}}) {
            int k = std::min(m, n);
            auto a_h = make_nonsym_dense<T>(m, n, 66);
            auto b_h = make_nonsym_dense<T>(m, nrhs, 77);
            size_t abytes = sizeof(T) * (size_t)m * n;
            size_t bbytes = sizeof(T) * (size_t)m * nrhs;
            T *d_a, *d_tau, *d_bs, *d_b;
            CHECK_CUDA(cudaMalloc(&d_a, abytes));
            CHECK_CUDA(cudaMalloc(&d_tau, sizeof(T) * k));
            CHECK_CUDA(cudaMalloc(&d_bs, bbytes));
            CHECK_CUDA(cudaMalloc(&d_b, bbytes));
            CHECK_CUDA(cudaMemcpy(d_a, a_h.data(), abytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), bbytes, cudaMemcpyHostToDevice));
            int lw_q = 0, lw_o = 0;
            CHECK_CUSOLVER(call_geqrf_buf(sol, m, n, d_a, &lw_q));
            CHECK_CUSOLVER(call_ormqr_buf(sol, m, nrhs, k, d_a, d_tau, d_b, &lw_o));
            T* d_w = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, sizeof(T) * std::max({lw_q, lw_o, 1})));
            CHECK_CUSOLVER(call_geqrf(sol, m, n, d_a, d_tau, d_w, lw_q, d_info));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_ormqr(sol, m, nrhs, k, d_a, d_tau, d_b, d_w, lw_o, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> t_orm;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, bbytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSOLVER(call_ormqr(sol, m, nrhs, k, d_a, d_tau, d_b, d_w, lw_o, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_orm.push_back(elapsed_s(t0));
            }
            double s = median(t_orm);
            double flops = (4.0 * double(m) * n - 2.0 * double(n) * n) * double(nrhs);
            printf("  ormqr(T) %4dx%-4d (nrhs=%d): %7.3f ms (%6.1f GF/s)\n", m, n, nrhs, s * 1e3, flops / s / 1e9);
            cudaFree(d_w); cudaFree(d_a); cudaFree(d_tau); cudaFree(d_bs); cudaFree(d_b);
        }
    }

    // ------------------------------------------------------------------------
    // [14] Large CUB Radix Sort & Standalone cusparseSpSV
    // ------------------------------------------------------------------------
    if (should_run(14)) {
        printf("\n[14] Large Radix Sort (CUB) & Standalone cusparseSpSV\n");
#ifdef __CUDACC__
        if (sizeof(T) == 4) {
            for (int n_pairs : {16777216, 33554432}) {
                std::vector<uint32_t> kh(n_pairs), vh(n_pairs);
                for (int i = 0; i < n_pairs; ++i) {
                    kh[i] = (uint32_t)splitmix64((uint64_t)i + 777);
                    vh[i] = (uint32_t)i;
                }
                uint32_t *d_ki, *d_ko, *d_vi, *d_vo;
                CHECK_CUDA(cudaMalloc(&d_ki, sizeof(uint32_t) * n_pairs));
                CHECK_CUDA(cudaMalloc(&d_ko, sizeof(uint32_t) * n_pairs));
                CHECK_CUDA(cudaMalloc(&d_vi, sizeof(uint32_t) * n_pairs));
                CHECK_CUDA(cudaMalloc(&d_vo, sizeof(uint32_t) * n_pairs));
                CHECK_CUDA(cudaMemcpy(d_ki, kh.data(), sizeof(uint32_t) * n_pairs, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_vi, vh.data(), sizeof(uint32_t) * n_pairs, cudaMemcpyHostToDevice));
                void* d_tmp = nullptr;
                size_t tmp_bytes = 0;
                CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_ki, d_ko, d_vi, d_vo, n_pairs));
                CHECK_CUDA(cudaMalloc(&d_tmp, tmp_bytes));
                CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_ki, d_ko, d_vi, d_vo, n_pairs));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<double> times;
                for (int it = 0; it < 5; ++it) {
                    auto t0 = clock::now();
                    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_ki, d_ko, d_vi, d_vo, n_pairs));
                    CHECK_CUDA(cudaDeviceSynchronize());
                    times.push_back(elapsed_s(t0));
                }
                double s = median(times);
                printf("  cub::SortPairs       (n=%8d, 32b): %7.3f ms (%6.2f GKeys/s)\n",
                       n_pairs, s * 1e3, double(n_pairs) / s / 1e9);
                cudaFree(d_tmp); cudaFree(d_ki); cudaFree(d_ko); cudaFree(d_vi); cudaFree(d_vo);
            }
        }
#endif
        struct SpSvCase { const char* label; int kind; int g; };
        for (auto sc : std::vector<SpSvCase>{{"2D 400^2", 2, 400}, {"2D 500^2", 2, 500}, {"3D 50^3 ", 3, 50}}) {
            std::vector<int> rp, ci, lrp, lci; std::vector<T> vals, lvals;
            if (sc.kind == 2) build_poisson_2d(sc.g, 0.1, rp, ci, vals);
            else build_poisson_3d(sc.g, sc.g, sc.g, 0.1, rp, ci, vals);
            int n = (int)rp.size() - 1;
            extract_lower_csr(n, rp, ci, vals, lrp, lci, lvals);
            int nnz = (int)lvals.size();
            std::vector<T> bh(n);
            for (int i = 0; i < n; ++i) bh[i] = T(det_val((uint64_t)i + 55));

            int *d_rp, *d_ci; T *d_v, *d_b, *d_x;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
            CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * n));
            CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
            CHECK_CUDA(cudaMemcpy(d_rp, lrp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, lci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, lvals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, bh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

            cusparseSpMatDescr_t matL;
            cusparseDnVecDescr_t vecB, vecX;
            CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_v,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
            cusparseFillMode_t fm = CUSPARSE_FILL_MODE_LOWER;
            cusparseDiagType_t dt = CUSPARSE_DIAG_TYPE_NON_UNIT;
            CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fm, sizeof(fm)));
            CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &dt, sizeof(dt)));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecB, n, d_b, cuda_dtype<T>()));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
            cusparseSpSVDescr_t svd;
            CHECK_CUSPARSE(cusparseSpSV_createDescr(&svd));
            T alpha = T(1.0);
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matL, vecB, vecX,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svd, &bsz));
            void* d_buf = nullptr;
            if (bsz) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matL, vecB, vecX,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svd, d_buf));
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matL, vecB, vecX,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svd));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < 7; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matL, vecB, vecX,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svd));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(elapsed_s(t0));
            }
            printf("  cusparseSpSV(L) %s (n=%6d, nnz=%7d): %7.3f ms\n", sc.label, n, nnz, median(times) * 1e3);
            cusparseSpSV_destroyDescr(svd);
            cusparseDestroySpMat(matL); cusparseDestroyDnVec(vecB); cusparseDestroyDnVec(vecX);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
        }
    }

    // ------------------------------------------------------------------------
    // [15] Large CSR Transpose, Trans-SpMV & csr_gram (A^T A)
    // ------------------------------------------------------------------------
    if (should_run(15)) {
        printf("\n[15] Large CSR Transpose, Trans-SpMV & csr_gram (cuSPARSE)\n");
        // CSR transpose & SpMV(T) on 2D 2000^2 (20M nnz)
        {
            std::vector<int> rp, ci; std::vector<T> vals;
            build_poisson_2d(2000, 0.1, rp, ci, vals);
            int n = (int)rp.size() - 1, nnz = (int)vals.size();
            std::vector<T> xh(n);
            for (int i = 0; i < n; ++i) xh[i] = T(det_val((uint64_t)i + 31));
            int *d_rp, *d_ci, *d_trp, *d_tci; T *d_v, *d_tv, *d_x, *d_y;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
            CHECK_CUDA(cudaMalloc(&d_trp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_tci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMalloc(&d_tv, sizeof(T) * nnz));
            CHECK_CUDA(cudaMalloc(&d_x, sizeof(T) * n));
            CHECK_CUDA(cudaMalloc(&d_y, sizeof(T) * n));
            CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(T) * n, cudaMemcpyHostToDevice));

            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(sp, n, n, nnz, d_v, d_rp, d_ci, d_tv, d_trp, d_tci,
                cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &bsz));
            void* d_buf = nullptr;
            if (bsz) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseCsr2cscEx2(sp, n, n, nnz, d_v, d_rp, d_ci, d_tv, d_trp, d_tci,
                cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t_tr;
            for (int it = 0; it < 5; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseCsr2cscEx2(sp, n, n, nnz, d_v, d_rp, d_ci, d_tv, d_trp, d_tci,
                    cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_tr.push_back(elapsed_s(t0));
            }
            printf("  cusparseCsr2cscEx2 2D 2000^2 (n=%7d, nnz=%8d): %7.3f ms\n", n, nnz, median(t_tr) * 1e3);
            if (d_buf) cudaFree(d_buf);

            cusparseSpMatDescr_t matA;
            cusparseDnVecDescr_t vecX, vecY;
            CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, cuda_dtype<T>()));
            T alpha = T(1.0), beta = T(0.0);
            size_t mbsz = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &mbsz));
            void* d_mbuf = nullptr;
            if (mbsz) CHECK_CUDA(cudaMalloc(&d_mbuf, mbsz));
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_mbuf));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t_mv;
            for (int it = 0; it < 5; ++it) {
                auto t0 = clock::now();
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_mbuf));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_mv.push_back(elapsed_s(t0));
            }
            printf("  cusparseSpMV(T)    2D 2000^2 (n=%7d, nnz=%8d): %7.3f ms\n", n, nnz, median(t_mv) * 1e3);
            if (d_mbuf) cudaFree(d_mbuf);
            cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
            cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_trp); cudaFree(d_tci); cudaFree(d_tv); cudaFree(d_x); cudaFree(d_y);
        }

        // csr_gram (A^T A = Csr2csc + SpGEMM) on 2D 400^2 conv-diff & 3D 50^3
        struct GramCase { const char* label; int kind; int g; };
        for (auto gc : std::vector<GramCase>{{"2D 400^2", 2, 400}, {"3D 50^3 ", 3, 50}}) {
            std::vector<int> rp, ci; std::vector<T> vals;
            if (gc.kind == 2) build_convdiff_2d(gc.g, 0.25, 0.2, rp, ci, vals);
            else build_poisson_3d(gc.g, gc.g, gc.g, 0.25, rp, ci, vals);
            int n = (int)rp.size() - 1, nnz = (int)vals.size();
            int *d_rp, *d_ci; T *d_v;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
            CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));
            T alpha = T(1.0), beta = T(0.0);

            auto run_gram = [&](int64_t& out_nnzg) {
                int *d_trp, *d_tci; T *d_tv;
                CHECK_CUDA(cudaMalloc(&d_trp, sizeof(int) * (n + 1)));
                CHECK_CUDA(cudaMalloc(&d_tci, sizeof(int) * nnz));
                CHECK_CUDA(cudaMalloc(&d_tv, sizeof(T) * nnz));
                size_t tbsz = 0;
                CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(sp, n, n, nnz, d_v, d_rp, d_ci, d_tv, d_trp, d_tci,
                    cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &tbsz));
                void* d_tbuf = nullptr;
                if (tbsz) CHECK_CUDA(cudaMalloc(&d_tbuf, tbsz));
                CHECK_CUSPARSE(cusparseCsr2cscEx2(sp, n, n, nnz, d_v, d_rp, d_ci, d_tv, d_trp, d_tci,
                    cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, d_tbuf));

                cusparseSpMatDescr_t matA, matAT, matG;
                CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
                CHECK_CUSPARSE(cusparseCreateCsr(&matAT, n, n, nnz, d_trp, d_tci, d_tv,
                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
                CHECK_CUSPARSE(cusparseCreateCsr(&matG, n, n, 0, nullptr, nullptr, nullptr,
                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
                cusparseSpGEMMDescr_t gdesc;
                CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&gdesc));
                size_t b1 = 0, b2 = 0;
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matAT, matA, &beta, matG, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, nullptr));
                void* p1 = nullptr; if (b1) CHECK_CUDA(cudaMalloc(&p1, b1));
                CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matAT, matA, &beta, matG, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b1, p1));
                CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matAT, matA, &beta, matG, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, nullptr));
                void* p2 = nullptr; if (b2) CHECK_CUDA(cudaMalloc(&p2, b2));
                CHECK_CUSPARSE(cusparseSpGEMM_compute(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matAT, matA, &beta, matG, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc, &b2, p2));
                int64_t gr, gc2, gnnz;
                CHECK_CUSPARSE(cusparseSpMatGetSize(matG, &gr, &gc2, &gnnz));
                out_nnzg = gnnz;
                int *grp, *gci; T *gv;
                CHECK_CUDA(cudaMalloc(&grp, sizeof(int) * (n + 1)));
                CHECK_CUDA(cudaMalloc(&gci, sizeof(int) * gnnz));
                CHECK_CUDA(cudaMalloc(&gv, sizeof(T) * gnnz));
                CHECK_CUSPARSE(cusparseCsrSetPointers(matG, grp, gci, gv));
                CHECK_CUSPARSE(cusparseSpGEMM_copy(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matAT, matA, &beta, matG, cuda_dtype<T>(), CUSPARSE_SPGEMM_DEFAULT, gdesc));
                CHECK_CUDA(cudaDeviceSynchronize());
                cudaFree(grp); cudaFree(gci); cudaFree(gv);
                if (p1) cudaFree(p1); if (p2) cudaFree(p2);
                cusparseSpGEMM_destroyDescr(gdesc);
                cusparseDestroySpMat(matA); cusparseDestroySpMat(matAT); cusparseDestroySpMat(matG);
                if (d_tbuf) cudaFree(d_tbuf);
                cudaFree(d_trp); cudaFree(d_tci); cudaFree(d_tv);
            };
            int64_t nnzg = 0;
            run_gram(nnzg);
            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                auto t0 = clock::now();
                run_gram(nnzg);
                times.push_back(elapsed_s(t0));
            }
            printf("  csr_gram   %s (n=%6d, nnz_a=%7d, nnz_g=%7lld): %7.3f ms\n",
                   gc.label, n, nnz, (long long)nnzg, median(times) * 1e3);
            cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
        }
    }

    // ------------------------------------------------------------------------
    // [16] Batched TRSM & ILU(0) Factorization (cuBLAS + cuSPARSE)
    // ------------------------------------------------------------------------
    if (should_run(16)) {
        printf("\n[16] Batched TRSM (cublas*trsmBatched) & ILU(0) (cusparse*csrilu02)\n");
        for (auto [batch, n] : std::vector<std::pair<int,int>>{{65536, 6}, {32768, 9}, {4096, 32}}) {
            size_t stride = (size_t)n * n;
            size_t total = (size_t)batch * stride;
            auto a_h = make_batched_spd<T>(batch, n);
            auto b_h = make_batched_rect<T>(batch, n, n, 2002);
            T *d_a, *d_bs, *d_b;
            CHECK_CUDA(cudaMalloc(&d_a, sizeof(T) * total));
            CHECK_CUDA(cudaMalloc(&d_bs, sizeof(T) * total));
            CHECK_CUDA(cudaMalloc(&d_b, sizeof(T) * total));
            CHECK_CUDA(cudaMemcpy(d_a, a_h.data(), sizeof(T) * total, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bs, b_h.data(), sizeof(T) * total, cudaMemcpyHostToDevice));
            std::vector<T*> a_ptrs_h(batch), b_ptrs_h(batch);
            for (int b = 0; b < batch; ++b) {
                a_ptrs_h[b] = d_a + (size_t)b * stride;
                b_ptrs_h[b] = d_b + (size_t)b * stride;
            }
            T **d_a_ptrs, **d_b_ptrs;
            int* d_binfo;
            CHECK_CUDA(cudaMalloc(&d_a_ptrs, sizeof(T*) * batch));
            CHECK_CUDA(cudaMalloc(&d_b_ptrs, sizeof(T*) * batch));
            CHECK_CUDA(cudaMalloc(&d_binfo, sizeof(int) * batch));
            CHECK_CUDA(cudaMemcpy(d_a_ptrs, a_ptrs_h.data(), sizeof(T*) * batch, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b_ptrs, b_ptrs_h.data(), sizeof(T*) * batch, cudaMemcpyHostToDevice));
            CHECK_CUSOLVER(call_potrf_batched(sol, n, d_a_ptrs, d_binfo, batch));
            CHECK_CUDA(cudaMemcpy(d_b, d_bs, sizeof(T) * total, cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> t_tr;
            for (int it = 0; it < 7; ++it) {
                CHECK_CUDA(cudaMemcpy(d_b, d_bs, sizeof(T) * total, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUBLAS(call_trsm_batched(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_tr.push_back(elapsed_s(t0));
            }
            double st = median(t_tr);
            printf("  batched %5d x %2dx%-2d: trsm=%6.3f ms (%6.1f GF/s)\n",
                   batch, n, n, st * 1e3, (double(batch) * n * n * n) / st / 1e9);
            cudaFree(d_binfo); cudaFree(d_a_ptrs); cudaFree(d_b_ptrs);
            cudaFree(d_a); cudaFree(d_bs); cudaFree(d_b);
        }

        // csrilu02 on 2D conv-diff 400^2 (n=160K)
        {
            int g = 400, n = g * g;
            std::vector<int> rp, ci; std::vector<T> vals;
            build_convdiff_2d(g, 1e-2, 0.25, rp, ci, vals);
            int nnz = (int)vals.size();
            int *d_rp, *d_ci; T *d_vs, *d_v;
            CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
            CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
            CHECK_CUDA(cudaMalloc(&d_vs, sizeof(T) * nnz));
            CHECK_CUDA(cudaMalloc(&d_v, sizeof(T) * nnz));
            CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vs, vals.data(), sizeof(T) * nnz, cudaMemcpyHostToDevice));

            cusparseMatDescr_t m_ilu;
            CHECK_CUSPARSE(cusparseCreateMatDescr(&m_ilu));
            CHECK_CUSPARSE(cusparseSetMatType(m_ilu, CUSPARSE_MATRIX_TYPE_GENERAL));
            CHECK_CUSPARSE(cusparseSetMatIndexBase(m_ilu, CUSPARSE_INDEX_BASE_ZERO));

            csrilu02Info_t info;
            CHECK_CUSPARSE(cusparseCreateCsrilu02Info(&info));
            int bsz = 0;
            CHECK_CUSPARSE(call_csrilu02_buf(sp, n, nnz, m_ilu, d_v, d_rp, d_ci, info, &bsz));
            void* d_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_buf, std::max(bsz, 1)));
            CHECK_CUDA(cudaMemcpy(d_v, d_vs, sizeof(T) * nnz, cudaMemcpyDeviceToDevice));
            CHECK_CUSPARSE(call_csrilu02_an(sp, n, nnz, m_ilu, d_v, d_rp, d_ci, info, d_buf));
            CHECK_CUSPARSE(call_csrilu02_fac(sp, n, nnz, m_ilu, d_v, d_rp, d_ci, info, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> t_fac;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaMemcpy(d_v, d_vs, sizeof(T) * nnz, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = clock::now();
                CHECK_CUSPARSE(call_csrilu02_fac(sp, n, nnz, m_ilu, d_v, d_rp, d_ci, info, d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                t_fac.push_back(elapsed_s(t0));
            }
            printf("  csrilu02 400^2 (n=%6d, nnz=%7d): fac=%5.2f ms\n", n, nnz, median(t_fac) * 1e3);
            cusparseDestroyCsrilu02Info(info);
            cusparseDestroyMatDescr(m_ilu);
            cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vs); cudaFree(d_v);
        }
    }

    cusparseDestroyMatDescr(descr);
    cudaFree(d_info);
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %.1f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    cublasHandle_t blas; cusparseHandle_t sp; cusolverDnHandle_t sol; cudssHandle_t dss;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));
    CHECK_CUDSS(cudssCreate(&dss));

    run_suite<double>(blas, sp, sol, dss);
    run_suite<float>(blas, sp, sol, dss);

    cudssDestroy(dss);
    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    cublasDestroy(blas);
    return 0;
}
