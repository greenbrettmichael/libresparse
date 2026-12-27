// Native NVIDIA cuBLAS + cuSPARSE + cuDSS reference benchmark matching
// benches/bsr_and_amg.rs on identical workloads:
// 1. BSR Algebra & Preconditioners (b = 3, 4):
//    - cusparse{D,S}bsrmm (256x256, nrhs = 8, 32)
//    - cusparse{D,S}bsrsv2_solve (256x256, Lower NonUnit)
//    - cusparse{D,S}bsric02 refactor + PCG (128x128)
//    - cusparse{D,S}bsrilu02 refactor + GMRES(30) (128x128)
//    - cuSPARSE CSR SpGEMM on expanded 128x128 BSR matrix
// 2. 2D & 3D Poisson Solvers (comparison vs libresparse AMG):
//    - cuSPARSE CSR IC(0)-PCG on 2D (256^2, 512^2, 768^2) and 3D (48^3, 64^3)
//    - cuDSS direct sparse Cholesky on 2D (256^2, 512^2, 768^2) and 3D (48^3, 64^3)
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/bsr_and_amg_cuda_baseline.cpp \
//     -lcudart -lcublas -lcusparse -lcudss \
//     -o target/bsr_and_amg_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/bsr_and_amg_cuda_baseline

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
#include <cusparse.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CHECK_CUBLAS(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUSPARSE(x) do { cusparseStatus_t e = (x); if (e != CUSPARSE_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSPARSE err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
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

// Typed cuBLAS / cuSPARSE wrappers
static cublasStatus_t call_dot(cublasHandle_t h, int n, const double* x, const double* y, double* r) {
    return cublasDdot(h, n, x, 1, y, 1, r);
}
static cublasStatus_t call_dot(cublasHandle_t h, int n, const float* x, const float* y, float* r) {
    return cublasSdot(h, n, x, 1, y, 1, r);
}
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const double* x, double* r) {
    return cublasDnrm2(h, n, x, 1, r);
}
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const float* x, float* r) {
    return cublasSnrm2(h, n, x, 1, r);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, double a, const double* x, double* y) {
    return cublasDaxpy(h, n, &a, x, 1, y, 1);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, float a, const float* x, float* y) {
    return cublasSaxpy(h, n, &a, x, 1, y, 1);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, double a, double* x) {
    return cublasDscal(h, n, &a, x, 1);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, float a, float* x) {
    return cublasSscal(h, n, &a, x, 1);
}
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                double a, const double* A, int lda, const double* x, double b, double* y) {
    return cublasDgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                float a, const float* A, int lda, const float* x, float b, float* y) {
    return cublasSgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}

// BSR cuSPARSE wrappers
static cusparseStatus_t call_bsrmv(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                   int mb, int nb, int nnzb, double alpha, cusparseMatDescr_t d,
                                   const double* val, const int* rp, const int* ci, int b,
                                   const double* x, double beta, double* y) {
    return cusparseDbsrmv(h, dir, op, mb, nb, nnzb, &alpha, d, val, rp, ci, b, x, &beta, y);
}
static cusparseStatus_t call_bsrmv(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                   int mb, int nb, int nnzb, float alpha, cusparseMatDescr_t d,
                                   const float* val, const int* rp, const int* ci, int b,
                                   const float* x, float beta, float* y) {
    return cusparseSbsrmv(h, dir, op, mb, nb, nnzb, &alpha, d, val, rp, ci, b, x, &beta, y);
}

static cusparseStatus_t call_bsrmm(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t opA,
                                   cusparseOperation_t opB, int mb, int n, int kb, int nnzb,
                                   double alpha, cusparseMatDescr_t d, const double* val,
                                   const int* rp, const int* ci, int b, const double* B, int ldb,
                                   double beta, double* C, int ldc) {
    return cusparseDbsrmm(h, dir, opA, opB, mb, n, kb, nnzb, &alpha, d, val, rp, ci, b, B, ldb, &beta, C, ldc);
}
static cusparseStatus_t call_bsrmm(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t opA,
                                   cusparseOperation_t opB, int mb, int n, int kb, int nnzb,
                                   float alpha, cusparseMatDescr_t d, const float* val,
                                   const int* rp, const int* ci, int b, const float* B, int ldb,
                                   float beta, float* C, int ldc) {
    return cusparseSbsrmm(h, dir, opA, opB, mb, n, kb, nnzb, &alpha, d, val, rp, ci, b, B, ldb, &beta, C, ldc);
}

static cusparseStatus_t call_bsrsv2_buf(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                        int mb, int nnzb, cusparseMatDescr_t d, double* val,
                                        const int* rp, const int* ci, int b, bsrsv2Info_t info, int* sz) {
    return cusparseDbsrsv2_bufferSize(h, dir, op, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsrsv2_buf(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                        int mb, int nnzb, cusparseMatDescr_t d, float* val,
                                        const int* rp, const int* ci, int b, bsrsv2Info_t info, int* sz) {
    return cusparseSbsrsv2_bufferSize(h, dir, op, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsrsv2_analysis(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                             int mb, int nnzb, cusparseMatDescr_t d, const double* val,
                                             const int* rp, const int* ci, int b, bsrsv2Info_t info,
                                             cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsrsv2_analysis(h, dir, op, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsrsv2_analysis(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                             int mb, int nnzb, cusparseMatDescr_t d, const float* val,
                                             const int* rp, const int* ci, int b, bsrsv2Info_t info,
                                             cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsrsv2_analysis(h, dir, op, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsrsv2_solve(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                          int mb, int nnzb, double alpha, cusparseMatDescr_t d,
                                          const double* val, const int* rp, const int* ci, int b,
                                          bsrsv2Info_t info, const double* f, double* x,
                                          cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsrsv2_solve(h, dir, op, mb, nnzb, &alpha, d, val, rp, ci, b, info, f, x, pol, buf);
}
static cusparseStatus_t call_bsrsv2_solve(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t op,
                                          int mb, int nnzb, float alpha, cusparseMatDescr_t d,
                                          const float* val, const int* rp, const int* ci, int b,
                                          bsrsv2Info_t info, const float* f, float* x,
                                          cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsrsv2_solve(h, dir, op, mb, nnzb, &alpha, d, val, rp, ci, b, info, f, x, pol, buf);
}

static cusparseStatus_t call_bsric02_buf(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                         cusparseMatDescr_t d, double* val, const int* rp, const int* ci,
                                         int b, bsric02Info_t info, int* sz) {
    return cusparseDbsric02_bufferSize(h, dir, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsric02_buf(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                         cusparseMatDescr_t d, float* val, const int* rp, const int* ci,
                                         int b, bsric02Info_t info, int* sz) {
    return cusparseSbsric02_bufferSize(h, dir, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsric02_analysis(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                              cusparseMatDescr_t d, const double* val, const int* rp,
                                              const int* ci, int b, bsric02Info_t info,
                                              cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsric02_analysis(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsric02_analysis(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                              cusparseMatDescr_t d, const float* val, const int* rp,
                                              const int* ci, int b, bsric02Info_t info,
                                              cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsric02_analysis(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsric02(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                     cusparseMatDescr_t d, double* val, const int* rp, const int* ci,
                                     int b, bsric02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsric02(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsric02(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                     cusparseMatDescr_t d, float* val, const int* rp, const int* ci,
                                     int b, bsric02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsric02(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}

static cusparseStatus_t call_bsrilu02_buf(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                          cusparseMatDescr_t d, double* val, const int* rp, const int* ci,
                                          int b, bsrilu02Info_t info, int* sz) {
    return cusparseDbsrilu02_bufferSize(h, dir, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsrilu02_buf(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                          cusparseMatDescr_t d, float* val, const int* rp, const int* ci,
                                          int b, bsrilu02Info_t info, int* sz) {
    return cusparseSbsrilu02_bufferSize(h, dir, mb, nnzb, d, val, rp, ci, b, info, sz);
}
static cusparseStatus_t call_bsrilu02_analysis(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                               cusparseMatDescr_t d, double* val, const int* rp,
                                               const int* ci, int b, bsrilu02Info_t info,
                                               cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsrilu02_analysis(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsrilu02_analysis(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                               cusparseMatDescr_t d, float* val, const int* rp,
                                               const int* ci, int b, bsrilu02Info_t info,
                                               cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsrilu02_analysis(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsrilu02(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                      cusparseMatDescr_t d, double* val, const int* rp, const int* ci,
                                      int b, bsrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDbsrilu02(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}
static cusparseStatus_t call_bsrilu02(cusparseHandle_t h, cusparseDirection_t dir, int mb, int nnzb,
                                      cusparseMatDescr_t d, float* val, const int* rp, const int* ci,
                                      int b, bsrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseSbsrilu02(h, dir, mb, nnzb, d, val, rp, ci, b, info, pol, buf);
}

// CSR IC(0) wrappers
static cusparseStatus_t call_csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         double* val, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseDcsric02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
static cusparseStatus_t call_csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         float* val, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseScsric02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
static cusparseStatus_t call_csric02_analysis(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                              const double* val, const int* rp, const int* ci,
                                              csric02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsric02_analysis(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csric02_analysis(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                              const float* val, const int* rp, const int* ci,
                                              csric02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsric02_analysis(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csric02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                     double* val, const int* rp, const int* ci, csric02Info_t info,
                                     cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsric02(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csric02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                     float* val, const int* rp, const int* ci, csric02Info_t info,
                                     cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsric02(h, n, nnz, d, val, rp, ci, info, pol, buf);
}

template <typename T>
struct HostBsr {
    int mb, b, nnzb;
    std::vector<int> rp, ci;
    std::vector<T> vals;
};

template <typename T>
HostBsr<T> build_block_2d_spd(int g, int b) {
    HostBsr<T> m;
    m.mb = g * g;
    m.b = b;
    int b2 = b * b;
    std::vector<T> k_off(b2), k_diag(b2);
    for (int r = 0; r < b; ++r) {
        for (int c = 0; c < b; ++c) {
            k_off[r * b + c] = (r == c) ? T(-1.0) : T(-0.15 / double(b));
            k_diag[r * b + c] = (r == c) ? T(4.6 + 0.2 * r) : T(0.25 / double(b));
        }
    }
    m.rp.reserve(m.mb + 1);
    m.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { m.ci.push_back(u - g); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            if (x > 0) { m.ci.push_back(u - 1); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            m.ci.push_back(u); m.vals.insert(m.vals.end(), k_diag.begin(), k_diag.end());
            if (x + 1 < g) { m.ci.push_back(u + 1); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            if (y + 1 < g) { m.ci.push_back(u + g); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            m.rp.push_back((int)m.ci.size());
        }
    }
    m.nnzb = (int)m.ci.size();
    return m;
}

template <typename T>
HostBsr<T> build_block_2d_lower(int g, int b) {
    HostBsr<T> m;
    m.mb = g * g;
    m.b = b;
    int b2 = b * b;
    std::vector<T> k_off(b2), k_diag(b2, T(0));
    for (int r = 0; r < b; ++r) {
        for (int c = 0; c < b; ++c) {
            k_off[r * b + c] = (r == c) ? T(-0.35) : T(-0.05 / double(b));
            if (r == c) k_diag[r * b + c] = T(2.2 + 0.1 * r);
            else if (c < r) k_diag[r * b + c] = T(0.1 / double(b));
        }
    }
    m.rp.reserve(m.mb + 1);
    m.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { m.ci.push_back(u - g); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            if (x > 0) { m.ci.push_back(u - 1); m.vals.insert(m.vals.end(), k_off.begin(), k_off.end()); }
            m.ci.push_back(u); m.vals.insert(m.vals.end(), k_diag.begin(), k_diag.end());
            m.rp.push_back((int)m.ci.size());
        }
    }
    m.nnzb = (int)m.ci.size();
    return m;
}

template <typename T>
HostBsr<T> build_block_2d_nonsym(int g, int b, double conv) {
    HostBsr<T> m;
    m.mb = g * g;
    m.b = b;
    int b2 = b * b;
    auto make_blk = [&](double w, bool is_diag) {
        std::vector<T> blk(b2);
        for (int r = 0; r < b; ++r)
            for (int c = 0; c < b; ++c) {
                double v = (r == c) ? w : (is_diag ? (r < c ? 0.35 : -0.15) : (r < c ? -0.08 : 0.05));
                blk[r * b + c] = T(v);
            }
        return blk;
    };
    auto k_s = make_blk(-1.0 - conv, false);
    auto k_w = make_blk(-1.0 - 0.5 * conv, false);
    auto k_d = make_blk(4.5 + 1.5 * conv, true);
    auto k_e = make_blk(-1.0 + 0.5 * conv, false);
    auto k_n = make_blk(-1.0 + conv, false);

    m.rp.reserve(m.mb + 1);
    m.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { m.ci.push_back(u - g); m.vals.insert(m.vals.end(), k_s.begin(), k_s.end()); }
            if (x > 0) { m.ci.push_back(u - 1); m.vals.insert(m.vals.end(), k_w.begin(), k_w.end()); }
            m.ci.push_back(u); m.vals.insert(m.vals.end(), k_d.begin(), k_d.end());
            if (x + 1 < g) { m.ci.push_back(u + 1); m.vals.insert(m.vals.end(), k_e.begin(), k_e.end()); }
            if (y + 1 < g) { m.ci.push_back(u + g); m.vals.insert(m.vals.end(), k_n.begin(), k_n.end()); }
            m.rp.push_back((int)m.ci.size());
        }
    }
    m.nnzb = (int)m.ci.size();
    return m;
}

template <typename T>
struct HostCsr {
    int n, nnz;
    std::vector<int> rp, ci;
    std::vector<T> vals;
};

template <typename T>
HostCsr<T> build_poisson_2d(int g) {
    HostCsr<T> m;
    m.n = g * g;
    m.rp.reserve(m.n + 1);
    m.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { m.ci.push_back(u - g); m.vals.push_back(T(-1.0)); }
            if (x > 0) { m.ci.push_back(u - 1); m.vals.push_back(T(-1.0)); }
            m.ci.push_back(u); m.vals.push_back(T(4.0));
            if (x + 1 < g) { m.ci.push_back(u + 1); m.vals.push_back(T(-1.0)); }
            if (y + 1 < g) { m.ci.push_back(u + g); m.vals.push_back(T(-1.0)); }
            m.rp.push_back((int)m.ci.size());
        }
    }
    m.nnz = (int)m.ci.size();
    return m;
}

template <typename T>
HostCsr<T> build_poisson_3d(int g) {
    HostCsr<T> m;
    m.n = g * g * g;
    int g2 = g * g;
    m.rp.reserve(m.n + 1);
    m.rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = z * g2 + y * g + x;
                if (z > 0) { m.ci.push_back(u - g2); m.vals.push_back(T(-1.0)); }
                if (y > 0) { m.ci.push_back(u - g); m.vals.push_back(T(-1.0)); }
                if (x > 0) { m.ci.push_back(u - 1); m.vals.push_back(T(-1.0)); }
                m.ci.push_back(u); m.vals.push_back(T(6.0));
                if (x + 1 < g) { m.ci.push_back(u + 1); m.vals.push_back(T(-1.0)); }
                if (y + 1 < g) { m.ci.push_back(u + g); m.vals.push_back(T(-1.0)); }
                if (z + 1 < g) { m.ci.push_back(u + g2); m.vals.push_back(T(-1.0)); }
                m.rp.push_back((int)m.ci.size());
            }
        }
    }
    m.nnz = (int)m.ci.size();
    return m;
}

template <typename T>
void bench_bsr_native(cublasHandle_t cublas, cusparseHandle_t cusparse) {
    printf("\n--- [1] Native cuSPARSE BSR Algebra & Preconditioners (%s) ---\n", type_name<T>());
    const double tol = (sizeof(T) == 8) ? 1e-8 : 1e-4;
    cusparseMatDescr_t descr_gen, descr_l, descr_lu, descr_u;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_gen));
    CHECK_CUSPARSE(cusparseSetMatType(descr_gen, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_gen, CUSPARSE_INDEX_BASE_ZERO));

    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_l));
    CHECK_CUSPARSE(cusparseSetMatType(descr_l, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_l, CUSPARSE_INDEX_BASE_ZERO));
    CHECK_CUSPARSE(cusparseSetMatFillMode(descr_l, CUSPARSE_FILL_MODE_LOWER));
    CHECK_CUSPARSE(cusparseSetMatDiagType(descr_l, CUSPARSE_DIAG_TYPE_NON_UNIT));

    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_lu));
    CHECK_CUSPARSE(cusparseSetMatType(descr_lu, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_lu, CUSPARSE_INDEX_BASE_ZERO));
    CHECK_CUSPARSE(cusparseSetMatFillMode(descr_lu, CUSPARSE_FILL_MODE_LOWER));
    CHECK_CUSPARSE(cusparseSetMatDiagType(descr_lu, CUSPARSE_DIAG_TYPE_UNIT));

    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_u));
    CHECK_CUSPARSE(cusparseSetMatType(descr_u, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_u, CUSPARSE_INDEX_BASE_ZERO));
    CHECK_CUSPARSE(cusparseSetMatFillMode(descr_u, CUSPARSE_FILL_MODE_UPPER));
    CHECK_CUSPARSE(cusparseSetMatDiagType(descr_u, CUSPARSE_DIAG_TYPE_NON_UNIT));

    for (int b_sz : {3, 4}) {
        // 1a. bsrmm on 256x256
        auto h256 = build_block_2d_spd<T>(256, b_sz);
        int n256 = h256.mb * b_sz;
        int nnz256 = h256.nnzb * b_sz * b_sz;
        int *d_rp, *d_ci;
        T *d_val;
        CHECK_CUDA(cudaMalloc(&d_rp, (h256.mb + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, h256.nnzb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, h256.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, h256.rp.data(), (h256.mb + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, h256.ci.data(), h256.nnzb * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, h256.vals.data(), h256.vals.size() * sizeof(T), cudaMemcpyHostToDevice));

        for (int nrhs : {8, 32}) {
            std::vector<T> hB(size_t(n256) * nrhs);
            for (size_t i = 0; i < hB.size(); ++i) hB[i] = T(det_val(10 + i));
            T *dB, *dC;
            CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&dC, hB.size() * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(T), cudaMemcpyHostToDevice));
            for (int w = 0; w < 3; ++w)
                CHECK_CUSPARSE(call_bsrmm(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, h256.mb, nrhs, h256.mb, h256.nnzb,
                    T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, dB, n256, T(0.0), dC, n256));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 9; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUSPARSE(call_bsrmm(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, h256.mb, nrhs, h256.mb, h256.nnzb,
                    T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, dB, n256, T(0.0), dC, n256));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            double ms = median(times) * 1e3;
            double gflops = (2.0 * double(nnz256) * double(nrhs)) / (ms * 1e6);
            printf("  cusparse_bsrmm   b=%d 256x256 nrhs=%-2d (n=%-6d nnz=%-7d): %7.3f ms  (%6.1f GFLOP/s)\n",
                   b_sz, nrhs, n256, nnz256, ms, gflops);
            CHECK_CUDA(cudaFree(dB));
            CHECK_CUDA(cudaFree(dC));
        }
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));

        // 1b. bsrsv2 on 256x256 Lower NonUnit
        auto hl256 = build_block_2d_lower<T>(256, b_sz);
        CHECK_CUDA(cudaMalloc(&d_rp, (hl256.mb + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, hl256.nnzb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, hl256.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, hl256.rp.data(), (hl256.mb + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, hl256.ci.data(), hl256.nnzb * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, hl256.vals.data(), hl256.vals.size() * sizeof(T), cudaMemcpyHostToDevice));
        bsrsv2Info_t sv_info;
        CHECK_CUSPARSE(cusparseCreateBsrsv2Info(&sv_info));
        int sv_buf_sz = 0;
        CHECK_CUSPARSE(call_bsrsv2_buf(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
            hl256.mb, hl256.nnzb, descr_l, d_val, d_rp, d_ci, b_sz, sv_info, &sv_buf_sz));
        void* sv_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&sv_buf, std::max(sv_buf_sz, 16)));
        CHECK_CUSPARSE(call_bsrsv2_analysis(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
            hl256.mb, hl256.nnzb, descr_l, d_val, d_rp, d_ci, b_sz, sv_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, sv_buf));
        T *d_rhs, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rhs, n256 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n256 * sizeof(T)));
        std::vector<T> h_rhs(n256);
        for (int i = 0; i < n256; ++i) h_rhs[i] = T(det_val(50 + i));
        CHECK_CUDA(cudaMemcpy(d_rhs, h_rhs.data(), n256 * sizeof(T), cudaMemcpyHostToDevice));
        for (int w = 0; w < 3; ++w)
            CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                hl256.mb, hl256.nnzb, T(1.0), descr_l, d_val, d_rp, d_ci, b_sz, sv_info, d_rhs, d_x,
                CUSPARSE_SOLVE_POLICY_USE_LEVEL, sv_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> sv_times;
        for (int it = 0; it < 9; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                hl256.mb, hl256.nnzb, T(1.0), descr_l, d_val, d_rp, d_ci, b_sz, sv_info, d_rhs, d_x,
                CUSPARSE_SOLVE_POLICY_USE_LEVEL, sv_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            sv_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("  cusparse_bsrsv2  b=%d 256x256 Lower NonUnit            : %7.3f ms\n", b_sz, median(sv_times) * 1e3);
        CHECK_CUSPARSE(cusparseDestroyBsrsv2Info(sv_info));
        CHECK_CUDA(cudaFree(sv_buf)); CHECK_CUDA(cudaFree(d_rhs)); CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));

        // 1c. bsric02 refactor + PCG on 128x128
        auto h128 = build_block_2d_spd<T>(128, b_sz);
        int n128 = h128.mb * b_sz;
        T *d_ic_val;
        CHECK_CUDA(cudaMalloc(&d_rp, (h128.mb + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, h128.nnzb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, h128.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ic_val, h128.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, h128.rp.data(), (h128.mb + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, h128.ci.data(), h128.nnzb * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, h128.vals.data(), h128.vals.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, h128.vals.size() * sizeof(T), cudaMemcpyDeviceToDevice));

        bsric02Info_t ic_info;
        bsrsv2Info_t l_info, lt_info;
        CHECK_CUSPARSE(cusparseCreateBsric02Info(&ic_info));
        CHECK_CUSPARSE(cusparseCreateBsrsv2Info(&l_info));
        CHECK_CUSPARSE(cusparseCreateBsrsv2Info(&lt_info));
        int sz1 = 0, sz2 = 0, sz3 = 0;
        CHECK_CUSPARSE(call_bsric02_buf(cusparse, CUSPARSE_DIRECTION_ROW, h128.mb, h128.nnzb, descr_gen, d_ic_val, d_rp, d_ci, b_sz, ic_info, &sz1));
        CHECK_CUSPARSE(call_bsrsv2_buf(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, h128.mb, h128.nnzb, descr_l, d_ic_val, d_rp, d_ci, b_sz, l_info, &sz2));
        CHECK_CUSPARSE(call_bsrsv2_buf(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_TRANSPOSE, h128.mb, h128.nnzb, descr_l, d_ic_val, d_rp, d_ci, b_sz, lt_info, &sz3));
        void* pbuf = nullptr;
        CHECK_CUDA(cudaMalloc(&pbuf, std::max({sz1, sz2, sz3, 16})));
        CHECK_CUSPARSE(call_bsric02_analysis(cusparse, CUSPARSE_DIRECTION_ROW, h128.mb, h128.nnzb, descr_gen, d_ic_val, d_rp, d_ci, b_sz, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUSPARSE(call_bsrsv2_analysis(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, h128.mb, h128.nnzb, descr_l, d_ic_val, d_rp, d_ci, b_sz, l_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUSPARSE(call_bsrsv2_analysis(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_TRANSPOSE, h128.mb, h128.nnzb, descr_l, d_ic_val, d_rp, d_ci, b_sz, lt_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));

        // Warmup + measure bsric02 refactor
        CHECK_CUSPARSE(call_bsric02(cusparse, CUSPARSE_DIRECTION_ROW, h128.mb, h128.nnzb, descr_gen, d_ic_val, d_rp, d_ci, b_sz, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ic_ref_times;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, h128.vals.size() * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSPARSE(call_bsric02(cusparse, CUSPARSE_DIRECTION_ROW, h128.mb, h128.nnzb, descr_gen, d_ic_val, d_rp, d_ci, b_sz, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
            CHECK_CUDA(cudaDeviceSynchronize());
            ic_ref_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }

        // BSR-IC(0) PCG solve
        T *d_xt, *d_b, *d_r, *d_z, *d_p, *d_ap, *d_tmp;
        CHECK_CUDA(cudaMalloc(&d_xt, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_r, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_z, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_p, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ap, n128 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, n128 * sizeof(T)));
        std::vector<T> h_xt(n128);
        for (int i = 0; i < n128; ++i) h_xt[i] = T(det_val(100 + i));
        CHECK_CUDA(cudaMemcpy(d_xt, h_xt.data(), n128 * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSPARSE(call_bsrmv(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
            h128.mb, h128.mb, h128.nnzb, T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, d_xt, T(0.0), d_b));

        auto run_bsr_pcg = [&]() -> int {
            CHECK_CUDA(cudaMemset(d_x, 0, n128 * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_r, d_b, n128 * sizeof(T), cudaMemcpyDeviceToDevice));
            T bnrm = 0;
            CHECK_CUBLAS(call_nrm2(cublas, n128, d_b, &bnrm));
            CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                h128.mb, h128.nnzb, T(1.0), descr_l, d_ic_val, d_rp, d_ci, b_sz, l_info, d_r, d_tmp, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
            CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_TRANSPOSE,
                h128.mb, h128.nnzb, T(1.0), descr_l, d_ic_val, d_rp, d_ci, b_sz, lt_info, d_tmp, d_z, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
            CHECK_CUDA(cudaMemcpy(d_p, d_z, n128 * sizeof(T), cudaMemcpyDeviceToDevice));
            T rz = 0;
            CHECK_CUBLAS(call_dot(cublas, n128, d_r, d_z, &rz));
            int iter = 0;
            for (; iter < 500; ++iter) {
                CHECK_CUSPARSE(call_bsrmv(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    h128.mb, h128.mb, h128.nnzb, T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, d_p, T(0.0), d_ap));
                T pap = 0;
                CHECK_CUBLAS(call_dot(cublas, n128, d_p, d_ap, &pap));
                T alpha = rz / pap;
                CHECK_CUBLAS(call_axpy(cublas, n128, alpha, d_p, d_x));
                CHECK_CUBLAS(call_axpy(cublas, n128, -alpha, d_ap, d_r));
                if ((iter + 1) % 5 == 0) {
                    T rn = 0;
                    CHECK_CUBLAS(call_nrm2(cublas, n128, d_r, &rn));
                    if (double(rn) <= tol * double(bnrm)) return iter + 1;
                }
                CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    h128.mb, h128.nnzb, T(1.0), descr_l, d_ic_val, d_rp, d_ci, b_sz, l_info, d_r, d_tmp, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_TRANSPOSE,
                    h128.mb, h128.nnzb, T(1.0), descr_l, d_ic_val, d_rp, d_ci, b_sz, lt_info, d_tmp, d_z, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                T rz_new = 0;
                CHECK_CUBLAS(call_dot(cublas, n128, d_r, d_z, &rz_new));
                T beta = rz_new / rz;
                CHECK_CUBLAS(call_scal(cublas, n128, beta, d_p));
                CHECK_CUBLAS(call_axpy(cublas, n128, T(1.0), d_z, d_p));
                rz = rz_new;
            }
            return iter;
        };
        run_bsr_pcg();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> pcg_times;
        int pcg_iters = 0;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            pcg_iters = run_bsr_pcg();
            CHECK_CUDA(cudaDeviceSynchronize());
            pcg_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("  cusparse_bsric02 b=%d 128x128 (n=%-5d): refactor=%7.3f ms | PCG=%7.3f ms (%d iters)\n",
               b_sz, n128, median(ic_ref_times) * 1e3, median(pcg_times) * 1e3, pcg_iters);

        CHECK_CUSPARSE(cusparseDestroyBsric02Info(ic_info));
        CHECK_CUSPARSE(cusparseDestroyBsrsv2Info(l_info));
        CHECK_CUSPARSE(cusparseDestroyBsrsv2Info(lt_info));
        CHECK_CUDA(cudaFree(pbuf)); CHECK_CUDA(cudaFree(d_ic_val));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));

        // 1d. bsrilu02 refactor + GMRES(30) on 128x128 non-symmetric
        auto hns = build_block_2d_nonsym<T>(128, b_sz, 0.35);
        T* d_ilu_val;
        CHECK_CUDA(cudaMalloc(&d_rp, (hns.mb + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, hns.nnzb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, hns.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ilu_val, hns.vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, hns.rp.data(), (hns.mb + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, hns.ci.data(), hns.nnzb * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, hns.vals.data(), hns.vals.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ilu_val, d_val, hns.vals.size() * sizeof(T), cudaMemcpyDeviceToDevice));

        bsrilu02Info_t ilu_info;
        bsrsv2Info_t il_info, iu_info;
        CHECK_CUSPARSE(cusparseCreateBsrilu02Info(&ilu_info));
        CHECK_CUSPARSE(cusparseCreateBsrsv2Info(&il_info));
        CHECK_CUSPARSE(cusparseCreateBsrsv2Info(&iu_info));
        CHECK_CUSPARSE(call_bsrilu02_buf(cusparse, CUSPARSE_DIRECTION_ROW, hns.mb, hns.nnzb, descr_gen, d_ilu_val, d_rp, d_ci, b_sz, ilu_info, &sz1));
        CHECK_CUSPARSE(call_bsrsv2_buf(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, hns.mb, hns.nnzb, descr_lu, d_ilu_val, d_rp, d_ci, b_sz, il_info, &sz2));
        CHECK_CUSPARSE(call_bsrsv2_buf(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, hns.mb, hns.nnzb, descr_u, d_ilu_val, d_rp, d_ci, b_sz, iu_info, &sz3));
        CHECK_CUDA(cudaMalloc(&pbuf, std::max({sz1, sz2, sz3, 16})));
        CHECK_CUSPARSE(call_bsrilu02_analysis(cusparse, CUSPARSE_DIRECTION_ROW, hns.mb, hns.nnzb, descr_gen, d_ilu_val, d_rp, d_ci, b_sz, ilu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUSPARSE(call_bsrsv2_analysis(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, hns.mb, hns.nnzb, descr_lu, d_ilu_val, d_rp, d_ci, b_sz, il_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUSPARSE(call_bsrsv2_analysis(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, hns.mb, hns.nnzb, descr_u, d_ilu_val, d_rp, d_ci, b_sz, iu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));

        CHECK_CUSPARSE(call_bsrilu02(cusparse, CUSPARSE_DIRECTION_ROW, hns.mb, hns.nnzb, descr_gen, d_ilu_val, d_rp, d_ci, b_sz, ilu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ilu_ref_times;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaMemcpy(d_ilu_val, d_val, hns.vals.size() * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSPARSE(call_bsrilu02(cusparse, CUSPARSE_DIRECTION_ROW, hns.mb, hns.nnzb, descr_gen, d_ilu_val, d_rp, d_ci, b_sz, ilu_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
            CHECK_CUDA(cudaDeviceSynchronize());
            ilu_ref_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }

        CHECK_CUSPARSE(call_bsrmv(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
            hns.mb, hns.mb, hns.nnzb, T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, d_xt, T(0.0), d_b));
        const int m_rst = 30;
        T *d_V, *d_hvec;
        CHECK_CUDA(cudaMalloc(&d_V, size_t(n128) * (m_rst + 1) * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_hvec, (m_rst + 1) * sizeof(T)));

        auto run_bsr_gmres = [&]() -> int {
            CHECK_CUDA(cudaMemset(d_x, 0, n128 * sizeof(T)));
            T bnrm = 0;
            CHECK_CUBLAS(call_nrm2(cublas, n128, d_b, &bnrm));
            int total = 0;
            while (total < 300) {
                CHECK_CUDA(cudaMemcpy(d_r, d_b, n128 * sizeof(T), cudaMemcpyDeviceToDevice));
                if (total > 0) {
                    CHECK_CUSPARSE(call_bsrmv(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        hns.mb, hns.mb, hns.nnzb, T(-1.0), descr_gen, d_val, d_rp, d_ci, b_sz, d_x, T(1.0), d_r));
                }
                T beta = 0;
                CHECK_CUBLAS(call_nrm2(cublas, n128, d_r, &beta));
                if (double(beta) <= tol * double(bnrm)) return total;
                CHECK_CUDA(cudaMemcpy(d_V, d_r, n128 * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUBLAS(call_scal(cublas, n128, T(1.0) / beta, d_V));
                std::vector<double> H((m_rst + 1) * m_rst, 0.0), cs(m_rst), sn(m_rst), g(m_rst + 1, 0.0);
                g[0] = double(beta);
                int k_done = 0;
                for (int j = 0; j < m_rst && total < 300; ++j) {
                    T* vj = d_V + size_t(j) * n128;
                    T* vnext = d_V + size_t(j + 1) * n128;
                    CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        hns.mb, hns.nnzb, T(1.0), descr_lu, d_ilu_val, d_rp, d_ci, b_sz, il_info, vj, d_tmp, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                    CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        hns.mb, hns.nnzb, T(1.0), descr_u, d_ilu_val, d_rp, d_ci, b_sz, iu_info, d_tmp, d_z, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                    CHECK_CUSPARSE(call_bsrmv(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        hns.mb, hns.mb, hns.nnzb, T(1.0), descr_gen, d_val, d_rp, d_ci, b_sz, d_z, T(0.0), vnext));
                    // CGS2 orthogonalization
                    std::vector<T> hloc(j + 1), hcor(j + 1);
                    CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_T, n128, j + 1, T(1.0), d_V, n128, vnext, T(0.0), d_hvec));
                    CHECK_CUDA(cudaMemcpy(hloc.data(), d_hvec, (j + 1) * sizeof(T), cudaMemcpyDeviceToHost));
                    CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n128, j + 1, T(-1.0), d_V, n128, d_hvec, T(1.0), vnext));
                    CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_T, n128, j + 1, T(1.0), d_V, n128, vnext, T(0.0), d_hvec));
                    CHECK_CUDA(cudaMemcpy(hcor.data(), d_hvec, (j + 1) * sizeof(T), cudaMemcpyDeviceToHost));
                    CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n128, j + 1, T(-1.0), d_V, n128, d_hvec, T(1.0), vnext));
                    for (int i = 0; i <= j; ++i) H[j * (m_rst + 1) + i] = double(hloc[i]) + double(hcor[i]);
                    T hn = 0;
                    CHECK_CUBLAS(call_nrm2(cublas, n128, vnext, &hn));
                    H[j * (m_rst + 1) + (j + 1)] = double(hn);
                    if (double(hn) > 0.0) CHECK_CUBLAS(call_scal(cublas, n128, T(1.0) / hn, vnext));
                    for (int i = 0; i < j; ++i) {
                        double t = cs[i] * H[j * (m_rst + 1) + i] + sn[i] * H[j * (m_rst + 1) + i + 1];
                        H[j * (m_rst + 1) + i + 1] = -sn[i] * H[j * (m_rst + 1) + i] + cs[i] * H[j * (m_rst + 1) + i + 1];
                        H[j * (m_rst + 1) + i] = t;
                    }
                    double a = H[j * (m_rst + 1) + j], b_ = H[j * (m_rst + 1) + j + 1];
                    double r_ = std::hypot(a, b_);
                    cs[j] = (r_ > 0.0) ? a / r_ : 1.0;
                    sn[j] = (r_ > 0.0) ? b_ / r_ : 0.0;
                    H[j * (m_rst + 1) + j] = r_;
                    H[j * (m_rst + 1) + j + 1] = 0.0;
                    g[j + 1] = -sn[j] * g[j];
                    g[j] = cs[j] * g[j];
                    ++total;
                    k_done = j + 1;
                    if (std::abs(g[j + 1]) <= tol * double(bnrm)) break;
                }
                std::vector<T> y(k_done, T(0));
                for (int i = k_done - 1; i >= 0; --i) {
                    double s = g[i];
                    for (int j = i + 1; j < k_done; ++j) s -= H[j * (m_rst + 1) + i] * double(y[j]);
                    y[i] = T(s / H[i * (m_rst + 1) + i]);
                }
                CHECK_CUDA(cudaMemcpy(d_hvec, y.data(), k_done * sizeof(T), cudaMemcpyHostToDevice));
                CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n128, k_done, T(1.0), d_V, n128, d_hvec, T(0.0), d_ap));
                CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    hns.mb, hns.nnzb, T(1.0), descr_lu, d_ilu_val, d_rp, d_ci, b_sz, il_info, d_ap, d_tmp, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                CHECK_CUSPARSE(call_bsrsv2_solve(cusparse, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    hns.mb, hns.nnzb, T(1.0), descr_u, d_ilu_val, d_rp, d_ci, b_sz, iu_info, d_tmp, d_z, CUSPARSE_SOLVE_POLICY_USE_LEVEL, pbuf));
                CHECK_CUBLAS(call_axpy(cublas, n128, T(1.0), d_z, d_x));
                if (std::abs(g[k_done]) <= tol * double(bnrm)) return total;
            }
            return total;
        };
        run_bsr_gmres();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> g_times;
        int g_iters = 0;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            g_iters = run_bsr_gmres();
            CHECK_CUDA(cudaDeviceSynchronize());
            g_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("  cusparse_bsrilu02 b=%d 128x128 (n=%-5d): refactor=%7.3f ms | GMRES(30)=%7.3f ms (%d iters)\n",
               b_sz, n128, median(ilu_ref_times) * 1e3, median(g_times) * 1e3, g_iters);

        CHECK_CUDA(cudaFree(d_V)); CHECK_CUDA(cudaFree(d_hvec));
        CHECK_CUSPARSE(cusparseDestroyBsrilu02Info(ilu_info));
        CHECK_CUSPARSE(cusparseDestroyBsrsv2Info(il_info));
        CHECK_CUSPARSE(cusparseDestroyBsrsv2Info(iu_info));
        CHECK_CUDA(cudaFree(pbuf)); CHECK_CUDA(cudaFree(d_ilu_val));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));
        CHECK_CUDA(cudaFree(d_xt)); CHECK_CUDA(cudaFree(d_b)); CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_r)); CHECK_CUDA(cudaFree(d_z)); CHECK_CUDA(cudaFree(d_p));
        CHECK_CUDA(cudaFree(d_ap)); CHECK_CUDA(cudaFree(d_tmp));
    }

    CHECK_CUSPARSE(cusparseDestroyMatDescr(descr_gen));
    CHECK_CUSPARSE(cusparseDestroyMatDescr(descr_l));
    CHECK_CUSPARSE(cusparseDestroyMatDescr(descr_lu));
    CHECK_CUSPARSE(cusparseDestroyMatDescr(descr_u));
}

template <typename T>
void bench_poisson_comparison(cublasHandle_t cublas, cusparseHandle_t cusparse, cudssHandle_t cudss,
                              const char* label, const HostCsr<T>& h) {
    const double tol = (sizeof(T) == 8) ? 1e-8 : 1e-4;
    int n = h.n, nnz = h.nnz;
    int *d_rp, *d_ci;
    T *d_val, *d_ic_val, *d_xt, *d_b, *d_x, *d_r, *d_z, *d_p, *d_ap, *d_tmp;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ic_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_xt, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_r, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_p, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ap, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, h.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, h.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, h.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, nnz * sizeof(T), cudaMemcpyDeviceToDevice));

    std::vector<T> h_xt(n);
    for (int i = 0; i < n; ++i) h_xt[i] = T(det_val(300 + i));
    CHECK_CUDA(cudaMemcpy(d_xt, h_xt.data(), n * sizeof(T), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t spA, spL;
    cusparseDnVecDescr_t vecX, vecB, vecR, vecZ, vecP, vecAP, vecTmp;
    CHECK_CUSPARSE(cusparseCreateCsr(&spA, n, n, nnz, d_rp, d_ci, d_val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateCsr(&spL, n, n, nnz, d_rp, d_ci, d_ic_val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    cusparseFillMode_t fill_l = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_nu = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(spL, CUSPARSE_SPMAT_FILL_MODE, &fill_l, sizeof(fill_l)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(spL, CUSPARSE_SPMAT_DIAG_TYPE, &diag_nu, sizeof(diag_nu)));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_xt, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecB, n, d_b, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecR, n, d_r, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecZ, n, d_z, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecP, n, d_p, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecAP, n, d_ap, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecTmp, n, d_tmp, cuda_dtype<T>()));

    T one = T(1.0), zero = T(0.0);
    size_t mv_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spA, vecX, &zero, vecB, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &mv_sz));
    void* mv_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&mv_buf, std::max(mv_sz, size_t(16))));
    CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spA, vecX, &zero, vecB, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, mv_buf));

    // cuSPARSE CSR IC(0) setup
    cusparseMatDescr_t dgen;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&dgen));
    CHECK_CUSPARSE(cusparseSetMatType(dgen, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(dgen, CUSPARSE_INDEX_BASE_ZERO));
    csric02Info_t ic_info;
    CHECK_CUSPARSE(cusparseCreateCsric02Info(&ic_info));
    int ic_sz = 0;
    CHECK_CUSPARSE(call_csric02_buf(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, &ic_sz));
    void* ic_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&ic_buf, std::max(ic_sz, 16)));

    cusparseSpSVDescr_t svL, svLt;
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&svL));
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&svLt));
    size_t svL_sz = 0, svLt_sz = 0;
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spL, vecR, vecTmp, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, &svL_sz));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, spL, vecTmp, vecZ, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt, &svLt_sz));
    void *svL_buf = nullptr, *svLt_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&svL_buf, std::max(svL_sz, size_t(16))));
    CHECK_CUDA(cudaMalloc(&svLt_buf, std::max(svLt_sz, size_t(16))));

    CHECK_CUDA(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    CHECK_CUSPARSE(call_csric02_analysis(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, ic_buf));
    CHECK_CUSPARSE(call_csric02(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, ic_buf));
    CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spL, vecR, vecTmp, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, svL_buf));
    CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, spL, vecTmp, vecZ, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt, svLt_buf));
    CHECK_CUDA(cudaDeviceSynchronize());
    double ic_setup_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;

    auto run_ic_pcg = [&]() -> int {
        CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
        T bnrm = 0;
        CHECK_CUBLAS(call_nrm2(cublas, n, d_b, &bnrm));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spL, vecR, vecTmp, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, spL, vecTmp, vecZ, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt));
        CHECK_CUDA(cudaMemcpy(d_p, d_z, n * sizeof(T), cudaMemcpyDeviceToDevice));
        T rz = 0;
        CHECK_CUBLAS(call_dot(cublas, n, d_r, d_z, &rz));
        int max_it = 3000;
        for (int it = 0; it < max_it; ++it) {
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spA, vecP, &zero, vecAP, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, mv_buf));
            T pap = 0;
            CHECK_CUBLAS(call_dot(cublas, n, d_p, d_ap, &pap));
            T alpha = rz / pap;
            CHECK_CUBLAS(call_axpy(cublas, n, alpha, d_p, d_x));
            CHECK_CUBLAS(call_axpy(cublas, n, -alpha, d_ap, d_r));
            if ((it + 1) % 5 == 0) {
                T rn = 0;
                CHECK_CUBLAS(call_nrm2(cublas, n, d_r, &rn));
                if (double(rn) <= tol * double(bnrm)) return it + 1;
            }
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, spL, vecR, vecTmp, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, spL, vecTmp, vecZ, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt));
            T rz_new = 0;
            CHECK_CUBLAS(call_dot(cublas, n, d_r, d_z, &rz_new));
            T beta = rz_new / rz;
            CHECK_CUBLAS(call_scal(cublas, n, beta, d_p));
            CHECK_CUBLAS(call_axpy(cublas, n, T(1.0), d_z, d_p));
            rz = rz_new;
        }
        return max_it;
    };
    run_ic_pcg();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> pcg_times;
    int ic_iters = 0;
    for (int it = 0; it < 3; ++it) {
        auto ts = std::chrono::steady_clock::now();
        ic_iters = run_ic_pcg();
        CHECK_CUDA(cudaDeviceSynchronize());
        pcg_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
    }
    printf("  cuSPARSE IC(0)-PCG %-10s (n=%-6d): setup=%7.2f ms | PCG=%8.3f ms (%4d iters)\n",
           label, n, ic_setup_ms, median(pcg_times) * 1e3, ic_iters);

    // cuDSS direct Cholesky
    cudssConfig_t cfg;
    cudssData_t data;
    cudssMatrix_t mA, mB, mX;
    CHECK_CUDSS(cudssConfigCreate(&cfg));
    CHECK_CUDSS(cudssDataCreate(cudss, &data));
    CHECK_CUDSS(cudssMatrixCreateCsr(&mA, n, n, nnz, d_rp, nullptr, d_ci, d_val,
        CUDA_R_32I, cuda_dtype<T>(), CUDSS_MTYPE_SPD, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
    CHECK_CUDSS(cudssMatrixCreateDn(&mB, n, 1, n, d_b, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
    CHECK_CUDSS(cudssMatrixCreateDn(&mX, n, 1, n, d_x, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

    CHECK_CUDA(cudaDeviceSynchronize());
    auto ta = std::chrono::steady_clock::now();
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, mA, mX, mB));
    CHECK_CUDA(cudaDeviceSynchronize());
    double an_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count() * 1e3;

    auto tf = std::chrono::steady_clock::now();
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, mA, mX, mB));
    CHECK_CUDA(cudaDeviceSynchronize());
    double fac_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count() * 1e3;

    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, mA, mX, mB));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> sol_times;
    for (int it = 0; it < 5; ++it) {
        auto ts = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, mA, mX, mB));
        CHECK_CUDA(cudaDeviceSynchronize());
        sol_times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
    }
    printf("  cuDSS Direct Chol  %-10s (n=%-6d): analyze=%7.2f ms | factor=%8.2f ms | solve=%6.3f ms\n",
           label, n, an_ms, fac_ms, median(sol_times) * 1e3);

    CHECK_CUDSS(cudssMatrixDestroy(mA)); CHECK_CUDSS(cudssMatrixDestroy(mB)); CHECK_CUDSS(cudssMatrixDestroy(mX));
    CHECK_CUDSS(cudssDataDestroy(cudss, data)); CHECK_CUDSS(cudssConfigDestroy(cfg));
    CHECK_CUSPARSE(cusparseSpSV_destroyDescr(svL)); CHECK_CUSPARSE(cusparseSpSV_destroyDescr(svLt));
    CHECK_CUSPARSE(cusparseDestroyCsric02Info(ic_info)); CHECK_CUSPARSE(cusparseDestroyMatDescr(dgen));
    CHECK_CUSPARSE(cusparseDestroySpMat(spA)); CHECK_CUSPARSE(cusparseDestroySpMat(spL));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecX)); CHECK_CUSPARSE(cusparseDestroyDnVec(vecB));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecR)); CHECK_CUSPARSE(cusparseDestroyDnVec(vecZ));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecP)); CHECK_CUSPARSE(cusparseDestroyDnVec(vecAP));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecTmp));
    CHECK_CUDA(cudaFree(mv_buf)); CHECK_CUDA(cudaFree(ic_buf));
    CHECK_CUDA(cudaFree(svL_buf)); CHECK_CUDA(cudaFree(svLt_buf));
    CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val)); CHECK_CUDA(cudaFree(d_ic_val));
    CHECK_CUDA(cudaFree(d_xt)); CHECK_CUDA(cudaFree(d_b)); CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_r)); CHECK_CUDA(cudaFree(d_z)); CHECK_CUDA(cudaFree(d_p));
    CHECK_CUDA(cudaFree(d_ap)); CHECK_CUDA(cudaFree(d_tmp));
}

template <typename T>
void run_all(cublasHandle_t cublas, cusparseHandle_t cusparse, cudssHandle_t cudss) {
    bench_bsr_native<T>(cublas, cusparse);
    printf("\n--- [2] Native CUDA 2D & 3D Poisson Baselines (%s) ---\n", type_name<T>());
    bench_poisson_comparison<T>(cublas, cusparse, cudss, "2D 256x256", build_poisson_2d<T>(256));
    bench_poisson_comparison<T>(cublas, cusparse, cudss, "2D 512x512", build_poisson_2d<T>(512));
    bench_poisson_comparison<T>(cublas, cusparse, cudss, "2D 768x768", build_poisson_2d<T>(768));
    bench_poisson_comparison<T>(cublas, cusparse, cudss, "3D 48^3", build_poisson_3d<T>(48));
    bench_poisson_comparison<T>(cublas, cusparse, cudss, "3D 64^3", build_poisson_3d<T>(64));
}

int main() {
    cublasHandle_t cublas;
    cusparseHandle_t cusparse;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));
    CHECK_CUDSS(cudssCreate(&cudss));

    run_all<double>(cublas, cusparse, cudss);
    run_all<float>(cublas, cusparse, cudss);

    CHECK_CUDSS(cudssDestroy(cudss));
    CHECK_CUSPARSE(cusparseDestroy(cusparse));
    CHECK_CUBLAS(cublasDestroy(cublas));
    return 0;
}
