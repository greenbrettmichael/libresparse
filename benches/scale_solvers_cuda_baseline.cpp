// Native CUDA 12.8 + cuDSS 0.7.0 baseline matching `benches/scale_solvers.rs` bit-for-bit:
//
// 1. Bundle Adjustment & Rank-Revealing LS (`schur_ls`):
//    - BA-2000x100K (15,000 x 300,000, 27.0M nnz): cuSPARSE CSR SpMV (NoTrans/Trans) +
//      cuDSS 0.7.0 SPARSE_SCHUR (SPD)
//    - Rank-Revealing Dense LS ceilings: cuSOLVER geqrf (4096x4096) & gesvd+gemv (4096x2048)
//    - Large Sparse Direct IR reference: cuDSS 0.7.0 (f64 & f32) on 2D indef 512^2, 3D indef 32^3,
//      2D CD 512^2, 3D CD 32^3
// 2. BSR SpMM & SA-AMG (`bsr_amg`):
//    - BSR SpMM 512^2 (b = 3, 4; nrhs = 8, 32): cusparse{D,S}bsrmm
//    - 2D Poisson 1024^2 (1.05M) & 3D Poisson 80^3 (512K): cuSPARSE IC(0)-PCG & cuDSS 0.7.0 SPD
// 3. Sparse Spectral & rSVD (`spectral`):
//    - HMT Randomized SVD (p=10, q=2): Sparse 500Kx100K (8.0M nnz) & Dense 8192x4096 (k=16, 32)
// 4. Preconditioners, Equilibration & RCM (`precond`):
//    - cuSPARSE csric02+SpSV PCG on 2D 512^2, 3D 64^3, 2D 1024^2
//    - cuSPARSE csrilu02+SpSV GMRES(30) on 2D CD 512^2, 3D CD 64^3
// 5. Dense Spectral, Bunch-Kaufman & Batched (`dense_ext`):
//    - cusolverDnXgeev (n = 1024 val & VR, n = 2048 val)
//    - cusolverDn{D,S}sytrf + cusolverDnXsytrs (n = 4096, 8192, nrhs = 64)
//    - cusolverDn{D,S}potrf & cusolverDn{D,S}geqrf (n = 4096, 8192)
//    - Grouped variable-batched (10,000x(4..64) & 2,000x(24..128)):
//      gemmGroupedBatched, trsmBatched, potrfBatched, getrfBatched, geqrfBatched
//    - Strided-batched spectral: syevjBatched & gesvdjBatched
//      (100,000x3x3, 32,768x8x8, 8,192x16x16, 2,048x32x32)
//
// Compile:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_ROOT/include" -I/usr/local/include \
//     -L"$CUDA_ROOT/lib64" -L/usr/local/lib \
//     benches/scale_solvers_cuda_baseline.cpp \
//     -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/scale_solvers_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusolverDn.h>
#include <cusparse.h>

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

#define CHECK_CUSPARSE(call)                                                           \
    do {                                                                               \
        cusparseStatus_t st = (call);                                                  \
        if (st != CUSPARSE_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuSPARSE error %d at %s:%d\n", (int)st, __FILE__, __LINE__);\
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUSOLVER(call)                                                           \
    do {                                                                               \
        cusolverStatus_t st = (call);                                                  \
        if (st != CUSOLVER_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuSOLVER error %d at %s:%d\n", (int)st, __FILE__, __LINE__);\
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUDSS(call)                                                              \
    do {                                                                               \
        cudssStatus_t st = (call);                                                     \
        if (st != CUDSS_STATUS_SUCCESS) {                                              \
            fprintf(stderr, "cuDSS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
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

static double det_gauss(uint64_t seed) {
    double u1 = std::max(1e-12, static_cast<double>(splitmix64(seed * 2 + 1) >> 11) / static_cast<double>(1ULL << 53));
    double u2 = static_cast<double>(splitmix64(seed * 2 + 2) >> 11) / static_cast<double>(1ULL << 53);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

static double median_ms(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    size_t mid = samples.size() / 2;
    if (samples.size() % 2 == 1) return samples[mid];
    return 0.5 * (samples[mid - 1] + samples[mid]);
}

static bool env_has_token(const char* env_name, const char* token) {
    const char* v = std::getenv(env_name);
    if (!v || !*v) return true;
    std::string s(v);
    std::string tok(token);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        if (part == tok) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

// ============================================================================
// Type Traits for f64 / f32 CUDA libraries
// ============================================================================

template <typename T>
struct Traits;

template <>
struct Traits<double> {
    static constexpr const char* NAME = "f64";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_64F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_64F;
    static constexpr double TOL = 1e-12;

    static cublasStatus_t dot(cublasHandle_t h, int n, const double* x, const double* y, double* r) {
        return cublasDdot(h, n, x, 1, y, 1, r);
    }
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const double* x, double* r) {
        return cublasDnrm2(h, n, x, 1, r);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, double a, const double* x, double* y) {
        return cublasDaxpy(h, n, &a, x, 1, y, 1);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, double a, double* x) {
        return cublasDscal(h, n, &a, x, 1);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t op, int m, int n, double a,
                               const double* A, int lda, const double* x, double b, double* y) {
        return cublasDgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
    }
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
                               int m, int n, int k, double a, const double* A, int lda,
                               const double* B, int ldb, double b, double* C, int ldc) {
        return cublasDgemm(h, opA, opB, m, n, k, &a, A, lda, B, ldb, &b, C, ldc);
    }
    static cusparseStatus_t bsrmm(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t opA,
                                  cusparseOperation_t opB, int mb, int n, int kb, int nnzb, double a,
                                  cusparseMatDescr_t d, const double* val, const int* rp, const int* ci,
                                  int b, const double* B, int ldb, double beta, double* C, int ldc) {
        return cusparseDbsrmm(h, dir, opA, opB, mb, n, kb, nnzb, &a, d, val, rp, ci, b, B, ldb, &beta, C, ldc);
    }
    static cusparseStatus_t csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                        double* v, const int* rp, const int* ci, csric02Info_t info, int* bs) {
        return cusparseDcsric02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
    }
    static cusparseStatus_t csric02_ana(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                        const double* v, const int* rp, const int* ci, csric02Info_t info,
                                        cusparseSolvePolicy_t pol, void* buf) {
        return cusparseDcsric02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csric02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                    double* v, const int* rp, const int* ci, csric02Info_t info,
                                    cusparseSolvePolicy_t pol, void* buf) {
        return cusparseDcsric02(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         double* v, const int* rp, const int* ci, csrilu02Info_t info, int* bs) {
        return cusparseDcsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
    }
    static cusparseStatus_t csrilu02_ana(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         const double* v, const int* rp, const int* ci, csrilu02Info_t info,
                                         cusparseSolvePolicy_t pol, void* buf) {
        return cusparseDcsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csrilu02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                     double* v, const int* rp, const int* ci, csrilu02Info_t info,
                                     cusparseSolvePolicy_t pol, void* buf) {
        return cusparseDcsrilu02(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A, int lda, int* lw) {
        return cusolverDnDpotrf_bufferSize(h, u, n, A, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A, int lda,
                                  double* w, int lw, int* info) {
        return cusolverDnDpotrf(h, u, n, A, lda, w, lw, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, double* A, int lda, int* lw) {
        return cusolverDnDgeqrf_bufferSize(h, m, n, A, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, double* A, int lda,
                                  double* tau, double* w, int lw, int* info) {
        return cusolverDnDgeqrf(h, m, n, A, lda, tau, w, lw, info);
    }
    static cusolverStatus_t orgqr_buf(cusolverDnHandle_t h, int m, int n, int k, const double* A, int lda,
                                      const double* tau, int* lw) {
        return cusolverDnDorgqr_bufferSize(h, m, n, k, A, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k, double* A, int lda,
                                  const double* tau, double* w, int lw, int* info) {
        return cusolverDnDorgqr(h, m, n, k, A, lda, tau, w, lw, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lw) {
        return cusolverDnDgesvd_bufferSize(h, m, n, lw);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jvt, int m, int n,
                                  double* A, int lda, double* S, double* U, int ldu, double* VT, int ldvt,
                                  double* w, int lw, double* rw, int* info) {
        return cusolverDnDgesvd(h, ju, jvt, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, rw, info);
    }
    static cusolverStatus_t sytrf_buf(cusolverDnHandle_t h, int n, double* A, int lda, int* lw) {
        return cusolverDnDsytrf_bufferSize(h, n, A, lda, lw);
    }
    static cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* A,
                                  int lda, int* ipiv, double* w, int lw, int* info) {
        return cusolverDnDsytrf(h, u, n, A, lda, ipiv, w, lw, info);
    }
    static cublasStatus_t gemm_grouped(cublasHandle_t h, const cublasOperation_t* ta,
                                       const cublasOperation_t* tb, const int* m, const int* n,
                                       const int* k, const double* alpha, const double* const* A,
                                       const int* lda, const double* const* B, const int* ldb,
                                       const double* beta, double* const* C, const int* ldc,
                                       int gcount, const int* gsize) {
        return cublasDgemmGroupedBatched(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, gcount, gsize);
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
        return cusolverDnDgesvdjBatched_bufferSize(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, lw, p, batch);
    }
    static cusolverStatus_t gesvdj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                           int n, double* A, int lda, double* S, double* U, int ldu,
                                           double* V, int ldv, double* w, int lw, int* info,
                                           gesvdjInfo_t p, int batch) {
        return cusolverDnDgesvdjBatched(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p, batch);
    }
};

template <>
struct Traits<float> {
    static constexpr const char* NAME = "f32";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_32F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_32F;
    static constexpr double TOL = 1e-6;

    static cublasStatus_t dot(cublasHandle_t h, int n, const float* x, const float* y, float* r) {
        return cublasSdot(h, n, x, 1, y, 1, r);
    }
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const float* x, float* r) {
        return cublasSnrm2(h, n, x, 1, r);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, float a, const float* x, float* y) {
        return cublasSaxpy(h, n, &a, x, 1, y, 1);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, float a, float* x) {
        return cublasSscal(h, n, &a, x, 1);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t op, int m, int n, float a,
                               const float* A, int lda, const float* x, float b, float* y) {
        return cublasSgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
    }
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
                               int m, int n, int k, float a, const float* A, int lda,
                               const float* B, int ldb, float b, float* C, int ldc) {
        return cublasSgemm(h, opA, opB, m, n, k, &a, A, lda, B, ldb, &b, C, ldc);
    }
    static cusparseStatus_t bsrmm(cusparseHandle_t h, cusparseDirection_t dir, cusparseOperation_t opA,
                                  cusparseOperation_t opB, int mb, int n, int kb, int nnzb, float a,
                                  cusparseMatDescr_t d, const float* val, const int* rp, const int* ci,
                                  int b, const float* B, int ldb, float beta, float* C, int ldc) {
        return cusparseSbsrmm(h, dir, opA, opB, mb, n, kb, nnzb, &a, d, val, rp, ci, b, B, ldb, &beta, C, ldc);
    }
    static cusparseStatus_t csric02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                        float* v, const int* rp, const int* ci, csric02Info_t info, int* bs) {
        return cusparseScsric02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
    }
    static cusparseStatus_t csric02_ana(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                        const float* v, const int* rp, const int* ci, csric02Info_t info,
                                        cusparseSolvePolicy_t pol, void* buf) {
        return cusparseScsric02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csric02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                    float* v, const int* rp, const int* ci, csric02Info_t info,
                                    cusparseSolvePolicy_t pol, void* buf) {
        return cusparseScsric02(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         float* v, const int* rp, const int* ci, csrilu02Info_t info, int* bs) {
        return cusparseScsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
    }
    static cusparseStatus_t csrilu02_ana(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                         const float* v, const int* rp, const int* ci, csrilu02Info_t info,
                                         cusparseSolvePolicy_t pol, void* buf) {
        return cusparseScsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusparseStatus_t csrilu02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                     float* v, const int* rp, const int* ci, csrilu02Info_t info,
                                     cusparseSolvePolicy_t pol, void* buf) {
        return cusparseScsrilu02(h, n, nnz, d, v, rp, ci, info, pol, buf);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A, int lda, int* lw) {
        return cusolverDnSpotrf_bufferSize(h, u, n, A, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A, int lda,
                                  float* w, int lw, int* info) {
        return cusolverDnSpotrf(h, u, n, A, lda, w, lw, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n, float* A, int lda, int* lw) {
        return cusolverDnSgeqrf_bufferSize(h, m, n, A, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, float* A, int lda,
                                  float* tau, float* w, int lw, int* info) {
        return cusolverDnSgeqrf(h, m, n, A, lda, tau, w, lw, info);
    }
    static cusolverStatus_t orgqr_buf(cusolverDnHandle_t h, int m, int n, int k, const float* A, int lda,
                                      const float* tau, int* lw) {
        return cusolverDnSorgqr_bufferSize(h, m, n, k, A, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k, float* A, int lda,
                                  const float* tau, float* w, int lw, int* info) {
        return cusolverDnSorgqr(h, m, n, k, A, lda, tau, w, lw, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lw) {
        return cusolverDnSgesvd_bufferSize(h, m, n, lw);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jvt, int m, int n,
                                  float* A, int lda, float* S, float* U, int ldu, float* VT, int ldvt,
                                  float* w, int lw, float* rw, int* info) {
        return cusolverDnSgesvd(h, ju, jvt, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, rw, info);
    }
    static cusolverStatus_t sytrf_buf(cusolverDnHandle_t h, int n, float* A, int lda, int* lw) {
        return cusolverDnSsytrf_bufferSize(h, n, A, lda, lw);
    }
    static cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* A,
                                  int lda, int* ipiv, float* w, int lw, int* info) {
        return cusolverDnSsytrf(h, u, n, A, lda, ipiv, w, lw, info);
    }
    static cublasStatus_t gemm_grouped(cublasHandle_t h, const cublasOperation_t* ta,
                                       const cublasOperation_t* tb, const int* m, const int* n,
                                       const int* k, const float* alpha, const float* const* A,
                                       const int* lda, const float* const* B, const int* ldb,
                                       const float* beta, float* const* C, const int* ldc,
                                       int gcount, const int* gsize) {
        return cublasSgemmGroupedBatched(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, gcount, gsize);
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
        return cusolverDnSgesvdjBatched_bufferSize(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, lw, p, batch);
    }
    static cusolverStatus_t gesvdj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,
                                           int n, float* A, int lda, float* S, float* U, int ldu,
                                           float* V, int ldv, float* w, int lw, int* info,
                                           gesvdjInfo_t p, int batch) {
        return cusolverDnSgesvdjBatched(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p, batch);
    }
};

template <typename T>
struct HostCsr {
    int m = 0, n = 0;
    std::vector<int> rp, ci;
    std::vector<T> vals;
    int nnz() const { return (int)vals.size(); }
};

template <typename T>
static HostCsr<T> transpose_csr(const HostCsr<T>& a) {
    HostCsr<T> t;
    t.m = a.n;
    t.n = a.m;
    t.rp.assign(a.n + 1, 0);
    for (int c : a.ci) t.rp[c + 1]++;
    for (int i = 0; i < a.n; ++i) t.rp[i + 1] += t.rp[i];
    t.ci.resize(a.ci.size());
    t.vals.resize(a.vals.size());
    std::vector<int> cur = t.rp;
    for (int r = 0; r < a.m; ++r) {
        for (int k = a.rp[r]; k < a.rp[r + 1]; ++k) {
            int c = a.ci[k];
            int dst = cur[c]++;
            t.ci[dst] = r;
            t.vals[dst] = a.vals[k];
        }
    }
    return t;
}

template <typename T>
static HostCsr<T> build_poisson_2d(int g) {
    HostCsr<T> a;
    a.m = a.n = g * g;
    a.rp.reserve(a.n + 1); a.ci.reserve(5 * a.n); a.vals.reserve(5 * a.n);
    a.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0)); }
            a.ci.push_back(u); a.vals.push_back(T(4.0));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_poisson_3d(int g) {
    HostCsr<T> a;
    int g2 = g * g;
    a.m = a.n = g2 * g;
    a.rp.reserve(a.n + 1); a.ci.reserve(7 * a.n); a.vals.reserve(7 * a.n);
    a.rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = z * g2 + y * g + x;
                if (z > 0) { a.ci.push_back(u - g2); a.vals.push_back(T(-1.0)); }
                if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0)); }
                if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0)); }
                a.ci.push_back(u); a.vals.push_back(T(6.0));
                if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0)); }
                if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0)); }
                if (z + 1 < g) { a.ci.push_back(u + g2); a.vals.push_back(T(-1.0)); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_conv_diff_2d_upwind(int g, double cx, double cy) {
    HostCsr<T> a;
    a.m = a.n = g * g;
    a.rp.reserve(a.n + 1); a.ci.reserve(5 * a.n); a.vals.reserve(5 * a.n);
    a.rp.push_back(0);
    T w = T(-1.0 - std::max(cx, 0.0));
    T e = T(-1.0 - std::max(-cx, 0.0));
    T s = T(-1.0 - std::max(cy, 0.0));
    T no = T(-1.0 - std::max(-cy, 0.0));
    T d = T(4.0 + std::abs(cx) + std::abs(cy));
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(s); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(w); }
            a.ci.push_back(u); a.vals.push_back(d);
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(e); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(no); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_conv_diff_3d_upwind(int g, double cx, double cy, double cz) {
    HostCsr<T> a;
    int g2 = g * g;
    a.m = a.n = g2 * g;
    a.rp.reserve(a.n + 1); a.ci.reserve(7 * a.n); a.vals.reserve(7 * a.n);
    a.rp.push_back(0);
    T w = T(-1.0 - std::max(cx, 0.0));
    T e = T(-1.0 - std::max(-cx, 0.0));
    T s = T(-1.0 - std::max(cy, 0.0));
    T no = T(-1.0 - std::max(-cy, 0.0));
    T b = T(-1.0 - std::max(cz, 0.0));
    T t = T(-1.0 - std::max(-cz, 0.0));
    T d = T(6.0 + std::abs(cx) + std::abs(cy) + std::abs(cz));
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = z * g2 + y * g + x;
                if (z > 0) { a.ci.push_back(u - g2); a.vals.push_back(b); }
                if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(s); }
                if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(w); }
                a.ci.push_back(u); a.vals.push_back(d);
                if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(e); }
                if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(no); }
                if (z + 1 < g) { a.ci.push_back(u + g2); a.vals.push_back(t); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_indefinite_2d(int g) {
    HostCsr<T> a;
    a.m = a.n = g * g;
    a.rp.reserve(a.n + 1); a.ci.reserve(5 * a.n); a.vals.reserve(5 * a.n);
    a.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-0.6)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-0.6)); }
            double sign = ((x + y) % 2 == 0) ? 1.0 : -1.0;
            a.ci.push_back(u); a.vals.push_back(T(sign * 3.5));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-0.6)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-0.6)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_indefinite_3d(int g) {
    HostCsr<T> a;
    int g2 = g * g;
    a.m = a.n = g2 * g;
    auto idx = [&](int x, int y, int z) { return x + g * (y + g * z); };
    a.rp.reserve(a.n + 1); a.ci.reserve(7 * a.n); a.vals.reserve(7 * a.n);
    a.rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                if (z > 0) { a.ci.push_back(idx(x, y, z - 1)); a.vals.push_back(T(-0.5)); }
                if (y > 0) { a.ci.push_back(idx(x, y - 1, z)); a.vals.push_back(T(-0.5)); }
                if (x > 0) { a.ci.push_back(idx(x - 1, y, z)); a.vals.push_back(T(-0.5)); }
                double sign = ((x + y + z) % 2 == 0) ? 1.0 : -1.0;
                a.ci.push_back(idx(x, y, z)); a.vals.push_back(T(sign * 4.5));
                if (x + 1 < g) { a.ci.push_back(idx(x + 1, y, z)); a.vals.push_back(T(-0.5)); }
                if (y + 1 < g) { a.ci.push_back(idx(x, y + 1, z)); a.vals.push_back(T(-0.5)); }
                if (z + 1 < g) { a.ci.push_back(idx(x, y, z + 1)); a.vals.push_back(T(-0.5)); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_cd_2d_ir(int g) {
    HostCsr<T> a;
    a.m = a.n = g * g;
    double bx = 0.3, by = -0.2;
    a.rp.reserve(a.n + 1); a.ci.reserve(5 * a.n); a.vals.reserve(5 * a.n);
    a.rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0 - by)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0 - bx)); }
            a.ci.push_back(u); a.vals.push_back(T(4.2 + std::abs(bx) + std::abs(by)));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0 + bx)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0 + by)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    return a;
}

template <typename T>
static HostCsr<T> build_cd_3d_ir(int g) {
    HostCsr<T> a;
    a.m = a.n = g * g * g;
    auto idx = [&](int x, int y, int z) { return x + g * (y + g * z); };
    a.rp.reserve(a.n + 1); a.ci.reserve(7 * a.n); a.vals.reserve(7 * a.n);
    a.rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                if (z > 0) { a.ci.push_back(idx(x, y, z - 1)); a.vals.push_back(T(-1.2)); }
                if (y > 0) { a.ci.push_back(idx(x, y - 1, z)); a.vals.push_back(T(-1.1)); }
                if (x > 0) { a.ci.push_back(idx(x - 1, y, z)); a.vals.push_back(T(-1.3)); }
                a.ci.push_back(idx(x, y, z)); a.vals.push_back(T(7.2));
                if (x + 1 < g) { a.ci.push_back(idx(x + 1, y, z)); a.vals.push_back(T(-0.7)); }
                if (y + 1 < g) { a.ci.push_back(idx(x, y + 1, z)); a.vals.push_back(T(-0.9)); }
                if (z + 1 < g) { a.ci.push_back(idx(x, y, z + 1)); a.vals.push_back(T(-0.8)); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_dense_ls_host(int m, int n, uint64_t seed_base) {
    std::vector<T> a((size_t)m * n, T(0));
    for (int c = 0; c < n; ++c) {
        double scale = 1.0 / (1.0 + 0.005 * (double)c);
        for (int r = 0; r < m; ++r) {
            double v = scale * det_val(seed_base + (uint64_t)c * m + r);
            if (r == c) v += 3.0;
            a[(size_t)c * m + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_nonsym_host(int n, uint64_t seed_base) {
    double inv_sq = 1.0 / std::sqrt((double)n);
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double v = 0.4 * det_val(seed_base + (uint64_t)r * n + c) * inv_sq;
            if (r == c) v += 1.5 + 0.01 * r;
            else if (r + 1 == c && (r % 2 == 0)) v += 0.6;
            else if (c + 1 == r && (c % 2 == 0)) v -= 0.6;
            a[(size_t)c * n + r] = T(v);
        }
    }
    return a;
}

template <typename T>
static std::vector<T> make_kkt_indefinite_host(int n, uint64_t seed_base) {
    int n_pos = (n * 6) / 10;
    int n_neg = n - n_pos;
    double inv_n = 1.0 / (double)n;
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n_pos; ++c) {
        for (int r = c; r < n_pos; ++r) {
            double v = (r == c) ? (6.0 + 0.002 * r)
                                : (0.25 * det_val(seed_base + (uint64_t)r * n + c) * std::sqrt(inv_n));
            a[(size_t)c * n + r] = T(v);
            a[(size_t)r * n + c] = T(v);
        }
    }
    for (int r = 0; r < n_neg; ++r) {
        for (int c = 0; c < n_pos; ++c) {
            double v = (c == r) ? 2.5
                                : (0.15 * det_val(seed_base + 1000000ULL + (uint64_t)r * n_pos + c) * std::sqrt(inv_n));
            a[(size_t)c * n + (n_pos + r)] = T(v);
            a[(size_t)(n_pos + r) * n + c] = T(v);
        }
    }
    for (int r = 0; r < n_neg / 2; ++r) {
        int idx = n_pos + r;
        a[(size_t)idx * n + idx] = T(-0.25);
    }
    return a;
}

template <typename T>
static std::vector<T> make_spd_host(int n, uint64_t seed_base) {
    double inv_sq = 1.0 / std::sqrt((double)n);
    std::vector<T> a((size_t)n * n, T(0));
    for (int c = 0; c < n; ++c) {
        for (int r = c; r < n; ++r) {
            double v = (r == c) ? (std::sqrt((double)n) + 4.0 + 0.001 * r)
                                : (0.2 * det_val(seed_base + (uint64_t)r * n + c) * inv_sq);
            a[(size_t)c * n + r] = T(v);
            a[(size_t)r * n + c] = T(v);
        }
    }
    return a;
}

// ============================================================================
// Reusable cuDSS & cuSPARSE IC(0)/ILU(0) Drivers
// ============================================================================

template <typename T>
static void bench_cudss_direct(cudssHandle_t cudss, const char* tag, const HostCsr<T>& a,
                               cudssMatrixType_t mtype, bool timing_full_ana) {
    int n = a.n, nnz = a.nnz();
    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_v = nullptr, *d_b = nullptr, *d_x = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, a.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
    std::vector<T> hb(n);
    for (int i = 0; i < n; ++i) hb[i] = T(det_val(41ULL + i));
    CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)n * sizeof(T), cudaMemcpyHostToDevice));

    cudssConfig_t cfg; cudssData_t data;
    CHECK_CUDSS(cudssConfigCreate(&cfg));
    CHECK_CUDSS(cudssDataCreate(cudss, &data));
    cudssMatrix_t matA, matB, matX;
    CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                     CUDA_R_32I, Traits<T>::REAL_TYPE, mtype,
                                     CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
    CHECK_CUDSS(cudssMatrixCreateDn(&matB, n, 1, n, d_b, Traits<T>::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
    CHECK_CUDSS(cudssMatrixCreateDn(&matX, n, 1, n, d_x, Traits<T>::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));

    auto ta0 = std::chrono::steady_clock::now();
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB));
    CHECK_CUDA(cudaDeviceSynchronize());
    double ana_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();

    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> tf, ts;
    for (int r = 0; r < 3; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t2 = std::chrono::steady_clock::now();
        tf.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        ts.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    double mf = median_ms(tf), ms = median_ms(ts);
    if (timing_full_ana) {
        printf("%s (%s): ana=%.2f ms | fac=%.2f ms | slv=%.2f ms | fac+slv=%.2f ms\n",
               tag, Traits<T>::NAME, ana_ms, mf, ms, mf + ms);
    } else {
        printf("%s (%s): fac+slv=%.2f ms (fac=%.2f, slv=%.2f)\n",
               tag, Traits<T>::NAME, mf + ms, mf, ms);
    }

    cudssMatrixDestroy(matX); cudssMatrixDestroy(matB); cudssMatrixDestroy(matA);
    cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
    cudaFree(d_x); cudaFree(d_b); cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);
}

template <typename T>
static void bench_cusparse_ic0_pcg(cublasHandle_t cublas, cusparseHandle_t cusparse,
                                   const char* tag, const HostCsr<T>& a, double rtol, int max_iters,
                                   uint64_t rhs_seed) {
    int n = a.n, nnz = a.nnz();
    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_val = nullptr, *d_ic_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, (size_t)nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ic_val, (size_t)nnz * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, a.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));

    std::vector<T> h_b(n);
    for (int i = 0; i < n; ++i) h_b[i] = T(det_val(rhs_seed + (uint64_t)i));

    T *d_b = nullptr, *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr, *d_tmp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_r, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_z, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_p, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ap, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), (size_t)n * sizeof(T), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA = nullptr, matL = nullptr;
    cusparseDnVecDescr_t vecP = nullptr, vecAP = nullptr, vecR = nullptr, vecTmp = nullptr, vecZ = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_ic_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
    cusparseFillMode_t fill_lower = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_nonunit = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fill_lower, sizeof(fill_lower)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diag_nonunit, sizeof(diag_nonunit)));

    CHECK_CUSPARSE(cusparseCreateDnVec(&vecP, n, d_p, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecAP, n, d_ap, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecR, n, d_r, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecTmp, n, d_tmp, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecZ, n, d_z, Traits<T>::REAL_TYPE));

    T one = T(1), zero = T(0);
    size_t spmv_sz = 0, svL_sz = 0, svLT_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAP,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
    void* d_spmv_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 16)));

    cusparseMatDescr_t descr_ic = nullptr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_ic));
    CHECK_CUSPARSE(cusparseSetMatType(descr_ic, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_ic, CUSPARSE_INDEX_BASE_ZERO));
    csric02Info_t info_ic = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsric02Info(&info_ic));
    int ic_buf_sz = 0;
    CHECK_CUSPARSE(Traits<T>::csric02_buf(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci, info_ic, &ic_buf_sz));
    void* d_ic_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ic_buf, std::max<int>(ic_buf_sz, 16)));

    cusparseSpSVDescr_t spsvL = nullptr, spsvLT = nullptr;
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvL));
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvLT));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &svL_sz));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, &svLT_sz));
    void *d_svL_buf = nullptr, *d_svLT_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_svL_buf, std::max<size_t>(svL_sz, 16)));
    CHECK_CUDA(cudaMalloc(&d_svLT_buf, std::max<size_t>(svLT_sz, 16)));

    auto do_setup = [&]() {
        CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, (size_t)nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(Traits<T>::csric02_ana(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                              info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUSPARSE(Traits<T>::csric02(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                          info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                             Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_svL_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                             Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, d_svLT_buf));
    };
    do_setup();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> setup_s, refac_s, apply_s, solve_s;
    for (int it = 0; it < 2; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        do_setup();
        CHECK_CUDA(cudaDeviceSynchronize());
        setup_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, (size_t)nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(Traits<T>::csric02(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                          info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        refac_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    CHECK_CUDA(cudaMemcpy(d_r, d_b, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int it = 0; it < 7; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
        CHECK_CUDA(cudaDeviceSynchronize());
        apply_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    auto run_pcg = [&]() -> int {
        CHECK_CUDA(cudaMemset(d_x, 0, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_r, d_b, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
        T bnrm = T(0);
        CHECK_CUBLAS(Traits<T>::nrm2(cublas, n, d_b, &bnrm));
        double tol = rtol * std::max((double)bnrm, 1e-30);
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
        CHECK_CUDA(cudaMemcpy(d_p, d_z, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
        T rz = T(0);
        CHECK_CUBLAS(Traits<T>::dot(cublas, n, d_r, d_z, &rz));
        int it = 0;
        for (; it < max_iters; ++it) {
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAP,
                                        Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            T pap = T(0);
            CHECK_CUBLAS(Traits<T>::dot(cublas, n, d_p, d_ap, &pap));
            T alpha = rz / pap;
            CHECK_CUBLAS(Traits<T>::axpy(cublas, n, alpha, d_p, d_x));
            CHECK_CUBLAS(Traits<T>::axpy(cublas, n, -alpha, d_ap, d_r));
            T rnrm = T(0);
            CHECK_CUBLAS(Traits<T>::nrm2(cublas, n, d_r, &rnrm));
            if ((double)rnrm <= tol) { ++it; break; }
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                              Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                              Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
            T rz_new = T(0);
            CHECK_CUBLAS(Traits<T>::dot(cublas, n, d_r, d_z, &rz_new));
            T beta = rz_new / rz;
            CHECK_CUBLAS(Traits<T>::scal(cublas, n, beta, d_p));
            CHECK_CUBLAS(Traits<T>::axpy(cublas, n, T(1), d_z, d_p));
            rz = rz_new;
        }
        return it;
    };

    int iters = run_pcg();
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int r = 0; r < 2; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        iters = run_pcg();
        CHECK_CUDA(cudaDeviceSynchronize());
        solve_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    printf("%s (%s): setup=%.2f ms | refac=%.3f ms | apply=%.3f ms | PCG=%.2f ms (%d it)\n",
           tag, Traits<T>::NAME, median_ms(setup_s), median_ms(refac_s), median_ms(apply_s), median_ms(solve_s), iters);

    cusparseSpSV_destroyDescr(spsvL); cusparseSpSV_destroyDescr(spsvLT);
    cusparseDestroyCsric02Info(info_ic); cusparseDestroyMatDescr(descr_ic);
    cusparseDestroyDnVec(vecP); cusparseDestroyDnVec(vecAP); cusparseDestroyDnVec(vecR);
    cusparseDestroyDnVec(vecTmp); cusparseDestroyDnVec(vecZ);
    cusparseDestroySpMat(matA); cusparseDestroySpMat(matL);
    cudaFree(d_svL_buf); cudaFree(d_svLT_buf); cudaFree(d_ic_buf); cudaFree(d_spmv_buf);
    cudaFree(d_tmp); cudaFree(d_ap); cudaFree(d_p); cudaFree(d_z); cudaFree(d_r); cudaFree(d_x); cudaFree(d_b);
    cudaFree(d_ic_val); cudaFree(d_val); cudaFree(d_ci); cudaFree(d_rp);
}

template <typename T>
static void bench_cusparse_ilu0_gmres(cublasHandle_t cublas, cusparseHandle_t cusparse,
                                      const char* tag, const HostCsr<T>& a, double rtol, int max_iters) {
    int n = a.n, nnz = a.nnz();
    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_val = nullptr, *d_lu_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, (size_t)nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_lu_val, (size_t)nnz * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, a.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));

    std::vector<T> h_b(n);
    for (int i = 0; i < n; ++i) h_b[i] = T(det_val(2002ULL + (uint64_t)i));

    int restart = 30;
    T *d_b = nullptr, *d_x = nullptr, *d_r = nullptr, *d_w = nullptr, *d_tmp = nullptr, *d_V = nullptr;
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_r, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_w, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_V, (size_t)n * (restart + 1) * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), (size_t)n * sizeof(T), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA = nullptr, matL = nullptr, matU = nullptr;
    cusparseDnVecDescr_t vecIn = nullptr, vecOut = nullptr, vecTmp = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_lu_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateCsr(&matU, n, n, nnz, d_rp, d_ci, d_lu_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
    cusparseFillMode_t fill_lower = CUSPARSE_FILL_MODE_LOWER, fill_upper = CUSPARSE_FILL_MODE_UPPER;
    cusparseDiagType_t diag_unit = CUSPARSE_DIAG_TYPE_UNIT, diag_nonunit = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fill_lower, sizeof(fill_lower)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diag_unit, sizeof(diag_unit)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_FILL_MODE, &fill_upper, sizeof(fill_upper)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_DIAG_TYPE, &diag_nonunit, sizeof(diag_nonunit)));

    CHECK_CUSPARSE(cusparseCreateDnVec(&vecIn, n, d_r, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecOut, n, d_w, Traits<T>::REAL_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecTmp, n, d_tmp, Traits<T>::REAL_TYPE));

    T one = T(1), zero = T(0);
    size_t spmv_sz = 0, svL_sz = 0, svU_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecIn, &zero, vecOut,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
    void* d_spmv_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 16)));

    cusparseMatDescr_t descr_lu = nullptr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_lu));
    CHECK_CUSPARSE(cusparseSetMatType(descr_lu, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_lu, CUSPARSE_INDEX_BASE_ZERO));
    csrilu02Info_t info_lu = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsrilu02Info(&info_lu));
    int lu_buf_sz = 0;
    CHECK_CUSPARSE(Traits<T>::csrilu02_buf(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci, info_lu, &lu_buf_sz));
    void* d_lu_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lu_buf, std::max<int>(lu_buf_sz, 16)));

    cusparseSpSVDescr_t spsvL = nullptr, spsvU = nullptr;
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvL));
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvU));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &svL_sz));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecOut,
                                           Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvU, &svU_sz));
    void *d_svL_buf = nullptr, *d_svU_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_svL_buf, std::max<size_t>(svL_sz, 16)));
    CHECK_CUDA(cudaMalloc(&d_svU_buf, std::max<size_t>(svU_sz, 16)));

    auto do_setup = [&]() {
        CHECK_CUDA(cudaMemcpy(d_lu_val, d_val, (size_t)nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(Traits<T>::csrilu02_ana(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                               info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUSPARSE(Traits<T>::csrilu02(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                           info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                             Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_svL_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecOut,
                                             Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvU, d_svU_buf));
    };
    do_setup();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> setup_s, refac_s, apply_s, solve_s;
    for (int it = 0; it < 2; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        do_setup();
        CHECK_CUDA(cudaDeviceSynchronize());
        setup_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int it = 0; it < 5; ++it) {
        CHECK_CUDA(cudaMemcpy(d_lu_val, d_val, (size_t)nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(Traits<T>::csrilu02(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                           info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        refac_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    CHECK_CUDA(cudaMemcpy(d_r, d_b, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int it = 0; it < 7; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecOut,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvU));
        CHECK_CUDA(cudaDeviceSynchronize());
        apply_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    auto apply_precond = [&](T* src, T* dst) {
        CHECK_CUSPARSE(cusparseDnVecSetValues(vecIn, src));
        CHECK_CUSPARSE(cusparseDnVecSetValues(vecOut, dst));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecOut,
                                          Traits<T>::REAL_TYPE, CUSPARSE_SPSV_ALG_DEFAULT, spsvU));
    };

    auto run_gmres = [&]() -> int {
        CHECK_CUDA(cudaMemset(d_x, 0, (size_t)n * sizeof(T)));
        T bnrm = T(0);
        CHECK_CUBLAS(Traits<T>::nrm2(cublas, n, d_b, &bnrm));
        double tol = rtol * std::max((double)bnrm, 1e-30);
        int total_it = 0;
        std::vector<double> H((restart + 1) * restart, 0.0);
        std::vector<double> cs(restart, 0.0), sn(restart, 0.0), g(restart + 1, 0.0), y(restart, 0.0);

        while (total_it < max_iters) {
            // r = b - A x (right-preconditioned GMRES matching libresparse)
            CHECK_CUSPARSE(cusparseDnVecSetValues(vecIn, d_x));
            CHECK_CUSPARSE(cusparseDnVecSetValues(vecOut, d_r));
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecIn, &zero, vecOut,
                                        Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            CHECK_CUBLAS(Traits<T>::scal(cublas, n, T(-1), d_r));
            CHECK_CUBLAS(Traits<T>::axpy(cublas, n, T(1), d_b, d_r));
            T beta = T(0);
            CHECK_CUBLAS(Traits<T>::nrm2(cublas, n, d_r, &beta));
            if ((double)beta <= tol) break;
            CHECK_CUDA(cudaMemcpy(d_V, d_r, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(Traits<T>::scal(cublas, n, T(1.0 / (double)beta), d_V));
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = (double)beta;
            std::fill(H.begin(), H.end(), 0.0);

            int m_used = 0;
            for (int j = 0; j < restart && total_it < max_iters; ++j) {
                T* vj = d_V + (size_t)j * n;
                apply_precond(vj, d_r);
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecIn, d_r));
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecOut, d_w));
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecIn, &zero, vecOut,
                                            Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
                for (int i = 0; i <= j; ++i) {
                    T* vi = d_V + (size_t)i * n;
                    T hij = T(0);
                    CHECK_CUBLAS(Traits<T>::dot(cublas, n, vi, d_w, &hij));
                    H[i + j * (restart + 1)] = (double)hij;
                    CHECK_CUBLAS(Traits<T>::axpy(cublas, n, -hij, vi, d_w));
                }
                T h_next = T(0);
                CHECK_CUBLAS(Traits<T>::nrm2(cublas, n, d_w, &h_next));
                H[(j + 1) + j * (restart + 1)] = (double)h_next;
                if ((double)h_next > 1e-30) {
                    T* vnext = d_V + (size_t)(j + 1) * n;
                    CHECK_CUDA(cudaMemcpy(vnext, d_w, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
                    CHECK_CUBLAS(Traits<T>::scal(cublas, n, T(1.0 / (double)h_next), vnext));
                }
                for (int i = 0; i < j; ++i) {
                    double tmp = cs[i] * H[i + j * (restart + 1)] + sn[i] * H[(i + 1) + j * (restart + 1)];
                    H[(i + 1) + j * (restart + 1)] = -sn[i] * H[i + j * (restart + 1)] + cs[i] * H[(i + 1) + j * (restart + 1)];
                    H[i + j * (restart + 1)] = tmp;
                }
                double a0 = H[j + j * (restart + 1)], b0 = H[(j + 1) + j * (restart + 1)];
                double r0 = std::hypot(a0, b0);
                cs[j] = (r0 > 0) ? (a0 / r0) : 1.0;
                sn[j] = (r0 > 0) ? (b0 / r0) : 0.0;
                H[j + j * (restart + 1)] = r0;
                H[(j + 1) + j * (restart + 1)] = 0.0;
                g[j + 1] = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                ++total_it;
                m_used = j + 1;
                if (std::abs(g[j + 1]) <= tol) break;
            }
            for (int i = m_used - 1; i >= 0; --i) {
                double s = g[i];
                for (int k = i + 1; k < m_used; ++k) s -= H[i + k * (restart + 1)] * y[k];
                y[i] = s / H[i + i * (restart + 1)];
            }
            CHECK_CUDA(cudaMemset(d_r, 0, (size_t)n * sizeof(T)));
            for (int i = 0; i < m_used; ++i) {
                CHECK_CUBLAS(Traits<T>::axpy(cublas, n, T(y[i]), d_V + (size_t)i * n, d_r));
            }
            apply_precond(d_r, d_w);
            CHECK_CUBLAS(Traits<T>::axpy(cublas, n, T(1), d_w, d_x));
            if (std::abs(g[m_used]) <= tol) break;
        }
        return total_it;
    };

    int iters = run_gmres();
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int r = 0; r < 2; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        iters = run_gmres();
        CHECK_CUDA(cudaDeviceSynchronize());
        solve_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    printf("%s (%s): setup=%.2f ms | refac=%.3f ms | apply=%.3f ms | GMRES=%.2f ms (%d it)\n",
           tag, Traits<T>::NAME, median_ms(setup_s), median_ms(refac_s), median_ms(apply_s), median_ms(solve_s), iters);

    cusparseSpSV_destroyDescr(spsvL); cusparseSpSV_destroyDescr(spsvU);
    cusparseDestroyCsrilu02Info(info_lu); cusparseDestroyMatDescr(descr_lu);
    cusparseDestroyDnVec(vecIn); cusparseDestroyDnVec(vecOut); cusparseDestroyDnVec(vecTmp);
    cusparseDestroySpMat(matA); cusparseDestroySpMat(matL); cusparseDestroySpMat(matU);
    cudaFree(d_svL_buf); cudaFree(d_svU_buf); cudaFree(d_lu_buf); cudaFree(d_spmv_buf);
    cudaFree(d_V); cudaFree(d_tmp); cudaFree(d_w); cudaFree(d_r); cudaFree(d_x); cudaFree(d_b);
    cudaFree(d_lu_val); cudaFree(d_val); cudaFree(d_ci); cudaFree(d_rp);
}

// ============================================================================
// Section 1 — Schur/LS Scale Baselines
// ============================================================================

template <typename T>
static void bench_schur_ls_cuda(cublasHandle_t cublas, cusparseHandle_t sp, cusolverDnHandle_t sol, cudssHandle_t cudss) {
    printf("\n=== [CUDA Baseline Schur/LS Scale (%s)] ===\n", Traits<T>::NAME);

    // 1a. BA-2000x100K (15,000 x 300,000, 27.0M nnz)
    {
        int num_cams = 2000, num_pts = 100000, obs_per_pt = 12;
        std::vector<int> cam_sizes(num_cams), cam_off(num_cams + 1, 0);
        for (int i = 0; i < num_cams; ++i) {
            cam_sizes[i] = (i % 2 == 0) ? 6 : 9;
            cam_off[i + 1] = cam_off[i] + cam_sizes[i];
        }
        int n_b = cam_off[num_cams], n_c = num_pts * 3;
        std::vector<std::vector<int>> cam_obs(num_cams), pt_obs(num_pts);
        for (int p = 0; p < num_pts; ++p) {
            int base = (int)((int64_t)p * num_cams / num_pts);
            for (int k = 0; k < obs_per_pt; ++k) {
                int c = (base + k) % num_cams;
                cam_obs[c].push_back(p);
            }
        }
        for (int c = 0; c < num_cams; ++c) {
            std::sort(cam_obs[c].begin(), cam_obs[c].end());
            cam_obs[c].erase(std::unique(cam_obs[c].begin(), cam_obs[c].end()), cam_obs[c].end());
            for (int p : cam_obs[c]) pt_obs[p].push_back(c);
        }

        HostCsr<T> E;
        E.m = n_b; E.n = n_c;
        E.rp.reserve(n_b + 1); E.rp.push_back(0);
        uint64_t seed = 1000;
        for (int c = 0; c < num_cams; ++c) {
            int rs = cam_sizes[c];
            std::vector<std::vector<T>> rvals(rs);
            std::vector<int> rcols;
            rcols.reserve(cam_obs[c].size() * 3);
            for (int p : cam_obs[c]) {
                for (int lc = 0; lc < 3; ++lc) rcols.push_back(p * 3 + lc);
                for (int lr = 0; lr < rs; ++lr)
                    for (int lc = 0; lc < 3; ++lc) { seed += 1; rvals[lr].push_back(T(0.15 * det_val(seed))); }
            }
            for (int lr = 0; lr < rs; ++lr) {
                E.ci.insert(E.ci.end(), rcols.begin(), rcols.end());
                E.vals.insert(E.vals.end(), rvals[lr].begin(), rvals[lr].end());
                E.rp.push_back((int)E.ci.size());
            }
        }
        HostCsr<T> ET = transpose_csr(E);
        int nnz = E.nnz();

        int *d_rp, *d_ci, *d_trp, *d_tci;
        T *d_v, *d_tv, *d_xc, *d_xb, *d_yb, *d_yc;
        CHECK_CUDA(cudaMalloc(&d_rp, (n_b + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n_c + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tv, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_xc, (size_t)n_c * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_xb, (size_t)n_b * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_yb, (size_t)n_b * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_yc, (size_t)n_c * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, E.rp.data(), (n_b + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, E.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, E.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trp, ET.rp.data(), (n_c + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tci, ET.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tv, ET.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> ones_c(n_c, T(1)), ones_b(n_b, T(1));
        CHECK_CUDA(cudaMemcpy(d_xc, ones_c.data(), (size_t)n_c * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_xb, ones_b.data(), (size_t)n_b * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matE, matET;
        cusparseDnVecDescr_t vxc, vxb, vyb, vyc;
        CHECK_CUSPARSE(cusparseCreateCsr(&matE, n_b, n_c, nnz, d_rp, d_ci, d_v,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateCsr(&matET, n_c, n_b, nnz, d_trp, d_tci, d_tv,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vxc, n_c, d_xc, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vxb, n_b, d_xb, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vyb, n_b, d_yb, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vyc, n_c, d_yc, Traits<T>::REAL_TYPE));
        T one = T(1), zero = T(0);
        size_t b1 = 0, b2 = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vxc, &zero, vyb,
                                               Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &b1));
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vxb, &zero, vyc,
                                               Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &b2));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max<size_t>({b1, b2, 16})));
        CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vxc, &zero, vyb,
                                    Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vxb, &zero, vyc,
                                    Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_nt, t_t;
        for (int it = 0; it < 7; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vxc, &zero, vyb,
                                        Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_nt.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            auto t1 = std::chrono::steady_clock::now();
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vxb, &zero, vyc,
                                        Traits<T>::REAL_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
        }
        double mnt = median_ms(t_nt), mt = median_ms(t_t);
        double bytes = (double)nnz * (sizeof(T) + sizeof(int)) + (double)(n_b + n_c) * sizeof(T);
        printf("[T7 CUDA BA-2000x100K %s] cuSPARSE CSR SpMV (%dx%d, %d nnz): NoTrans=%.3f ms (%.1f GB/s) | Trans=%.3f ms (%.1f GB/s)\n",
               Traits<T>::NAME, n_b, n_c, nnz, mnt, bytes / (mnt * 1e6), mt, bytes / (mt * 1e6));

        cudaFree(d_buf); cusparseDestroyDnVec(vyc); cusparseDestroyDnVec(vyb);
        cusparseDestroyDnVec(vxb); cusparseDestroyDnVec(vxc);
        cusparseDestroySpMat(matET); cusparseDestroySpMat(matE);
        cudaFree(d_yc); cudaFree(d_yb); cudaFree(d_xb); cudaFree(d_xc);
        cudaFree(d_tv); cudaFree(d_tci); cudaFree(d_trp);
        cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);

        // Schur pattern S for cuDSS SPD
        std::vector<std::set<int>> cam_adj(num_cams);
        for (int c = 0; c < num_cams; ++c) cam_adj[c].insert(c);
        for (int p = 0; p < num_pts; ++p)
            for (int c1 : pt_obs[p])
                for (int c2 : pt_obs[p]) cam_adj[c1].insert(c2);
        HostCsr<T> S;
        S.m = S.n = n_b;
        S.rp.reserve(n_b + 1); S.rp.push_back(0);
        for (int c1 = 0; c1 < num_cams; ++c1) {
            for (int lr = 0; lr < cam_sizes[c1]; ++lr) {
                int row = cam_off[c1] + lr;
                for (int c2 : cam_adj[c1]) {
                    for (int lc = 0; lc < cam_sizes[c2]; ++lc) {
                        int col = cam_off[c2] + lc;
                        S.ci.push_back(col);
                        S.vals.push_back((row == col) ? T(50.0) : T(-0.01));
                    }
                }
                S.rp.push_back((int)S.ci.size());
            }
        }
        bench_cudss_direct<T>(cudss, "[T7 CUDA BA-2000x100K] cuDSS SPARSE_SCHUR", S, CUDSS_MTYPE_SPD, false);
    }

    // 1b. cuSOLVER geqrf 4096x4096 (unpivoted ceiling for geqp3) & gesvd+gemv 4096x2048 (gelsd ref)
    {
        int m = 4096, n = 4096;
        auto ah = make_dense_ls_host<T>(m, n, 42);
        T *d_A0, *d_A, *d_tau, *d_work;
        int *d_info, lwork = 0;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, ah.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSOLVER(Traits<T>::geqrf_buf(sol, m, n, d_A, m, &lwork));
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)std::max(lwork, 1) * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::geqrf(sol, m, n, d_A, m, d_tau, d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ts;
        for (int r = 0; r < 3; ++r) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::geqrf(sol, m, n, d_A, m, d_tau, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T7 CUDA geqrf 4096x4096 %s] %.2f ms (unpivoted ceiling)\n", Traits<T>::NAME, median_ms(ts));
        cudaFree(d_work); cudaFree(d_info); cudaFree(d_tau); cudaFree(d_A); cudaFree(d_A0);
    }

    {
        int m = 4096, n = 2048;
        auto ah = make_dense_ls_host<T>(m, n, 77);
        std::vector<T> bh(m);
        for (int i = 0; i < m; ++i) bh[i] = T(det_val(900ULL + i));
        T *d_A0, *d_A, *d_S, *d_U, *d_VT, *d_b, *d_t, *d_x, *d_work, *d_rwork;
        int *d_info, lwork = 0;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_S, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_VT, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_t, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, ah.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, bh.data(), m * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSOLVER(Traits<T>::gesvd_buf(sol, m, n, &lwork));
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)std::max(lwork, 1) * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)n * sizeof(T)));
        auto run_once = [&]() {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(Traits<T>::gesvd(sol, 'S', 'S', m, n, d_A, m, d_S, d_U, m, d_VT, n, d_work, lwork, d_rwork, d_info));
            CHECK_CUBLAS(Traits<T>::gemv(cublas, CUBLAS_OP_T, m, n, T(1), d_U, m, d_b, T(0), d_t));
            CHECK_CUBLAS(Traits<T>::gemv(cublas, CUBLAS_OP_T, n, n, T(1), d_VT, n, d_t, T(0), d_x));
        };
        run_once();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ts;
        for (int r = 0; r < 2; ++r) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T7 CUDA gesvd+gemv 4096x2048 %s] %.2f ms\n", Traits<T>::NAME, median_ms(ts));
        cudaFree(d_rwork); cudaFree(d_work); cudaFree(d_info); cudaFree(d_x); cudaFree(d_t);
        cudaFree(d_b); cudaFree(d_VT); cudaFree(d_U); cudaFree(d_S); cudaFree(d_A); cudaFree(d_A0);
    }

    // 1c. cuDSS SparseLdlt & SparseLu IR reference on 512^2 & 32^3
    bench_cudss_direct<T>(cudss, "[T7 CUDA IR] cuDSS 2D indef 512^2", build_indefinite_2d<T>(512), CUDSS_MTYPE_SYMMETRIC, false);
    bench_cudss_direct<T>(cudss, "[T7 CUDA IR] cuDSS 3D indef 32^3 ", build_indefinite_3d<T>(32), CUDSS_MTYPE_SYMMETRIC, false);
    bench_cudss_direct<T>(cudss, "[T7 CUDA IR] cuDSS 2D CD 512^2   ", build_cd_2d_ir<T>(512), CUDSS_MTYPE_GENERAL, false);
    bench_cudss_direct<T>(cudss, "[T7 CUDA IR] cuDSS 3D CD 32^3    ", build_cd_3d_ir<T>(32), CUDSS_MTYPE_GENERAL, false);
}

// ============================================================================
// Section 2 — BSR/AMG Scale Baselines (BSR SpMM 512^2, 2D 1024^2 & 3D 80^3)
// ============================================================================

template <typename T>
static void bench_bsr_amg_cuda(cublasHandle_t cublas, cusparseHandle_t sp, cudssHandle_t cudss) {
    printf("\n=== [CUDA Baseline BSR/AMG Scale (%s)] ===\n", Traits<T>::NAME);

    // 2a. BSR SpMM 512x512 block grid (b = 3, 4; nrhs = 8, 32)
    int g = 512, mb = g * g;
    cusparseMatDescr_t descr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr));
    CHECK_CUSPARSE(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));

    for (int b : {3, 4}) {
        int b2 = b * b, n = mb * b;
        std::vector<T> k_off(b2, T(0)), k_diag(b2, T(0));
        for (int r = 0; r < b; ++r)
            for (int c = 0; c < b; ++c) {
                k_off[r * b + c] = (r == c) ? T(-1.0) : T(-0.08 / b);
                k_diag[r * b + c] = (r == c) ? T(4.5 + 0.1 * r) : T(0.25 / b);
            }
        std::vector<int> rp, ci;
        std::vector<T> vals;
        rp.reserve(mb + 1); ci.reserve(5 * mb); vals.reserve((size_t)5 * mb * b2);
        rp.push_back(0);
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = y * g + x;
                if (y > 0) { ci.push_back(u - g); vals.insert(vals.end(), k_off.begin(), k_off.end()); }
                if (x > 0) { ci.push_back(u - 1); vals.insert(vals.end(), k_off.begin(), k_off.end()); }
                ci.push_back(u); vals.insert(vals.end(), k_diag.begin(), k_diag.end());
                if (x + 1 < g) { ci.push_back(u + 1); vals.insert(vals.end(), k_off.begin(), k_off.end()); }
                if (y + 1 < g) { ci.push_back(u + g); vals.insert(vals.end(), k_off.begin(), k_off.end()); }
                rp.push_back((int)ci.size());
            }
        }
        int nnzb = (int)ci.size();
        int *d_rp, *d_ci;
        T *d_val;
        CHECK_CUDA(cudaMalloc(&d_rp, (mb + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnzb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (mb + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnzb * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, vals.data(), vals.size() * sizeof(T), cudaMemcpyHostToDevice));

        for (int nrhs : {8, 32}) {
            std::vector<T> hb((size_t)n * nrhs);
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = T(det_val(10000ULL + i));
            T *d_B, *d_C;
            CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * nrhs * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_C, (size_t)n * nrhs * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_B, hb.data(), (size_t)n * nrhs * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUSPARSE(Traits<T>::bsrmm(sp, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, mb, nnzb, T(1),
                                            descr, d_val, d_rp, d_ci, b, d_B, n, T(0), d_C, n));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> ts;
            for (int r = 0; r < 7; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUSPARSE(Traits<T>::bsrmm(sp, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, mb, nnzb, T(1),
                                                descr, d_val, d_rp, d_ci, b, d_B, n, T(0), d_C, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            double ms = median_ms(ts);
            double flops = 2.0 * (double)nnzb * b2 * nrhs;
            printf("[T8 CUDA bsrmm 512^2 b=%d nrhs=%2d %s] %.3f ms (%.1f GF/s)\n",
                   b, nrhs, Traits<T>::NAME, ms, flops / (ms * 1e6));
            cudaFree(d_C); cudaFree(d_B);
        }
        cudaFree(d_val); cudaFree(d_ci); cudaFree(d_rp);
    }
    cusparseDestroyMatDescr(descr);

    // 2b. 2D Poisson 1024^2 (1,048,576) & 3D Poisson 80^3 (512,000): cuDSS SPD + cuSPARSE IC(0)-PCG
    double rtol = (sizeof(T) == 8) ? 1e-8 : 1e-5;
    {
        auto a2d = build_poisson_2d<T>(1024);
        bench_cudss_direct<T>(cudss, "[T8 CUDA 2D 1024^2] cuDSS SPD", a2d, CUDSS_MTYPE_SPD, true);
        bench_cusparse_ic0_pcg<T>(cublas, sp, "[T8 CUDA 2D 1024^2] cuSPARSE IC0-PCG", a2d, rtol, 1500, 42ULL);
    }
    {
        auto a3d = build_poisson_3d<T>(80);
        bench_cudss_direct<T>(cudss, "[T8 CUDA 3D 80^3  ] cuDSS SPD", a3d, CUDSS_MTYPE_SPD, true);
        bench_cusparse_ic0_pcg<T>(cublas, sp, "[T8 CUDA 3D 80^3  ] cuSPARSE IC0-PCG", a3d, rtol, 500, 42ULL);
    }
}

// ============================================================================
// Section 3 — Spectral Scale Baselines (rSVD 500Kx100K & 8192x4096)
// ============================================================================

template <typename T>
static void gpu_thin_qr(cusolverDnHandle_t sol, int m, int l, T* d_A, T* d_tau, T* d_work, int lwork, int* d_info) {
    CHECK_CUSOLVER(Traits<T>::geqrf(sol, m, l, d_A, m, d_tau, d_work, lwork, d_info));
    CHECK_CUSOLVER(Traits<T>::orgqr(sol, m, l, l, d_A, m, d_tau, d_work, lwork, d_info));
}

template <typename T>
static void bench_spectral_cuda(cublasHandle_t cublas, cusparseHandle_t sp, cusolverDnHandle_t sol) {
    printf("\n=== [CUDA Baseline Spectral Scale (%s)] ===\n", Traits<T>::NAME);
    int p = 10, q = 2;

    // 3a. Sparse rSVD 500,000 x 100,000 (16 nnz/row, 8.0M nnz)
    {
        int m = 500000, n = 100000, nnz_per_row = 16;
        HostCsr<T> a;
        a.m = m; a.n = n;
        a.rp.reserve(m + 1); a.ci.reserve((size_t)m * nnz_per_row); a.vals.reserve((size_t)m * nnz_per_row);
        a.rp.push_back(0);
        std::vector<int> rcols;
        rcols.reserve(nnz_per_row);
        for (int i = 0; i < m; ++i) {
            rcols.clear();
            uint64_t s = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 17ULL;
            while ((int)rcols.size() < nnz_per_row) {
                s = splitmix64(s);
                int c = (int)(s % (uint64_t)n);
                if (std::find(rcols.begin(), rcols.end(), c) == rcols.end()) rcols.push_back(c);
            }
            std::sort(rcols.begin(), rcols.end());
            double pi = (double)i * 0.0013;
            for (int idx = 0; idx < nnz_per_row; ++idx) {
                int c = rcols[idx];
                double pc = (double)c * 0.0029;
                double lr = std::sin(pi) * std::cos(pc) + 0.6 * std::cos(2 * pi) * std::sin(2 * pc)
                            + 0.35 * std::sin(3 * pi) * std::sin(3 * pc) + 0.2 * std::cos(5 * pi) * std::cos(5 * pc);
                double noise = 0.05 * det_val((uint64_t)i * nnz_per_row + idx + 101ULL);
                a.ci.push_back(c);
                a.vals.push_back(T(lr + noise));
            }
            a.rp.push_back((int)a.ci.size());
        }
        HostCsr<T> at = transpose_csr(a);
        int nnz = a.nnz();

        int *d_rp, *d_ci, *d_trp, *d_tci, *d_info;
        T *d_v, *d_tv;
        CHECK_CUDA(cudaMalloc(&d_rp, (m + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tv, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, a.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trp, at.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tci, at.ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tv, at.vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t spA, spAT;
        CHECK_CUSPARSE(cusparseCreateCsr(&spA, m, n, nnz, d_rp, d_ci, d_v,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateCsr(&spAT, n, m, nnz, d_trp, d_tci, d_tv,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Traits<T>::REAL_TYPE));

        for (int k : {16, 32}) {
            int l = k + p;
            std::vector<T> h_omega((size_t)n * l);
            for (size_t i = 0; i < h_omega.size(); ++i) h_omega[i] = T(det_gauss(i + 99));
            T *d_Omega, *d_Y, *d_Z, *d_S, *d_Uhat, *d_VT, *d_U, *d_tau;
            CHECK_CUDA(cudaMalloc(&d_Omega, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Y, (size_t)m * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Z, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_S, l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Uhat, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_VT, (size_t)l * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * k * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, l * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_Omega, h_omega.data(), (size_t)n * l * sizeof(T), cudaMemcpyHostToDevice));

            cusparseDnMatDescr_t dnOmega, dnY, dnZ;
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnOmega, n, l, n, d_Omega, Traits<T>::REAL_TYPE, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnY, m, l, m, d_Y, Traits<T>::REAL_TYPE, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnZ, n, l, n, d_Z, Traits<T>::REAL_TYPE, CUSPARSE_ORDER_COL));
            T alpha = T(1), beta = T(0);
            size_t b1 = 0, b2 = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                   &alpha, spA, dnOmega, &beta, dnY, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, &b1));
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                   &alpha, spAT, dnY, &beta, dnZ, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, &b2));
            void* d_spmm_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_spmm_buf, std::max<size_t>({b1, b2, 16})));

            int lw1 = 0, lw2 = 0, lw3 = 0, lw4 = 0, lw5 = 0;
            CHECK_CUSOLVER(Traits<T>::geqrf_buf(sol, m, l, d_Y, m, &lw1));
            CHECK_CUSOLVER(Traits<T>::orgqr_buf(sol, m, l, l, d_Y, m, d_tau, &lw2));
            CHECK_CUSOLVER(Traits<T>::geqrf_buf(sol, n, l, d_Z, n, &lw3));
            CHECK_CUSOLVER(Traits<T>::orgqr_buf(sol, n, l, l, d_Z, n, d_tau, &lw4));
            CHECK_CUSOLVER(Traits<T>::gesvd_buf(sol, n, l, &lw5));
            int lwork = std::max({lw1, lw2, lw3, lw4, lw5, 16});
            T *d_work, *d_rwork;
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)std::max(l, 16) * sizeof(T)));

            auto run_once = [&]() {
                CHECK_CUSPARSE(cusparseDnMatSetValues(dnOmega, d_Omega));
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            &alpha, spA, dnOmega, &beta, dnY, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                gpu_thin_qr(sol, m, l, d_Y, d_tau, d_work, lwork, d_info);
                for (int pi = 0; pi < q; ++pi) {
                    CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                &alpha, spAT, dnY, &beta, dnZ, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                    gpu_thin_qr(sol, n, l, d_Z, d_tau, d_work, lwork, d_info);
                    CHECK_CUSPARSE(cusparseDnMatSetValues(dnOmega, d_Z));
                    CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                &alpha, spA, dnOmega, &beta, dnY, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                    gpu_thin_qr(sol, m, l, d_Y, d_tau, d_work, lwork, d_info);
                }
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            &alpha, spAT, dnY, &beta, dnZ, Traits<T>::REAL_TYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                CHECK_CUSOLVER(Traits<T>::gesvd(sol, 'S', 'S', n, l, d_Z, n, d_S, d_Uhat, n, d_VT, l, d_work, lwork, d_rwork, d_info));
                CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, m, k, l, T(1), d_Y, m, d_VT, l, T(0), d_U, m));
            };
            run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> ts;
            for (int r = 0; r < 3; ++r) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                run_once();
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            T s0 = T(0);
            CHECK_CUDA(cudaMemcpy(&s0, d_S, sizeof(T), cudaMemcpyDeviceToHost));
            printf("[T9 CUDA rsvd_csr   500Kx100K (8.0M nnz, k=%2d) %s] %7.2f ms (sigma0=%.3f)\n",
                   k, Traits<T>::NAME, median_ms(ts), (double)s0);

            cudaFree(d_rwork); cudaFree(d_work); cudaFree(d_spmm_buf);
            cusparseDestroyDnMat(dnZ); cusparseDestroyDnMat(dnY); cusparseDestroyDnMat(dnOmega);
            cudaFree(d_tau); cudaFree(d_U); cudaFree(d_VT); cudaFree(d_Uhat);
            cudaFree(d_S); cudaFree(d_Z); cudaFree(d_Y); cudaFree(d_Omega);
        }
        cusparseDestroySpMat(spAT); cusparseDestroySpMat(spA);
        cudaFree(d_info); cudaFree(d_tv); cudaFree(d_tci); cudaFree(d_trp);
        cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);
    }

    // 3b. Dense rSVD 8192 x 4096
    {
        int m = 8192, n = 4096;
        int r_rank = 12;
        std::vector<double> u_fac((size_t)m * r_rank), v_fac((size_t)n * r_rank);
        for (int p_i = 0; p_i < r_rank; ++p_i) {
            double sigma = 20.0 * std::pow(0.75, p_i);
            double scale = sigma / std::pow((double)m * n, 0.25);
            for (int i = 0; i < m; ++i) u_fac[(size_t)p_i * m + i] = scale * det_val((uint64_t)p_i * m + i + 1ULL);
            for (int j = 0; j < n; ++j) v_fac[(size_t)p_i * n + j] = det_val((uint64_t)p_i * n + j + 500000ULL);
        }
        std::vector<T> hA((size_t)m * n);
        for (int j = 0; j < n; ++j) {
            size_t coff = (size_t)j * m;
            for (int i = 0; i < m; ++i) {
                double acc = 0.0;
                for (int p_i = 0; p_i < r_rank; ++p_i) acc += u_fac[(size_t)p_i * m + i] * v_fac[(size_t)p_i * n + j];
                acc += 0.01 * det_val(coff + i + 9000000ULL);
                hA[coff + i] = T(acc);
            }
        }
        T* d_A = nullptr;
        int* d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A, hA.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));

        for (int k : {16, 32}) {
            int l = k + p;
            std::vector<T> h_omega((size_t)n * l);
            for (size_t i = 0; i < h_omega.size(); ++i) h_omega[i] = T(det_gauss(i + 99));
            T *d_Omega, *d_Y, *d_Z, *d_S, *d_Uhat, *d_VT, *d_U, *d_tau;
            CHECK_CUDA(cudaMalloc(&d_Omega, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Y, (size_t)m * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Z, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_S, l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Uhat, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_VT, (size_t)l * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * k * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, l * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_Omega, h_omega.data(), (size_t)n * l * sizeof(T), cudaMemcpyHostToDevice));

            int lw1 = 0, lw2 = 0, lw3 = 0, lw4 = 0, lw5 = 0;
            CHECK_CUSOLVER(Traits<T>::geqrf_buf(sol, m, l, d_Y, m, &lw1));
            CHECK_CUSOLVER(Traits<T>::orgqr_buf(sol, m, l, l, d_Y, m, d_tau, &lw2));
            CHECK_CUSOLVER(Traits<T>::geqrf_buf(sol, n, l, d_Z, n, &lw3));
            CHECK_CUSOLVER(Traits<T>::orgqr_buf(sol, n, l, l, d_Z, n, d_tau, &lw4));
            CHECK_CUSOLVER(Traits<T>::gesvd_buf(sol, n, l, &lw5));
            int lwork = std::max({lw1, lw2, lw3, lw4, lw5, 16});
            T *d_work, *d_rwork;
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)std::max(l, 16) * sizeof(T)));

            auto run_once = [&]() {
                CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, l, n, T(1), d_A, m, d_Omega, n, T(0), d_Y, m));
                gpu_thin_qr(sol, m, l, d_Y, d_tau, d_work, lwork, d_info);
                for (int pi = 0; pi < q; ++pi) {
                    CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, l, m, T(1), d_A, m, d_Y, m, T(0), d_Z, n));
                    gpu_thin_qr(sol, n, l, d_Z, d_tau, d_work, lwork, d_info);
                    CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, l, n, T(1), d_A, m, d_Z, n, T(0), d_Y, m));
                    gpu_thin_qr(sol, m, l, d_Y, d_tau, d_work, lwork, d_info);
                }
                CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, l, m, T(1), d_A, m, d_Y, m, T(0), d_Z, n));
                CHECK_CUSOLVER(Traits<T>::gesvd(sol, 'S', 'S', n, l, d_Z, n, d_S, d_Uhat, n, d_VT, l, d_work, lwork, d_rwork, d_info));
                CHECK_CUBLAS(Traits<T>::gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, m, k, l, T(1), d_Y, m, d_VT, l, T(0), d_U, m));
            };
            run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> ts;
            for (int r = 0; r < 5; ++r) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                run_once();
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            double ms = median_ms(ts);
            double flops = 6.0 * 2.0 * (double)m * n * l;
            T s0 = T(0);
            CHECK_CUDA(cudaMemcpy(&s0, d_S, sizeof(T), cudaMemcpyDeviceToHost));
            printf("[T9 CUDA rsvd_dense 8192x4096 (k=%2d) %s] %7.2f ms (%6.1f GF/s, sigma0=%.3f)\n",
                   k, Traits<T>::NAME, ms, flops / (ms * 1e6), (double)s0);

            cudaFree(d_rwork); cudaFree(d_work); cudaFree(d_tau); cudaFree(d_U);
            cudaFree(d_VT); cudaFree(d_Uhat); cudaFree(d_S); cudaFree(d_Z); cudaFree(d_Y); cudaFree(d_Omega);
        }
        cudaFree(d_info); cudaFree(d_A);
    }
}

// ============================================================================
// Section 4 — Preconditioners Scale Baselines (cuSPARSE IC0/ILU0 at 512^2, 64^3, 1024^2)
// ============================================================================

template <typename T>
static void bench_precond_cuda(cublasHandle_t cublas, cusparseHandle_t sp) {
    printf("\n=== [CUDA Baseline Precond Scale (%s)] ===\n", Traits<T>::NAME);
    double rtol = (sizeof(T) == 8) ? 1e-8 : 1e-4;
    bench_cusparse_ic0_pcg<T>(cublas, sp, "[T10 CUDA SPD 2D-512^2 ] cuSPARSE IC0", build_poisson_2d<T>(512), rtol, 2500, 1001ULL);
    bench_cusparse_ic0_pcg<T>(cublas, sp, "[T10 CUDA SPD 3D-64^3  ] cuSPARSE IC0", build_poisson_3d<T>(64), rtol, 2500, 1001ULL);
    bench_cusparse_ic0_pcg<T>(cublas, sp, "[T10 CUDA SPD 2D-1024^2] cuSPARSE IC0", build_poisson_2d<T>(1024), rtol, 2500, 1001ULL);
    bench_cusparse_ilu0_gmres<T>(cublas, sp, "[T10 CUDA NS  2D-512^2 ] cuSPARSE ILU0", build_conv_diff_2d_upwind<T>(512, 0.25, 0.15), rtol, 1500);
    bench_cusparse_ilu0_gmres<T>(cublas, sp, "[T10 CUDA NS  3D-64^3  ] cuSPARSE ILU0", build_conv_diff_3d_upwind<T>(64, 0.25, 0.15, 0.10), rtol, 1500);
}

// ============================================================================
// Section 5 — Dense Spectral & Rank Scale Baselines
// ============================================================================

template <typename T>
static void bench_dense_ext_cuda(cublasHandle_t cb, cusolverDnHandle_t cs) {
    printf("\n=== [CUDA Baseline Dense Ext Scale (%s)] ===\n", Traits<T>::NAME);

    // 5a. cusolverDnXgeev at n = 1024 (val & VR) and n = 2048 (val)
    cusolverDnParams_t params = nullptr;
    CHECK_CUSOLVER(cusolverDnCreateParams(&params));
    struct GeevCase { int n; int reps; bool do_vr; };
    for (GeevCase gc : {GeevCase{1024, 2, true}, GeevCase{2048, 1, false}}) {
        int n = gc.n;
        auto hA = make_nonsym_host<T>(n, 10000ULL + (uint64_t)n * 17ULL);
        T *d_A0, *d_A, *d_W, *d_VR;
        int *d_info;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_W, (size_t)2 * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_VR, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)n * n * sizeof(T), cudaMemcpyHostToDevice));

        auto bench_mode = [&](cusolverEigMode_t jobvr) -> double {
            size_t dev_bytes = 0, host_bytes = 0;
            CHECK_CUSOLVER(cusolverDnXgeev_bufferSize(
                cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n, Traits<T>::REAL_TYPE,
                d_A, (int64_t)n, Traits<T>::CPLX_TYPE, d_W, Traits<T>::REAL_TYPE, nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, (jobvr == CUSOLVER_EIG_MODE_VECTOR) ? d_VR : nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, &dev_bytes, &host_bytes));
            void* d_work = nullptr;
            if (dev_bytes > 0) CHECK_CUDA(cudaMalloc(&d_work, dev_bytes));
            std::vector<uint8_t> h_work(std::max<size_t>(host_bytes, 1));

            // Warmup
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(cusolverDnXgeev(
                cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n, Traits<T>::REAL_TYPE,
                d_A, (int64_t)n, Traits<T>::CPLX_TYPE, d_W, Traits<T>::REAL_TYPE, nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, (jobvr == CUSOLVER_EIG_MODE_VECTOR) ? d_VR : nullptr,
                (int64_t)n, Traits<T>::REAL_TYPE, d_work, dev_bytes, h_work.data(), host_bytes, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> ts;
            for (int r = 0; r < gc.reps; ++r) {
                CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUSOLVER(cusolverDnXgeev(
                    cs, params, CUSOLVER_EIG_MODE_NOVECTOR, jobvr, (int64_t)n, Traits<T>::REAL_TYPE,
                    d_A, (int64_t)n, Traits<T>::CPLX_TYPE, d_W, Traits<T>::REAL_TYPE, nullptr,
                    (int64_t)n, Traits<T>::REAL_TYPE, (jobvr == CUSOLVER_EIG_MODE_VECTOR) ? d_VR : nullptr,
                    (int64_t)n, Traits<T>::REAL_TYPE, d_work, dev_bytes, h_work.data(), host_bytes, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            if (d_work) cudaFree(d_work);
            return median_ms(ts);
        };

        double t_val = bench_mode(CUSOLVER_EIG_MODE_NOVECTOR);
        if (gc.do_vr) {
            double t_vr = bench_mode(CUSOLVER_EIG_MODE_VECTOR);
            printf("[T11 CUDA GEEV n=%4d %s] geev(val)=%8.2f ms | geev(VR)=%8.2f ms\n", n, Traits<T>::NAME, t_val, t_vr);
        } else {
            printf("[T11 CUDA GEEV n=%4d %s] geev(val)=%8.2f ms\n", n, Traits<T>::NAME, t_val);
        }
        cudaFree(d_info); cudaFree(d_VR); cudaFree(d_W); cudaFree(d_A); cudaFree(d_A0);
    }

    // 5b. sytrf + sytrs (n = 4096, 8192, nrhs = 64)
    int nrhs = 64;
    for (int n : {4096, 8192}) {
        int reps = (n <= 4096) ? 3 : 2;
        auto hA = make_kkt_indefinite_host<T>(n, 20000ULL + (uint64_t)n * 31ULL);
        std::vector<T> hB((size_t)n * nrhs);
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = T(det_val(25000ULL + i));
        T *d_A0, *d_A, *d_B0, *d_B, *d_work;
        int *d_ipiv, *d_info, lwork = 0;
        int64_t *d_ipiv64;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_B0, (size_t)n * nrhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * nrhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ipiv, n * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ipiv64, n * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)n * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B0, hB.data(), (size_t)n * nrhs * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSOLVER(Traits<T>::sytrf_buf(cs, n, d_A, n, &lwork));
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)std::max(lwork, 1) * sizeof(T)));

        size_t s_dev = 0, s_host = 0;
        CHECK_CUSOLVER(cusolverDnXsytrs_bufferSize(cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs,
                                                   Traits<T>::REAL_TYPE, d_A, (int64_t)n, d_ipiv64,
                                                   Traits<T>::REAL_TYPE, d_B, (int64_t)n, &s_dev, &s_host));
        void* d_swork = nullptr;
        if (s_dev > 0) CHECK_CUDA(cudaMalloc(&d_swork, s_dev));
        std::vector<uint8_t> h_swork(std::max<size_t>(s_host, 1));

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::sytrf(cs, CUBLAS_FILL_MODE_LOWER, n, d_A, n, d_ipiv, d_work, lwork, d_info));
        std::vector<int> h_ipiv(n);
        std::vector<int64_t> h_ipiv64(n);
        CHECK_CUDA(cudaMemcpy(h_ipiv.data(), d_ipiv, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) h_ipiv64[i] = h_ipiv[i];
        CHECK_CUDA(cudaMemcpy(d_ipiv64, h_ipiv64.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, d_B0, (size_t)n * nrhs * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnXsytrs(cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs,
                                        Traits<T>::REAL_TYPE, d_A, (int64_t)n, d_ipiv64,
                                        Traits<T>::REAL_TYPE, d_B, (int64_t)n, d_swork, s_dev,
                                        h_swork.data(), s_host, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_fac, t_sol;
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::sytrf(cs, CUBLAS_FILL_MODE_LOWER, n, d_A, n, d_ipiv, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_fac.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_B, d_B0, (size_t)n * nrhs * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(cusolverDnXsytrs(cs, CUBLAS_FILL_MODE_LOWER, (int64_t)n, (int64_t)nrhs,
                                            Traits<T>::REAL_TYPE, d_A, (int64_t)n, d_ipiv64,
                                            Traits<T>::REAL_TYPE, d_B, (int64_t)n, d_swork, s_dev,
                                            h_swork.data(), s_host, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_sol.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T11 CUDA SYTRF n=%4d %s] sytrf=%8.2f ms | sytrs(nrhs=%d)=%6.2f ms\n",
               n, Traits<T>::NAME, median_ms(t_fac), nrhs, median_ms(t_sol));
        if (d_swork) cudaFree(d_swork);
        cudaFree(d_work); cudaFree(d_info); cudaFree(d_ipiv64); cudaFree(d_ipiv);
        cudaFree(d_B); cudaFree(d_B0); cudaFree(d_A); cudaFree(d_A0);
    }

    // 5c. Full Refactorization Baseline (potrf & geqrf) at n = 4096, 8192
    for (int n : {4096, 8192}) {
        int reps = (n <= 4096) ? 3 : 2;
        auto hA = make_spd_host<T>(n, 30000ULL + (uint64_t)n * 13ULL);
        T *d_A0, *d_A, *d_tau, *d_work;
        int *d_info, lw1 = 0, lw2 = 0;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)n * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSOLVER(Traits<T>::potrf_buf(cs, CUBLAS_FILL_MODE_LOWER, n, d_A, n, &lw1));
        CHECK_CUSOLVER(Traits<T>::geqrf_buf(cs, n, n, d_A, n, &lw2));
        int lwork = std::max({lw1, lw2, 1});
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::potrf(cs, CUBLAS_FILL_MODE_LOWER, n, d_A, n, d_work, lwork, d_info));
        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::geqrf(cs, n, n, d_A, n, d_tau, d_work, lwork, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_p, t_q;
        for (int r = 0; r < reps; ++r) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::potrf(cs, CUBLAS_FILL_MODE_LOWER, n, d_A, n, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_p.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::geqrf(cs, n, n, d_A, n, d_tau, d_work, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_q.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T11 CUDA RANK  n=%4d %s] potrf=%7.2f ms | geqrf=%7.2f ms\n", n, Traits<T>::NAME, median_ms(t_p), median_ms(t_q));
        cudaFree(d_work); cudaFree(d_info); cudaFree(d_tau); cudaFree(d_A); cudaFree(d_A0);
    }

    // 5d. Variable-Size Batched: 10,000x(4..64) and 2,000x(24..128)
    struct VbatCfg { const char* label; int batch; int table[8]; int nrhs_trsm; };
    VbatCfg vcfgs[2] = {
        {"10000x(4..64) ", 10000, {4, 8, 12, 16, 24, 32, 48, 64}, 16},
        {"2000x(24..128)", 2000,  {24, 32, 48, 64, 80, 96, 112, 128}, 32},
    };
    for (const auto& vc : vcfgs) {
        int batch = vc.batch, nrhs_t = vc.nrhs_trsm;
        std::vector<int> group_indices[8];
        for (int bi = 0; bi < batch; ++bi) group_indices[bi % 8].push_back(bi);

        size_t tot_sq = 0, tot_rhs = 0, tot_tau = 0;
        std::vector<size_t> off_sq(batch), off_rhs(batch), off_tau(batch);
        std::vector<T> h_spd, h_gen, h_bsq, h_brhs, h_csq;
        for (int g = 0; g < 8; ++g) {
            int s = vc.table[g];
            for (int bi : group_indices[g]) {
                off_sq[bi] = tot_sq; off_rhs[bi] = tot_rhs; off_tau[bi] = tot_tau;
                auto spd = make_spd_host<T>(s, 40000ULL + (uint64_t)bi * 131ULL);
                auto gen = make_nonsym_host<T>(s, 50000ULL + (uint64_t)bi * 137ULL);
                h_spd.insert(h_spd.end(), spd.begin(), spd.end());
                h_gen.insert(h_gen.end(), gen.begin(), gen.end());
                for (int i = 0; i < s * s; ++i)
                    h_bsq.push_back(T(det_val(60000ULL + (uint64_t)bi * 16384ULL + i)));
                for (int i = 0; i < s * nrhs_t; ++i)
                    h_brhs.push_back(T(det_val(70000ULL + (uint64_t)bi * 4096ULL + i)));
                tot_sq += (size_t)s * s; tot_rhs += (size_t)s * nrhs_t; tot_tau += (size_t)s;
            }
        }
        h_csq.assign(tot_sq, T(0));

        T *d_spd0, *d_spd, *d_l, *d_gen0, *d_gen, *d_bsq, *d_brhs0, *d_brhs, *d_csq, *d_tau;
        int *d_ipiv, *d_info;
        CHECK_CUDA(cudaMalloc(&d_spd0, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_spd, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_l, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen0, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_bsq, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_brhs0, tot_rhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_brhs, tot_rhs * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_csq, tot_sq * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, tot_tau * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ipiv, tot_tau * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_info, batch * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_spd0, h_spd.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gen0, h_gen.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bsq, h_bsq.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_brhs0, h_brhs.data(), tot_rhs * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_csq, h_csq.data(), tot_sq * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T*> hp_spd(batch), hp_l(batch), hp_gen(batch), hp_bsq(batch), hp_brhs(batch), hp_csq(batch), hp_tau(batch);
        int g_off[8], g_sz[8], cur = 0;
        for (int g = 0; g < 8; ++g) {
            g_off[g] = cur; g_sz[g] = (int)group_indices[g].size();
            for (int bi : group_indices[g]) {
                hp_spd[cur] = d_spd + off_sq[bi]; hp_l[cur] = d_l + off_sq[bi];
                hp_gen[cur] = d_gen + off_sq[bi]; hp_bsq[cur] = d_bsq + off_sq[bi];
                hp_brhs[cur] = d_brhs + off_rhs[bi]; hp_csq[cur] = d_csq + off_sq[bi];
                hp_tau[cur] = d_tau + off_tau[bi];
                ++cur;
            }
        }
        T **dp_spd, **dp_l, **dp_gen, **dp_bsq, **dp_brhs, **dp_csq, **dp_tau;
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

        CHECK_CUDA(cudaMemcpy(d_l, d_spd0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int g = 0; g < 8; ++g)
            CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, vc.table[g],
                                                    dp_l + g_off[g], vc.table[g], d_info + g_off[g], g_sz[g]));
        CHECK_CUDA(cudaDeviceSynchronize());

        cublasOperation_t ops_n[8]; int m_a[8], n_a[8], k_a[8], ld_a[8]; T al_a[8], be_a[8];
        for (int g = 0; g < 8; ++g) {
            ops_n[g] = CUBLAS_OP_N; m_a[g] = n_a[g] = k_a[g] = ld_a[g] = vc.table[g];
            al_a[g] = T(1); be_a[g] = T(0);
        }
        T one = T(1);

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(Traits<T>::gemm_grouped(cb, ops_n, ops_n, m_a, n_a, k_a, al_a, dp_gen, ld_a, dp_bsq, ld_a, be_a, dp_csq, ld_a, 8, g_sz));
        CHECK_CUDA(cudaMemcpy(d_brhs, d_brhs0, tot_rhs * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int g = 0; g < 8; ++g)
            CHECK_CUBLAS(Traits<T>::trsm_batched(cb, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                                 vc.table[g], nrhs_t, &one, dp_l + g_off[g], vc.table[g], dp_brhs + g_off[g], vc.table[g], g_sz[g]));
        CHECK_CUDA(cudaMemcpy(d_spd, d_spd0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int g = 0; g < 8; ++g)
            CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, vc.table[g], dp_spd + g_off[g], vc.table[g], d_info + g_off[g], g_sz[g]));
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        {
            int ioff = 0;
            for (int g = 0; g < 8; ++g) {
                CHECK_CUBLAS(Traits<T>::getrf_batched(cb, vc.table[g], dp_gen + g_off[g], vc.table[g], d_ipiv + ioff, d_info + g_off[g], g_sz[g]));
                ioff += g_sz[g] * vc.table[g];
            }
        }
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int g = 0; g < 8; ++g) {
            int ig = 0;
            CHECK_CUBLAS(Traits<T>::geqrf_batched(cb, vc.table[g], vc.table[g], dp_gen + g_off[g], vc.table[g], dp_tau + g_off[g], &ig, g_sz[g]));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_gemm, t_trsm, t_potrf, t_getrf, t_geqrf;
        for (int r = 0; r < 5; ++r) {
            CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUBLAS(Traits<T>::gemm_grouped(cb, ops_n, ops_n, m_a, n_a, k_a, al_a, dp_gen, ld_a, dp_bsq, ld_a, be_a, dp_csq, ld_a, 8, g_sz));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_gemm.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_brhs, d_brhs0, tot_rhs * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < 8; ++g)
                CHECK_CUBLAS(Traits<T>::trsm_batched(cb, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                                     vc.table[g], nrhs_t, &one, dp_l + g_off[g], vc.table[g], dp_brhs + g_off[g], vc.table[g], g_sz[g]));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_trsm.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_spd, d_spd0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < 8; ++g)
                CHECK_CUSOLVER(Traits<T>::potrf_batched(cs, CUBLAS_FILL_MODE_LOWER, vc.table[g], dp_spd + g_off[g], vc.table[g], d_info + g_off[g], g_sz[g]));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_potrf.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            int ioff = 0;
            for (int g = 0; g < 8; ++g) {
                CHECK_CUBLAS(Traits<T>::getrf_batched(cb, vc.table[g], dp_gen + g_off[g], vc.table[g], d_ipiv + ioff, d_info + g_off[g], g_sz[g]));
                ioff += g_sz[g] * vc.table[g];
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            t_getrf.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, tot_sq * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < 8; ++g) {
                int ig = 0;
                CHECK_CUBLAS(Traits<T>::geqrf_batched(cb, vc.table[g], vc.table[g], dp_gen + g_off[g], vc.table[g], dp_tau + g_off[g], &ig, g_sz[g]));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            t_geqrf.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T11 CUDA VBAT %s %s] gemm=%7.3f ms | trsm=%7.3f ms | potrf=%7.3f ms | getrf=%7.3f ms | geqrf=%7.3f ms\n",
               vc.label, Traits<T>::NAME, median_ms(t_gemm), median_ms(t_trsm), median_ms(t_potrf), median_ms(t_getrf), median_ms(t_geqrf));

        cudaFree(dp_tau); cudaFree(dp_csq); cudaFree(dp_brhs); cudaFree(dp_bsq);
        cudaFree(dp_gen); cudaFree(dp_l); cudaFree(dp_spd);
        cudaFree(d_info); cudaFree(d_ipiv); cudaFree(d_tau); cudaFree(d_csq);
        cudaFree(d_brhs); cudaFree(d_brhs0); cudaFree(d_bsq); cudaFree(d_gen);
        cudaFree(d_gen0); cudaFree(d_l); cudaFree(d_spd); cudaFree(d_spd0);
    }

    // 5e. Large Strided-Batched Spectral Solvers
    struct BSpecCase { int batch; int n; };
    for (BSpecCase bc : {BSpecCase{100000, 3}, BSpecCase{32768, 8}, BSpecCase{8192, 16}, BSpecCase{2048, 32}}) {
        int batch = bc.batch, n = bc.n;
        std::vector<T> h_sym((size_t)batch * n * n), h_gen((size_t)batch * n * n);
        for (int bi = 0; bi < batch; ++bi) {
            auto spd = make_spd_host<T>(n, 80000ULL + (uint64_t)bi * 97ULL);
            auto gen = make_nonsym_host<T>(n, 90000ULL + (uint64_t)bi * 101ULL);
            std::memcpy(&h_sym[(size_t)bi * n * n], spd.data(), (size_t)n * n * sizeof(T));
            std::memcpy(&h_gen[(size_t)bi * n * n], gen.data(), (size_t)n * n * sizeof(T));
        }
        T *d_sym0, *d_sym, *d_W, *d_gen0, *d_gen, *d_S, *d_U, *d_V;
        int *d_info;
        CHECK_CUDA(cudaMalloc(&d_sym0, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sym, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_W, (size_t)batch * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen0, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_gen, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_S, (size_t)batch * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_U, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_V, (size_t)batch * n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, batch * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_sym0, h_sym.data(), (size_t)batch * n * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gen0, h_gen.data(), (size_t)batch * n * n * sizeof(T), cudaMemcpyHostToDevice));

        syevjInfo_t sp_eig = nullptr;
        CHECK_CUSOLVER(cusolverDnCreateSyevjInfo(&sp_eig));
        CHECK_CUSOLVER(cusolverDnXsyevjSetTolerance(sp_eig, Traits<T>::TOL));
        CHECK_CUSOLVER(cusolverDnXsyevjSetMaxSweeps(sp_eig, 30));
        gesvdjInfo_t sp_svd = nullptr;
        CHECK_CUSOLVER(cusolverDnCreateGesvdjInfo(&sp_svd));
        CHECK_CUSOLVER(cusolverDnXgesvdjSetTolerance(sp_svd, Traits<T>::TOL));
        CHECK_CUSOLVER(cusolverDnXgesvdjSetMaxSweeps(sp_svd, 30));

        int lw_e = 0, lw_s = 0;
        CHECK_CUSOLVER(Traits<T>::syevj_batched_buf(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                                    n, d_sym, n, d_W, &lw_e, sp_eig, batch));
        CHECK_CUSOLVER(Traits<T>::gesvdj_batched_buf(cs, CUSOLVER_EIG_MODE_VECTOR, n, n, d_gen, n, d_S,
                                                     d_U, n, d_V, n, &lw_s, sp_svd, batch));
        T *d_we, *d_ws;
        CHECK_CUDA(cudaMalloc(&d_we, (size_t)std::max(lw_e, 1) * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ws, (size_t)std::max(lw_s, 1) * sizeof(T)));

        // Warmup
        CHECK_CUDA(cudaMemcpy(d_sym, d_sym0, (size_t)batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::syevj_batched(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                                n, d_sym, n, d_W, d_we, lw_e, d_info, sp_eig, batch));
        CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, (size_t)batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(Traits<T>::gesvdj_batched(cs, CUSOLVER_EIG_MODE_VECTOR, n, n, d_gen, n, d_S,
                                                 d_U, n, d_V, n, d_ws, lw_s, d_info, sp_svd, batch));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_e, t_s;
        for (int r = 0; r < 5; ++r) {
            CHECK_CUDA(cudaMemcpy(d_sym, d_sym0, (size_t)batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::syevj_batched(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                                    n, d_sym, n, d_W, d_we, lw_e, d_info, sp_eig, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_e.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            CHECK_CUDA(cudaMemcpy(d_gen, d_gen0, (size_t)batch * n * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(Traits<T>::gesvdj_batched(cs, CUSOLVER_EIG_MODE_VECTOR, n, n, d_gen, n, d_S,
                                                     d_U, n, d_V, n, d_ws, lw_s, d_info, sp_svd, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("[T11 CUDA BSPEC %6dx(%2dx%-2d) %s] syevjBatched=%7.3f ms | gesvdjBatched=%7.3f ms\n",
               batch, n, n, Traits<T>::NAME, median_ms(t_e), median_ms(t_s));

        cusolverDnDestroySyevjInfo(sp_eig); cusolverDnDestroyGesvdjInfo(sp_svd);
        cudaFree(d_ws); cudaFree(d_we); cudaFree(d_info); cudaFree(d_V); cudaFree(d_U); cudaFree(d_S);
        cudaFree(d_gen); cudaFree(d_gen0); cudaFree(d_W); cudaFree(d_sym); cudaFree(d_sym0);
    }

    cusolverDnDestroyParams(params);
}

template <typename T>
static void run_precision(cublasHandle_t cb, cusparseHandle_t sp, cusolverDnHandle_t cs, cudssHandle_t cudss) {
    if (!env_has_token("SCALE_PREC", Traits<T>::NAME)) return;
    printf("\n======================================================================\n");
    printf("  Native CUDA 12.8 + cuDSS 0.7.0 Scaled Solvers Baseline (%s)\n", Traits<T>::NAME);
    printf("======================================================================\n");
    if (env_has_token("SCALE_FILTER", "schur_ls")) bench_schur_ls_cuda<T>(cb, sp, cs, cudss);
    if (env_has_token("SCALE_FILTER", "bsr_amg")) bench_bsr_amg_cuda<T>(cb, sp, cudss);
    if (env_has_token("SCALE_FILTER", "spectral")) bench_spectral_cuda<T>(cb, sp, cs);
    if (env_has_token("SCALE_FILTER", "precond")) bench_precond_cuda<T>(cb, sp);
    if (env_has_token("SCALE_FILTER", "dense_ext")) bench_dense_ext_cuda<T>(cb, cs);
}

int main() {
    cublasHandle_t cb = nullptr;
    cusparseHandle_t sp = nullptr;
    cusolverDnHandle_t cs = nullptr;
    cudssHandle_t cudss = nullptr;
    CHECK_CUBLAS(cublasCreate(&cb));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&cs));
    CHECK_CUDSS(cudssCreate(&cudss));

    run_precision<double>(cb, sp, cs, cudss);
    run_precision<float>(cb, sp, cs, cudss);

    cudssDestroy(cudss);
    cusolverDnDestroy(cs);
    cusparseDestroy(sp);
    cublasDestroy(cb);
    return 0;
}
