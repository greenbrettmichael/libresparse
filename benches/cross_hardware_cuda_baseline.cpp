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
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const float* x, int incx, float* res) {
        return cublasSnrm2(h, n, x, incx, res);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                               const float* alpha, const float* a, int lda, const float* x,
                               int incx, const float* beta, float* y, int incy) {
        return cublasSgemv(h, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                               cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
                               const float* alpha, const float* a, int lda, float* b, int ldb) {
        return cublasStrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n, const float* alpha,
                                       const float* const* a, int lda, float* const* b, int ldb,
                                       int batch) {
        return cublasStrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t syevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                      cublasFillMode_t uplo, int n, const float* a, int lda,
                                      const float* w, int* lwork) {
        return cusolverDnSsyevd_bufferSize(h, jobz, uplo, n, a, lda, w, lwork);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo, int n, float* a, int lda, float* w,
                                  float* work, int lwork, int* info) {
        return cusolverDnSsyevd(h, jobz, uplo, n, a, lda, w, work, lwork, info);
    }
    static cusolverStatus_t sygvd_buf(cusolverDnHandle_t h, cusolverEigType_t itype,
                                      cusolverEigMode_t jobz, cublasFillMode_t uplo, int n,
                                      const float* a, int lda, const float* b, int ldb,
                                      const float* w, int* lwork) {
        return cusolverDnSsygvd_bufferSize(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork);
    }
    static cusolverStatus_t sygvd(cusolverDnHandle_t h, cusolverEigType_t itype,
                                  cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, float* a,
                                  int lda, float* b, int ldb, float* w, float* work, int lwork,
                                  int* info) {
        return cusolverDnSsygvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork) {
        return cusolverDnSgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m,
                                  int n, float* a, int lda, float* s, float* u, int ldu, float* vt,
                                  int ldvt, float* work, int lwork, float* rwork, int* info) {
        return cusolverDnSgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork,
                                rwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,
                                          float* a_arr[], int lda, int* info_arr, int batch) {
        return cusolverDnSpotrfBatched(h, uplo, n, a_arr, lda, info_arr, batch);
    }
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, float* const a_arr[], int lda,
                                        int* piv_arr, int* info_arr, int batch) {
        return cublasSgetrfBatched(h, n, a_arr, lda, piv_arr, info_arr, batch);
    }
    static cublasStatus_t getrs_batched(cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
                                        const float* const a_arr[], int lda, const int* piv_arr,
                                        float* const b_arr[], int ldb, int* info, int batch) {
        return cublasSgetrsBatched(h, trans, n, nrhs, a_arr, lda, piv_arr, b_arr, ldb, info, batch);
    }
    static cublasStatus_t geqrf_batched(cublasHandle_t h, int m, int n, float* const a_arr[],
                                        int lda, float* const tau_arr[], int* info, int batch) {
        return cublasSgeqrfBatched(h, m, n, a_arr, lda, tau_arr, info, batch);
    }
    static cublasStatus_t gels_batched(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                                       int nrhs, float* const a_arr[], int lda,
                                       float* const b_arr[], int ldb, int* info, int* dev_info_arr,
                                       int batch) {
        return cublasSgelsBatched(h, trans, m, n, nrhs, a_arr, lda, b_arr, ldb, info, dev_info_arr,
                                  batch);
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
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const double* x, int incx, double* res) {
        return cublasDnrm2(h, n, x, incx, res);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                               const double* alpha, const double* a, int lda, const double* x,
                               int incx, const double* beta, double* y, int incy) {
        return cublasDgemv(h, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                               cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
                               const double* alpha, const double* a, int lda, double* b, int ldb) {
        return cublasDtrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n, const double* alpha,
                                       const double* const* a, int lda, double* const* b, int ldb,
                                       int batch) {
        return cublasDtrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t syevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                      cublasFillMode_t uplo, int n, const double* a, int lda,
                                      const double* w, int* lwork) {
        return cusolverDnDsyevd_bufferSize(h, jobz, uplo, n, a, lda, w, lwork);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo, int n, double* a, int lda, double* w,
                                  double* work, int lwork, int* info) {
        return cusolverDnDsyevd(h, jobz, uplo, n, a, lda, w, work, lwork, info);
    }
    static cusolverStatus_t sygvd_buf(cusolverDnHandle_t h, cusolverEigType_t itype,
                                      cusolverEigMode_t jobz, cublasFillMode_t uplo, int n,
                                      const double* a, int lda, const double* b, int ldb,
                                      const double* w, int* lwork) {
        return cusolverDnDsygvd_bufferSize(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork);
    }
    static cusolverStatus_t sygvd(cusolverDnHandle_t h, cusolverEigType_t itype,
                                  cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, double* a,
                                  int lda, double* b, int ldb, double* w, double* work, int lwork,
                                  int* info) {
        return cusolverDnDsygvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork) {
        return cusolverDnDgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m,
                                  int n, double* a, int lda, double* s, double* u, int ldu,
                                  double* vt, int ldvt, double* work, int lwork, double* rwork,
                                  int* info) {
        return cusolverDnDgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork,
                                rwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,
                                          double* a_arr[], int lda, int* info_arr, int batch) {
        return cusolverDnDpotrfBatched(h, uplo, n, a_arr, lda, info_arr, batch);
    }
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, double* const a_arr[], int lda,
                                        int* piv_arr, int* info_arr, int batch) {
        return cublasDgetrfBatched(h, n, a_arr, lda, piv_arr, info_arr, batch);
    }
    static cublasStatus_t getrs_batched(cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
                                        const double* const a_arr[], int lda, const int* piv_arr,
                                        double* const b_arr[], int ldb, int* info, int batch) {
        return cublasDgetrsBatched(h, trans, n, nrhs, a_arr, lda, piv_arr, b_arr, ldb, info, batch);
    }
    static cublasStatus_t geqrf_batched(cublasHandle_t h, int m, int n, double* const a_arr[],
                                        int lda, double* const tau_arr[], int* info, int batch) {
        return cublasDgeqrfBatched(h, m, n, a_arr, lda, tau_arr, info, batch);
    }
    static cublasStatus_t gels_batched(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                                       int nrhs, double* const a_arr[], int lda,
                                       double* const b_arr[], int ldb, int* info, int* dev_info_arr,
                                       int batch) {
        return cublasDgelsBatched(h, trans, m, n, nrhs, a_arr, lda, b_arr, ldb, info, dev_info_arr,
                                  batch);
    }
};

template <typename T>
static T* cuda_alloc_copy(const std::vector<T>& h) {
    T* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static T** cuda_make_ptr_array(T* base, size_t stride, int batch) {
    std::vector<T*> ptrs(static_cast<size_t>(batch));
    for (int i = 0; i < batch; ++i) ptrs[static_cast<size_t>(i)] = base + static_cast<size_t>(i) * stride;
    T** d_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ptrs, static_cast<size_t>(batch) * sizeof(T*)));
    CHECK_CUDA(cudaMemcpy(d_ptrs, ptrs.data(), static_cast<size_t>(batch) * sizeof(T*),
                          cudaMemcpyHostToDevice));
    return d_ptrs;
}

static inline uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | frac);
}

static inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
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
    if (!cli.run_core()) return;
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

template <typename T>
static void run_cuda_deep_precision(cublasHandle_t blas, cusparseHandle_t sp,
                                    cusolverDnHandle_t sol, const CliArgs& cli,
                                    ResultTable& table) {
    if (!cli.run_deep()) return;
    using Tr = CudaTraits<T>;
    using Clock = std::chrono::steady_clock;
    const std::string prec = Tr::prec;
    const int iters_fast = 7;
    const int iters_heavy = 5;
    const int iters_slow = 3;
    const T one = static_cast<T>(1.0);
    const T zero = static_cast<T>(0.0);

    // 1. blas1_axpy_16m
    if (cli.should_run("blas1_axpy_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x_h(n), y_h(n);
            for (int i = 0; i < n; ++i) {
                x_h[i] = static_cast<T>((i % 97) * 0.01);
                y_h[i] = static_cast<T>((i % 89) * 0.01);
            }
            T* d_x = cuda_alloc_copy(x_h);
            T* d_y = cuda_alloc_copy(y_h);
            const T alpha = static_cast<T>(1.25);
            CHECK_CUBLAS(Tr::axpy(blas, n, &alpha, d_x, 1, d_y, 1));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::axpy(blas, n, &alpha, d_x, 1, d_y, 1));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_x);
            cudaFree(d_y);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (3.0 * double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_axpy_16m", prec, cell);
    }

    // 2. blas1_nrm2_16m
    if (cli.should_run("blas1_nrm2_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x_h(n);
            for (int i = 0; i < n; ++i) x_h[i] = static_cast<T>((i % 97) * 0.01);
            T* d_x = cuda_alloc_copy(x_h);
            T res = 0;
            CHECK_CUBLAS(Tr::nrm2(blas, n, d_x, 1, &res));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::nrm2(blas, n, d_x, 1, &res));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_x);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_nrm2_16m", prec, cell);
    }

    // 3. blas2_gemv_4096
    if (cli.should_run("blas2_gemv_4096")) {
        auto cell = guarded([&]() {
            const int n = 4096;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 7);
            auto x_h = cross_hw::make_nonsym_dense<T>(n, 1, 8);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_x = cuda_alloc_copy(x_h);
            T* d_y = nullptr;
            CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUBLAS(Tr::gemv(blas, CUBLAS_OP_N, n, n, &one, d_a, n, d_x, 1, &zero, d_y, 1));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(
                    Tr::gemv(blas, CUBLAS_OP_N, n, n, &one, d_a, n, d_x, 1, &zero, d_y, 1));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a);
            cudaFree(d_x);
            cudaFree(d_y);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt,
                                  (double(size_t(n) * n + 2 * n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas2_gemv_4096", prec, cell);
    }

    // 4. blas3_trsm_2048
    if (cli.should_run("blas3_trsm_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a_h = cross_hw::make_diag_dom_dense<T>(n, 11);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, n, 12);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_b_src = cuda_alloc_copy(b_h);
            T* d_b = nullptr;
            CHECK_CUDA(cudaMalloc(&d_b, static_cast<size_t>(n) * n * sizeof(T)));
            auto run_once = [&]() {
                CHECK_CUDA(cudaMemcpy(d_b, d_b_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, n, n, &one, d_a, n, d_b, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            cudaFree(d_a);
            cudaFree(d_b_src);
            cudaFree(d_b);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas3_trsm_2048", prec, cell);
    }

    // 5. blas3_gemm_view_1024
    if (cli.should_run("blas3_gemm_view_1024")) {
        auto cell = guarded([&]() {
            const int big = 1536, n = 1024;
            const size_t off = 128 + static_cast<size_t>(128) * big;
            auto a_h = cross_hw::make_nonsym_dense<T>(big, big, 15);
            auto b_h = cross_hw::make_nonsym_dense<T>(big, big, 16);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_c = nullptr;
            CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(big) * big * sizeof(T)));
            CHECK_CUBLAS(Tr::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a + off, big,
                                  d_b + off, big, &zero, d_c + off, big));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, d_a + off, big,
                                      d_b + off, big, &zero, d_c + off, big));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas3_gemm_view_1024", prec, cell);
    }

    // 13. dense_syevd_512
    if (cli.should_run("dense_syevd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_h = cross_hw::make_spd_dense<T>(n);
            T* d_a_src = cuda_alloc_copy(a_h);
            T* d_a = nullptr;
            T* d_w = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_w, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::syevd_buf(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                                         d_a, n, d_w, &lwork));
            T* d_work = nullptr;
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(T)));
            auto run_once = [&]() {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(Tr::syevd(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                                         d_a, n, d_w, d_work, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) times.push_back(run_once());
            cudaFree(d_a_src);
            cudaFree(d_a);
            cudaFree(d_w);
            cudaFree(d_work);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_syevd_512", prec, cell);
    }

    // 14. dense_sygvd_512
    if (cli.should_run("dense_sygvd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_h = cross_hw::make_spd_dense<T>(n);
            T* d_a_src = cuda_alloc_copy(a_h);
            T* d_a = nullptr;
            T* d_b = nullptr;
            T* d_w = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_w, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::sygvd_buf(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                         CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_b, n, d_w, &lwork));
            T* d_work = nullptr;
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(T)));
            auto run_once = [&]() {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_b, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(Tr::sygvd(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                         CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_b, n, d_w, d_work,
                                         lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) times.push_back(run_once());
            cudaFree(d_a_src);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_w);
            cudaFree(d_work);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_sygvd_512", prec, cell);
    }

    // 15. dense_gesvd_512
    if (cli.should_run("dense_gesvd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 41);
            T* d_a_src = cuda_alloc_copy(a_h);
            T* d_a = nullptr;
            T* d_s = nullptr;
            T* d_u = nullptr;
            T* d_vt = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_s, static_cast<size_t>(n) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_u, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_vt, static_cast<size_t>(n) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            int lwork = 0;
            CHECK_CUSOLVER(Tr::gesvd_buf(sol, n, n, &lwork));
            T* d_work = nullptr;
            T* d_rwork = nullptr;
            CHECK_CUDA(cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, static_cast<size_t>(n) * sizeof(T)));
            auto run_once = [&]() {
                CHECK_CUDA(cudaMemcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(Tr::gesvd(sol, 'S', 'S', n, n, d_a, n, d_s, d_u, n, d_vt, n, d_work,
                                         lwork, d_rwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) times.push_back(run_once());
            cudaFree(d_a_src);
            cudaFree(d_a);
            cudaFree(d_s);
            cudaFree(d_u);
            cudaFree(d_vt);
            cudaFree(d_work);
            cudaFree(d_rwork);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_gesvd_512", prec, cell);
    }

    // 18. batched_cholesky_4096x16 (potrfBatched + 2x trsmBatched for nrhs=4)
    if (cli.should_run("batched_cholesky_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096, n = 16, nrhs = 4;
            const size_t sa = static_cast<size_t>(n) * n;
            const size_t sb = static_cast<size_t>(n) * nrhs;
            auto one_spd = cross_hw::make_spd_dense<T>(n);
            std::vector<T> all_a;
            all_a.reserve(static_cast<size_t>(batch) * sa);
            for (int b = 0; b < batch; ++b)
                all_a.insert(all_a.end(), one_spd.begin(), one_spd.end());
            std::vector<T> all_b(static_cast<size_t>(batch) * sb);
            for (size_t i = 0; i < all_b.size(); ++i)
                all_b[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 51));
            T* d_a_src = cuda_alloc_copy(all_a);
            T* d_b_src = cuda_alloc_copy(all_b);
            T* d_a = nullptr;
            T* d_b = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, all_a.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, all_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, static_cast<size_t>(batch) * sizeof(int)));
            T** d_a_ptrs = cuda_make_ptr_array(d_a, sa, batch);
            T** d_b_ptrs = cuda_make_ptr_array(d_b, sb, batch);
            auto run_once = [&]() {
                CHECK_CUDA(
                    cudaMemcpy(d_a, d_a_src, all_a.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(
                    cudaMemcpy(d_b, d_b_src, all_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(
                    Tr::potrf_batched(sol, CUBLAS_FILL_MODE_LOWER, n, d_a_ptrs, n, d_info, batch));
                CHECK_CUBLAS(Tr::trsm_batched(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                              CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one,
                                              const_cast<const T* const*>(d_a_ptrs), n, d_b_ptrs, n,
                                              batch));
                CHECK_CUBLAS(Tr::trsm_batched(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                              CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one,
                                              const_cast<const T* const*>(d_a_ptrs), n, d_b_ptrs, n,
                                              batch));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            cudaFree(d_a_ptrs);
            cudaFree(d_b_ptrs);
            cudaFree(d_a_src);
            cudaFree(d_b_src);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "batched_cholesky_4096x16", prec, cell);
    }

    // 19. batched_lu_4096x16
    if (cli.should_run("batched_lu_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096, n = 16, nrhs = 4;
            const size_t sa = static_cast<size_t>(n) * n;
            const size_t sb = static_cast<size_t>(n) * nrhs;
            auto one_dd = cross_hw::make_diag_dom_dense<T>(n, 52);
            std::vector<T> all_a;
            all_a.reserve(static_cast<size_t>(batch) * sa);
            for (int b = 0; b < batch; ++b)
                all_a.insert(all_a.end(), one_dd.begin(), one_dd.end());
            std::vector<T> all_b(static_cast<size_t>(batch) * sb);
            for (size_t i = 0; i < all_b.size(); ++i)
                all_b[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 53));
            T* d_a_src = cuda_alloc_copy(all_a);
            T* d_b_src = cuda_alloc_copy(all_b);
            T* d_a = nullptr;
            T* d_b = nullptr;
            int* d_piv = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, all_a.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, all_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_piv, static_cast<size_t>(batch) * n * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_info, static_cast<size_t>(batch) * sizeof(int)));
            T** d_a_ptrs = cuda_make_ptr_array(d_a, sa, batch);
            T** d_b_ptrs = cuda_make_ptr_array(d_b, sb, batch);
            int host_info = 0;
            auto run_once = [&]() {
                CHECK_CUDA(
                    cudaMemcpy(d_a, d_a_src, all_a.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(
                    cudaMemcpy(d_b, d_b_src, all_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::getrf_batched(blas, n, d_a_ptrs, n, d_piv, d_info, batch));
                CHECK_CUBLAS(Tr::getrs_batched(blas, CUBLAS_OP_N, n, nrhs,
                                               const_cast<const T* const*>(d_a_ptrs), n, d_piv,
                                               d_b_ptrs, n, &host_info, batch));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            cudaFree(d_a_ptrs);
            cudaFree(d_b_ptrs);
            cudaFree(d_a_src);
            cudaFree(d_b_src);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_piv);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "batched_lu_4096x16", prec, cell);
    }

    // 20. batched_qr_1024x16 (geqrfBatched + gelsBatched matching libresparse batched_qr_1024x16)
    if (cli.should_run("batched_qr_1024x16")) {
        auto cell = guarded([&]() {
            const int batch = 1024, n = 16, nrhs = 2;
            const size_t sa = static_cast<size_t>(n) * n;
            const size_t sb = static_cast<size_t>(n) * nrhs;
            auto one_dd = cross_hw::make_diag_dom_dense<T>(n, 54);
            std::vector<T> all_a;
            all_a.reserve(static_cast<size_t>(batch) * sa);
            for (int b = 0; b < batch; ++b)
                all_a.insert(all_a.end(), one_dd.begin(), one_dd.end());
            std::vector<T> all_b(static_cast<size_t>(batch) * sb);
            for (size_t i = 0; i < all_b.size(); ++i)
                all_b[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 55));
            T* d_a_src = cuda_alloc_copy(all_a);
            T* d_b_src = cuda_alloc_copy(all_b);
            T* d_a = nullptr;
            T* d_a2 = nullptr;
            T* d_b = nullptr;
            T* d_tau = nullptr;
            int* d_info = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, all_a.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_a2, all_a.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, all_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, static_cast<size_t>(batch) * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, static_cast<size_t>(batch) * sizeof(int)));
            T** d_a_ptrs = cuda_make_ptr_array(d_a, sa, batch);
            T** d_a2_ptrs = cuda_make_ptr_array(d_a2, sa, batch);
            T** d_b_ptrs = cuda_make_ptr_array(d_b, sb, batch);
            T** d_tau_ptrs = cuda_make_ptr_array(d_tau, static_cast<size_t>(n), batch);
            int host_info = 0;
            auto run_once = [&]() {
                CHECK_CUDA(
                    cudaMemcpy(d_a, d_a_src, all_a.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(
                    cudaMemcpy(d_a2, d_a_src, all_a.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(
                    cudaMemcpy(d_b, d_b_src, all_b.size() * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUBLAS(Tr::geqrf_batched(blas, n, n, d_a_ptrs, n, d_tau_ptrs, &host_info,
                                               batch));
                CHECK_CUBLAS(Tr::gels_batched(blas, CUBLAS_OP_N, n, n, nrhs, d_a2_ptrs, n,
                                              d_b_ptrs, n, &host_info, d_info, batch));
                CHECK_CUDA(cudaDeviceSynchronize());
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            cudaFree(d_a_ptrs);
            cudaFree(d_a2_ptrs);
            cudaFree(d_b_ptrs);
            cudaFree(d_tau_ptrs);
            cudaFree(d_a_src);
            cudaFree(d_b_src);
            cudaFree(d_a);
            cudaFree(d_a2);
            cudaFree(d_b);
            cudaFree(d_tau);
            cudaFree(d_info);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "batched_qr_1024x16", prec, cell);
    }

    // 25. tc_gemm_f16_2048 (f32 slot only)
    if (cli.should_run("tc_gemm_f16_2048")) {
        if constexpr (std::is_same_v<T, double>) {
            cross_hw::record_and_print(
                table, "tc_gemm_f16_2048", prec,
                CellResult::unsupported(
                    "f16 Tensor Core GEMM is benchmarked in the f32 precision slot"));
        } else {
            auto cell = guarded([&]() {
                const int n = 2048;
                auto a_f = cross_hw::make_nonsym_dense<float>(n, n, 81);
                auto b_f = cross_hw::make_nonsym_dense<float>(n, n, 82);
                std::vector<uint16_t> a_h(a_f.size()), b_h(b_f.size());
                for (size_t i = 0; i < a_f.size(); ++i) {
                    a_h[i] = f32_to_f16_bits(a_f[i]);
                    b_h[i] = f32_to_f16_bits(b_f[i]);
                }
                uint16_t* d_a = cuda_alloc_copy(a_h);
                uint16_t* d_b = cuda_alloc_copy(b_h);
                float* d_c = nullptr;
                CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(float)));
                const float alpha = 1.0f, beta = 0.0f;
                CHECK_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_a,
                                          CUDA_R_16F, n, d_b, CUDA_R_16F, n, &beta, d_c, CUDA_R_32F,
                                          n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    CHECK_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_a,
                                              CUDA_R_16F, n, d_b, CUDA_R_16F, n, &beta, d_c,
                                              CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    CHECK_CUDA(cudaDeviceSynchronize());
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
                double s = cross_hw::median_secs(times);
                return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
            });
            cross_hw::record_and_print(table, "tc_gemm_f16_2048", prec, cell);
        }
    }

    // 26. tc_gemm_bf16_2048 (f32 slot only)
    if (cli.should_run("tc_gemm_bf16_2048")) {
        if constexpr (std::is_same_v<T, double>) {
            cross_hw::record_and_print(
                table, "tc_gemm_bf16_2048", prec,
                CellResult::unsupported(
                    "bf16 Tensor Core GEMM is benchmarked in the f32 precision slot"));
        } else {
            auto cell = guarded([&]() {
                const int n = 2048;
                auto a_f = cross_hw::make_nonsym_dense<float>(n, n, 83);
                auto b_f = cross_hw::make_nonsym_dense<float>(n, n, 84);
                std::vector<uint16_t> a_h(a_f.size()), b_h(b_f.size());
                for (size_t i = 0; i < a_f.size(); ++i) {
                    a_h[i] = f32_to_bf16_bits(a_f[i]);
                    b_h[i] = f32_to_bf16_bits(b_f[i]);
                }
                uint16_t* d_a = cuda_alloc_copy(a_h);
                uint16_t* d_b = cuda_alloc_copy(b_h);
                uint16_t* d_c = nullptr;
                CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(n) * n * sizeof(uint16_t)));
                const float alpha = 1.0f, beta = 0.0f;
                CHECK_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_a,
                                          CUDA_R_16BF, n, d_b, CUDA_R_16BF, n, &beta, d_c,
                                          CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    CHECK_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_a,
                                              CUDA_R_16BF, n, d_b, CUDA_R_16BF, n, &beta, d_c,
                                              CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    CHECK_CUDA(cudaDeviceSynchronize());
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
                double s = cross_hw::median_secs(times);
                return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
            });
            cross_hw::record_and_print(table, "tc_gemm_bf16_2048", prec, cell);
        }
    }

    // 30. csr_sptrsv_2d_128
    if (cli.should_run("csr_sptrsv_2d_128")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_lower_tri_2d<T>(128, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> b_h(n, one);
            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(n) * sizeof(T)));

            cusparseSpMatDescr_t matL = nullptr;
            cusparseDnVecDescr_t vecB = nullptr, vecX = nullptr;
            cusparseSpSVDescr_t spsv = nullptr;
            CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
            cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
            CHECK_CUSPARSE(
                cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
            CHECK_CUSPARSE(
                cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecB, n, d_b, Tr::dtype));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, Tr::dtype));
            CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsv));

            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                                   vecB, vecX, Tr::dtype,
                                                   CUSPARSE_SPSV_ALG_DEFAULT, spsv, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
            CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                                 vecB, vecX, Tr::dtype, CUSPARSE_SPSV_ALG_DEFAULT,
                                                 spsv, d_buf));
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                              vecB, vecX, Tr::dtype, CUSPARSE_SPSV_ALG_DEFAULT,
                                              spsv));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                                  vecB, vecX, Tr::dtype, CUSPARSE_SPSV_ALG_DEFAULT,
                                                  spsv));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cusparseSpSV_destroyDescr(spsv);
            cusparseDestroySpMat(matL);
            cusparseDestroyDnVec(vecB);
            cusparseDestroyDnVec(vecX);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_b);
            cudaFree(d_x);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "csr_sptrsv_2d_128", prec, cell);
    }

    // 31. csr_spsm_2d_128_k16
    if (cli.should_run("csr_spsm_2d_128_k16")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_lower_tri_2d<T>(128, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            const int nrhs = 16;
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 91);
            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_b = cuda_alloc_copy(b_h);
            T* d_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(n) * nrhs * sizeof(T)));

            cusparseSpMatDescr_t matL = nullptr;
            cusparseDnMatDescr_t matB = nullptr, matX = nullptr;
            cusparseSpSMDescr_t spsm = nullptr;
            CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
            cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
            CHECK_CUSPARSE(
                cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
            CHECK_CUSPARSE(
                cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
            CHECK_CUSPARSE(
                cusparseCreateDnMat(&matB, n, nrhs, n, d_b, Tr::dtype, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(
                cusparseCreateDnMat(&matX, n, nrhs, n, d_x, Tr::dtype, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseSpSM_createDescr(&spsm));

            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpSM_bufferSize(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                matB, matX, Tr::dtype, CUSPARSE_SPSM_ALG_DEFAULT, spsm, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
            CHECK_CUSPARSE(cusparseSpSM_analysis(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                matB, matX, Tr::dtype, CUSPARSE_SPSM_ALG_DEFAULT, spsm, d_buf));
            CHECK_CUSPARSE(cusparseSpSM_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                              CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, matB,
                                              matX, Tr::dtype, CUSPARSE_SPSM_ALG_DEFAULT, spsm));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSpSM_solve(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                    matL, matB, matX, Tr::dtype, CUSPARSE_SPSM_ALG_DEFAULT, spsm));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cusparseSpSM_destroyDescr(spsm);
            cusparseDestroySpMat(matL);
            cusparseDestroyDnMat(matB);
            cusparseDestroyDnMat(matX);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_b);
            cudaFree(d_x);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "csr_spsm_2d_128_k16", prec, cell);
    }

    // 32. csr_sddmm_2d_128_k64
    if (cli.should_run("csr_sddmm_2d_128_k64")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(128, 0.01, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            const int k = 64;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, k, 92);
            auto b_h = cross_hw::make_nonsym_dense<T>(k, n, 93);
            int* d_rp = cuda_alloc_copy(rp);
            int* d_ci = cuda_alloc_copy(ci);
            T* d_vals = cuda_alloc_copy(vals);
            T* d_a = cuda_alloc_copy(a_h);
            T* d_b = cuda_alloc_copy(b_h);

            cusparseDnMatDescr_t matA = nullptr, matB = nullptr;
            cusparseSpMatDescr_t matC = nullptr;
            CHECK_CUSPARSE(
                cusparseCreateDnMat(&matA, n, k, n, d_a, Tr::dtype, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(
                cusparseCreateDnMat(&matB, k, n, k, d_b, Tr::dtype, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, nnz, d_rp, d_ci, d_vals,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, Tr::dtype));
            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSDDMM_bufferSize(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                matB, &zero, matC, Tr::dtype, CUSPARSE_SDDMM_ALG_DEFAULT, &buf_sz));
            void* d_buf = nullptr;
            if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
            CHECK_CUSPARSE(cusparseSDDMM_preprocess(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                matB, &zero, matC, Tr::dtype, CUSPARSE_SDDMM_ALG_DEFAULT, d_buf));
            CHECK_CUSPARSE(cusparseSDDMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, matB, &zero,
                                         matC, Tr::dtype, CUSPARSE_SDDMM_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                CHECK_CUSPARSE(cusparseSDDMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                             CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, matB,
                                             &zero, matC, Tr::dtype, CUSPARSE_SDDMM_ALG_DEFAULT,
                                             d_buf));
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            cusparseDestroyDnMat(matA);
            cusparseDestroyDnMat(matB);
            cusparseDestroySpMat(matC);
            if (d_buf) cudaFree(d_buf);
            cudaFree(d_rp);
            cudaFree(d_ci);
            cudaFree(d_vals);
            cudaFree(d_a);
            cudaFree(d_b);
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "csr_sddmm_2d_128_k64", prec, cell);
    }

    // 45. sparse_ldlt_2d_96 (cuDSS symmetric indefinite LDL^T)
    if (cli.should_run("sparse_ldlt_2d_96")) {
#ifdef HAVE_CUDSS
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(96, -0.5, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> b_h(n, one);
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
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals, CUDA_R_32I,
                                             CUDA_R_32I, Tr::dtype, CUDSS_MTYPE_SYMMETRIC,
                                             CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
#else
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals, CUDA_R_32I,
                                             Tr::dtype, CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_FULL,
                                             CUDSS_BASE_ZERO));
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
        cross_hw::record_and_print(table, "sparse_ldlt_2d_96", prec, cell);
#else
        cross_hw::record_and_print(
            table, "sparse_ldlt_2d_96", prec,
            CellResult::unavailable("cuDSS library not installed on this host"));
#endif
    }

    // 46. sparse_lu_2d_96 (cuDSS nonsymmetric LU)
    if (cli.should_run("sparse_lu_2d_96")) {
#ifdef HAVE_CUDSS
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_unsym_2d<T>(96, 0.1, 0.25, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> b_h(n, one);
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
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals, CUDA_R_32I,
                                             CUDA_R_32I, Tr::dtype, CUDSS_MTYPE_GENERAL,
                                             CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
#else
            CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals, CUDA_R_32I,
                                             Tr::dtype, CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL,
                                             CUDSS_BASE_ZERO));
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
        cross_hw::record_and_print(table, "sparse_lu_2d_96", prec, cell);
#else
        cross_hw::record_and_print(
            table, "sparse_lu_2d_96", prec,
            CellResult::unavailable("cuDSS library not installed on this host"));
#endif
    }

    cross_hw::fill_unrecorded_deep_unsupported(
        table, cli, prec, "NVIDIA CUDA (cuBLAS/cuSPARSE/cuSOLVER/cuDSS)");
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Native NVIDIA CUDA baseline (cuBLAS/cuSPARSE/cuSOLVER, suite=%s) on %s ===\n",
                cli.suite.c_str(), prop.name);

    cublasHandle_t blas = nullptr;
    cusparseHandle_t sp = nullptr;
    cusolverDnHandle_t sol = nullptr;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));

    ResultTable table;
    run_cuda_precision<float>(blas, sp, sol, cli, table);
    run_cuda_deep_precision<float>(blas, sp, sol, cli, table);
    run_cuda_precision<double>(blas, sp, sol, cli, table);
    run_cuda_deep_precision<double>(blas, sp, sol, cli, table);

    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    cublasDestroy(blas);

    cross_hw::write_json_result(cli.json_path, "native_cuda",
                                "Native NVIDIA CUDA (cuBLAS/cuSPARSE/cuSOLVER/cuDSS)", "native",
                                "gpu", "cuda", table);
    return 0;
}
