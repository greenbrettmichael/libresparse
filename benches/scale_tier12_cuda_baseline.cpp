// Native NVIDIA CUDA 12.8 (cuBLAS + cuSPARSE + cuSOLVER) + cuDSS 0.7.0
// Scaled-Up Tier 12 complex arithmetic baseline benchmark matching benches/scale_tier12.rs
// on identical workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/scale_tier12_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/scale_tier12_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/scale_tier12_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuComplex.h>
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

static bool env_matches(const char* var, const char* tok) {
    const char* v = std::getenv(var);
    if (!v || !*v) return true;
    std::string s(v);
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string item = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (item == tok) return true;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return false;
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

template <typename C> struct ComplexTraits;

template <> struct ComplexTraits<cuDoubleComplex> {
    using Real = double;
    static constexpr const char* NAME = "f64";
    static constexpr cudaDataType DTYPE = CUDA_C_64F;
    static constexpr double SCALAR_BYTES = 8.0;
    static cuDoubleComplex make(double r, double i) { return make_cuDoubleComplex(r, i); }

    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const cuDoubleComplex* a, const cuDoubleComplex* A, int lda,
        const cuDoubleComplex* B, int ldb, const cuDoubleComplex* b, cuDoubleComplex* C, int ldc) {
        return cublasZgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    static cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t u, cublasOperation_t t,
        int n, int k, const double* a, const cuDoubleComplex* A, int lda,
        const double* b, cuDoubleComplex* C, int ldc) {
        return cublasZherk(h, u, t, n, k, a, A, lda, b, C, ldc);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u,
        cublasOperation_t t, cublasDiagType_t d, int m, int n, const cuDoubleComplex* a,
        const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb) {
        return cublasZtrsm(h, s, u, t, d, m, n, a, A, lda, B, ldb);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
        cuDoubleComplex* A, int lda, int* lwork) {
        return cusolverDnZpotrf_bufferSize(h, u, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
        cuDoubleComplex* A, int lda, cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZpotrf(h, u, n, A, lda, work, lwork, info);
    }
    static cusolverStatus_t getrf_buf(cusolverDnHandle_t h, int m, int n,
        cuDoubleComplex* A, int lda, int* lwork) {
        return cusolverDnZgetrf_bufferSize(h, m, n, A, lda, lwork);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n,
        cuDoubleComplex* A, int lda, cuDoubleComplex* work, int* ipiv, int* info) {
        return cusolverDnZgetrf(h, m, n, A, lda, work, ipiv, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n,
        cuDoubleComplex* A, int lda, int* lwork) {
        return cusolverDnZgeqrf_bufferSize(h, m, n, A, lda, lwork);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n,
        cuDoubleComplex* A, int lda, cuDoubleComplex* tau, cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZgeqrf(h, m, n, A, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t heevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u,
        int n, const cuDoubleComplex* A, int lda, const double* W, int* lwork) {
        return cusolverDnZheevd_bufferSize(h, jobz, u, n, A, lda, W, lwork);
    }
    static cusolverStatus_t heevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u,
        int n, cuDoubleComplex* A, int lda, double* W, cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZheevd(h, jobz, u, n, A, lda, W, work, lwork, info);
    }
    static cusolverStatus_t hegvd_buf(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
        cublasFillMode_t u, int n, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb,
        const double* W, int* lwork) {
        return cusolverDnZhegvd_bufferSize(h, itype, jobz, u, n, A, lda, B, ldb, W, lwork);
    }
    static cusolverStatus_t hegvd(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
        cublasFillMode_t u, int n, cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb,
        double* W, cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZhegvd(h, itype, jobz, u, n, A, lda, B, ldb, W, work, lwork, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork) {
        return cusolverDnZgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt,
        int m, int n, cuDoubleComplex* A, int lda, double* S, cuDoubleComplex* U, int ldu,
        cuDoubleComplex* VT, int ldvt, cuDoubleComplex* work, int lwork, double* rwork, int* info) {
        return cusolverDnZgesvd(h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info);
    }
};

template <> struct ComplexTraits<cuFloatComplex> {
    using Real = float;
    static constexpr const char* NAME = "f32";
    static constexpr cudaDataType DTYPE = CUDA_C_32F;
    static constexpr double SCALAR_BYTES = 4.0;
    static cuFloatComplex make(double r, double i) { return make_cuFloatComplex((float)r, (float)i); }

    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const cuFloatComplex* a, const cuFloatComplex* A, int lda,
        const cuFloatComplex* B, int ldb, const cuFloatComplex* b, cuFloatComplex* C, int ldc) {
        return cublasCgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    static cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t u, cublasOperation_t t,
        int n, int k, const float* a, const cuFloatComplex* A, int lda,
        const float* b, cuFloatComplex* C, int ldc) {
        return cublasCherk(h, u, t, n, k, a, A, lda, b, C, ldc);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u,
        cublasOperation_t t, cublasDiagType_t d, int m, int n, const cuFloatComplex* a,
        const cuFloatComplex* A, int lda, cuFloatComplex* B, int ldb) {
        return cublasCtrsm(h, s, u, t, d, m, n, a, A, lda, B, ldb);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
        cuFloatComplex* A, int lda, int* lwork) {
        return cusolverDnCpotrf_bufferSize(h, u, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n,
        cuFloatComplex* A, int lda, cuFloatComplex* work, int lwork, int* info) {
        return cusolverDnCpotrf(h, u, n, A, lda, work, lwork, info);
    }
    static cusolverStatus_t getrf_buf(cusolverDnHandle_t h, int m, int n,
        cuFloatComplex* A, int lda, int* lwork) {
        return cusolverDnCgetrf_bufferSize(h, m, n, A, lda, lwork);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n,
        cuFloatComplex* A, int lda, cuFloatComplex* work, int* ipiv, int* info) {
        return cusolverDnCgetrf(h, m, n, A, lda, work, ipiv, info);
    }
    static cusolverStatus_t geqrf_buf(cusolverDnHandle_t h, int m, int n,
        cuFloatComplex* A, int lda, int* lwork) {
        return cusolverDnCgeqrf_bufferSize(h, m, n, A, lda, lwork);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n,
        cuFloatComplex* A, int lda, cuFloatComplex* tau, cuFloatComplex* work, int lwork, int* info) {
        return cusolverDnCgeqrf(h, m, n, A, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t heevd_buf(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u,
        int n, const cuFloatComplex* A, int lda, const float* W, int* lwork) {
        return cusolverDnCheevd_bufferSize(h, jobz, u, n, A, lda, W, lwork);
    }
    static cusolverStatus_t heevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u,
        int n, cuFloatComplex* A, int lda, float* W, cuFloatComplex* work, int lwork, int* info) {
        return cusolverDnCheevd(h, jobz, u, n, A, lda, W, work, lwork, info);
    }
    static cusolverStatus_t hegvd_buf(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
        cublasFillMode_t u, int n, const cuFloatComplex* A, int lda, const cuFloatComplex* B, int ldb,
        const float* W, int* lwork) {
        return cusolverDnChegvd_bufferSize(h, itype, jobz, u, n, A, lda, B, ldb, W, lwork);
    }
    static cusolverStatus_t hegvd(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
        cublasFillMode_t u, int n, cuFloatComplex* A, int lda, cuFloatComplex* B, int ldb,
        float* W, cuFloatComplex* work, int lwork, int* info) {
        return cusolverDnChegvd(h, itype, jobz, u, n, A, lda, B, ldb, W, work, lwork, info);
    }
    static cusolverStatus_t gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork) {
        return cusolverDnCgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt,
        int m, int n, cuFloatComplex* A, int lda, float* S, cuFloatComplex* U, int ldu,
        cuFloatComplex* VT, int ldvt, cuFloatComplex* work, int lwork, float* rwork, int* info) {
        return cusolverDnCgesvd(h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info);
    }
};

// Matrix generators matching benches/scale_tier12.rs identically
template <typename C>
static std::vector<C> make_complex_general(int m, int n, uint64_t seed) {
    double scale = 1.0 / std::sqrt((double)std::max(m, n));
    std::vector<C> a((size_t)m * n);
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            double re = det_f64(seed + ((uint64_t)((size_t)r * n + c)) * 2 + 1) * scale;
            double im = det_f64(seed + ((uint64_t)((size_t)r * n + c)) * 2 + 2) * scale;
            if (r == c) re += 3.0;
            a[(size_t)r + (size_t)c * m] = ComplexTraits<C>::make(re, im);
        }
    }
    return a;
}

template <typename C>
static std::vector<C> make_hermitian_diag_dom(int n, double diag_val, uint64_t seed) {
    double scale = 0.5 / std::sqrt((double)n);
    std::vector<C> a((size_t)n * n);
    for (int c = 0; c < n; ++c) {
        for (int r = c; r < n; ++r) {
            if (r == c) {
                a[(size_t)r + (size_t)c * n] =
                    ComplexTraits<C>::make(diag_val + 0.25 * det_f64(seed + (uint64_t)r), 0.0);
            } else {
                double re = det_f64(seed + ((uint64_t)((size_t)r * n + c)) * 2 + 1) * scale;
                double im = det_f64(seed + ((uint64_t)((size_t)r * n + c)) * 2 + 2) * scale;
                a[(size_t)r + (size_t)c * n] = ComplexTraits<C>::make(re, im);
                a[(size_t)c + (size_t)r * n] = ComplexTraits<C>::make(re, -im);
            }
        }
    }
    return a;
}

template <typename C>
static void make_2d_magnetic_laplacian(int gx, int gy, double shift, double phase,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)5 * n); vals.reserve((size_t)5 * n);
    rp.push_back(0);
    double px_r = std::cos(phase), px_i = std::sin(phase);
    double py_r = std::cos(0.7 * phase), py_i = std::sin(0.7 * phase);
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int row = y * gx + x;
            if (y > 0)      { ci.push_back((y - 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-py_r,  py_i)); }
            if (x > 0)      { ci.push_back(y * gx + x - 1);   vals.push_back(ComplexTraits<C>::make(-px_r,  px_i)); }
            ci.push_back(row); vals.push_back(ComplexTraits<C>::make(4.0 + shift, 0.0));
            if (x + 1 < gx) { ci.push_back(y * gx + x + 1);   vals.push_back(ComplexTraits<C>::make(-px_r, -px_i)); }
            if (y + 1 < gy) { ci.push_back((y + 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-py_r, -py_i)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename C>
static void make_3d_magnetic_laplacian(int gx, int gy, int gz, double shift, double phase,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy * gz, plane = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)7 * n); vals.reserve((size_t)7 * n);
    rp.push_back(0);
    double px_r = std::cos(phase), px_i = std::sin(phase);
    double py_r = std::cos(0.7 * phase), py_i = std::sin(0.7 * phase);
    double pz_r = std::cos(0.45 * phase), pz_i = std::sin(0.45 * phase);
    for (int z = 0; z < gz; ++z) {
        for (int y = 0; y < gy; ++y) {
            for (int x = 0; x < gx; ++x) {
                int row = z * plane + y * gx + x;
                if (z > 0)      { ci.push_back(row - plane); vals.push_back(ComplexTraits<C>::make(-pz_r,  pz_i)); }
                if (y > 0)      { ci.push_back(row - gx);    vals.push_back(ComplexTraits<C>::make(-py_r,  py_i)); }
                if (x > 0)      { ci.push_back(row - 1);     vals.push_back(ComplexTraits<C>::make(-px_r,  px_i)); }
                ci.push_back(row); vals.push_back(ComplexTraits<C>::make(6.0 + shift, 0.0));
                if (x + 1 < gx) { ci.push_back(row + 1);     vals.push_back(ComplexTraits<C>::make(-px_r, -px_i)); }
                if (y + 1 < gy) { ci.push_back(row + gx);    vals.push_back(ComplexTraits<C>::make(-py_r, -py_i)); }
                if (z + 1 < gz) { ci.push_back(row + plane); vals.push_back(ComplexTraits<C>::make(-pz_r, -pz_i)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename C>
static void make_2d_helmholtz_sym(int gx, int gy, double k2, double gamma,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)5 * n); vals.reserve((size_t)5 * n);
    rp.push_back(0);
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int row = y * gx + x;
            if (y > 0)      { ci.push_back((y - 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-1.0,  0.08)); }
            if (x > 0)      { ci.push_back(y * gx + x - 1);   vals.push_back(ComplexTraits<C>::make(-1.0, -0.05)); }
            ci.push_back(row); vals.push_back(ComplexTraits<C>::make(4.0 - k2, -gamma));
            if (x + 1 < gx) { ci.push_back(y * gx + x + 1);   vals.push_back(ComplexTraits<C>::make(-1.0, -0.05)); }
            if (y + 1 < gy) { ci.push_back((y + 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-1.0,  0.08)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename C>
static void make_3d_helmholtz_sym(int gx, int gy, int gz, double k2, double gamma,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy * gz, plane = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)7 * n); vals.reserve((size_t)7 * n);
    rp.push_back(0);
    for (int z = 0; z < gz; ++z) {
        for (int y = 0; y < gy; ++y) {
            for (int x = 0; x < gx; ++x) {
                int row = z * plane + y * gx + x;
                if (z > 0)      { ci.push_back(row - plane); vals.push_back(ComplexTraits<C>::make(-1.0, -0.03)); }
                if (y > 0)      { ci.push_back(row - gx);    vals.push_back(ComplexTraits<C>::make(-1.0,  0.08)); }
                if (x > 0)      { ci.push_back(row - 1);     vals.push_back(ComplexTraits<C>::make(-1.0, -0.05)); }
                ci.push_back(row); vals.push_back(ComplexTraits<C>::make(6.0 - k2, -gamma));
                if (x + 1 < gx) { ci.push_back(row + 1);     vals.push_back(ComplexTraits<C>::make(-1.0, -0.05)); }
                if (y + 1 < gy) { ci.push_back(row + gx);    vals.push_back(ComplexTraits<C>::make(-1.0,  0.08)); }
                if (z + 1 < gz) { ci.push_back(row + plane); vals.push_back(ComplexTraits<C>::make(-1.0, -0.03)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename C>
static void make_2d_complex_convdiff(int gx, int gy,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)5 * n); vals.reserve((size_t)5 * n);
    rp.push_back(0);
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int row = y * gx + x;
            if (y > 0)      { ci.push_back((y - 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-1.2,  0.15)); }
            if (x > 0)      { ci.push_back(y * gx + x - 1);   vals.push_back(ComplexTraits<C>::make(-1.3, -0.20)); }
            ci.push_back(row); vals.push_back(ComplexTraits<C>::make(4.8, 0.65));
            if (x + 1 < gx) { ci.push_back(y * gx + x + 1);   vals.push_back(ComplexTraits<C>::make(-0.7,  0.10)); }
            if (y + 1 < gy) { ci.push_back((y + 1) * gx + x); vals.push_back(ComplexTraits<C>::make(-0.8, -0.25)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename C>
static void make_3d_complex_convdiff(int gx, int gy, int gz,
    std::vector<int>& rp, std::vector<int>& ci, std::vector<C>& vals) {
    int n = gx * gy * gz, plane = gx * gy;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve((size_t)n + 1); ci.reserve((size_t)7 * n); vals.reserve((size_t)7 * n);
    rp.push_back(0);
    for (int z = 0; z < gz; ++z) {
        for (int y = 0; y < gy; ++y) {
            for (int x = 0; x < gx; ++x) {
                int row = z * plane + y * gx + x;
                if (z > 0)      { ci.push_back(row - plane); vals.push_back(ComplexTraits<C>::make(-1.1,  0.12)); }
                if (y > 0)      { ci.push_back(row - gx);    vals.push_back(ComplexTraits<C>::make(-1.2,  0.15)); }
                if (x > 0)      { ci.push_back(row - 1);     vals.push_back(ComplexTraits<C>::make(-1.3, -0.20)); }
                ci.push_back(row); vals.push_back(ComplexTraits<C>::make(7.2, 0.65));
                if (x + 1 < gx) { ci.push_back(row + 1);     vals.push_back(ComplexTraits<C>::make(-0.7,  0.10)); }
                if (y + 1 < gy) { ci.push_back(row + gx);    vals.push_back(ComplexTraits<C>::make(-0.8, -0.25)); }
                if (z + 1 < gz) { ci.push_back(row + plane); vals.push_back(ComplexTraits<C>::make(-0.9, -0.10)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename C>
static void bench_sparse_case(cusparseHandle_t sp, const char* label,
    int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<C>& vals) {
    using CT = ComplexTraits<C>;
    int nnz = (int)vals.size();
    std::vector<C> xh(n);
    for (int i = 0; i < n; ++i) xh[i] = CT::make(det_f64(1000 + 2 * i + 1), det_f64(1000 + 2 * i + 2));

    int *d_rp, *d_ci; C *d_v, *d_x, *d_y;
    CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
    CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
    CHECK_CUDA(cudaMalloc(&d_v, sizeof(C) * nnz));
    CHECK_CUDA(cudaMalloc(&d_x, sizeof(C) * n));
    CHECK_CUDA(cudaMalloc(&d_y, sizeof(C) * n));
    CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(C) * nnz, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, xh.data(), sizeof(C) * n, cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecX, vecY;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CT::DTYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, CT::DTYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, CT::DTYPE));
    C one = CT::make(1.0, 0.0), zero = CT::make(0.0, 0.0);
    size_t buf_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX, &zero, vecY,
        CT::DTYPE, CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz));
    void* d_buf = nullptr;
    if (buf_sz) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
    CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX, &zero, vecY,
        CT::DTYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < 21; ++i) {
        auto t0 = Clock::now();
        CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX, &zero, vecY,
            CT::DTYPE, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        t.push_back(elapsed_ms(t0));
    }
    double ms = median(t);
    double bytes = (double)nnz * (4.0 + 2.0 * CT::SCALAR_BYTES) + (double)n * (4.0 + 4.0 * CT::SCALAR_BYTES);
    printf("  zcsr_spmv (%-14s): %8.3f ms  (%6.1f GB/s)\n", label, ms, bytes / (ms * 1e6));
    if (d_buf) CHECK_CUDA(cudaFree(d_buf));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));

    for (int nrhs : {16, 32}) {
        C *d_B, *d_C;
        CHECK_CUDA(cudaMalloc(&d_B, sizeof(C) * (size_t)n * nrhs));
        CHECK_CUDA(cudaMalloc(&d_C, sizeof(C) * (size_t)n * nrhs));
        CHECK_CUDA(cudaMemset(d_B, 0, sizeof(C) * (size_t)n * nrhs));
        cusparseDnMatDescr_t matB, matC;
        CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, nrhs, n, d_B, CT::DTYPE, CUSPARSE_ORDER_COL));
        CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, nrhs, n, d_C, CT::DTYPE, CUSPARSE_ORDER_COL));
        buf_sz = 0; d_buf = nullptr;
        CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matA, matB, &zero, matC, CT::DTYPE, CUSPARSE_SPMM_ALG_DEFAULT, &buf_sz));
        if (buf_sz) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
        CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matA, matB, &zero, matC, CT::DTYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        t.clear();
        for (int i = 0; i < 11; ++i) {
            auto t0 = Clock::now();
            CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &one, matA, matB, &zero, matC, CT::DTYPE, CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.push_back(elapsed_ms(t0));
        }
        char tag[32];
        snprintf(tag, sizeof(tag), "%s x%d", label, nrhs);
        printf("  zcsr_spmm (%-14s): %8.3f ms\n", tag, median(t));
        if (d_buf) CHECK_CUDA(cudaFree(d_buf));
        CHECK_CUSPARSE(cusparseDestroyDnMat(matB));
        CHECK_CUSPARSE(cusparseDestroyDnMat(matC));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
    }

    CHECK_CUSPARSE(cusparseDestroySpMat(matA));
    CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y));
}

template <typename C>
static void bench_cudss(cudssHandle_t dss, const char* label,
    int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<C>& vals,
    cudssMatrixType_t mtype, int reps) {
    using CT = ComplexTraits<C>;
    int nnz = (int)vals.size();
    std::vector<C> bh(n);
    for (int i = 0; i < n; ++i) bh[i] = CT::make(det_f64(2200 + 2 * i + 1), det_f64(2200 + 2 * i + 2));

    int *d_rp, *d_ci;
    C *d_v, *d_b, *d_x;
    CHECK_CUDA(cudaMalloc(&d_rp, sizeof(int) * (n + 1)));
    CHECK_CUDA(cudaMalloc(&d_ci, sizeof(int) * nnz));
    CHECK_CUDA(cudaMalloc(&d_v, sizeof(C) * nnz));
    CHECK_CUDA(cudaMalloc(&d_b, sizeof(C) * n));
    CHECK_CUDA(cudaMalloc(&d_x, sizeof(C) * n));
    CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, vals.data(), sizeof(C) * nnz, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, bh.data(), sizeof(C) * n, cudaMemcpyHostToDevice));

    cudssConfig_t cfg;
    cudssData_t data;
    CHECK_CUDSS(cudssConfigCreate(&cfg));
    CHECK_CUDSS(cudssDataCreate(dss, &data));
    cudssMatrix_t matA, matB, matX;
    CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_v,
        CUDA_R_32I, CT::DTYPE, mtype, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
    CHECK_CUDSS(cudssMatrixCreateDn(&matB, n, 1, n, d_b, CT::DTYPE, CUDSS_LAYOUT_COL_MAJOR));
    CHECK_CUDSS(cudssMatrixCreateDn(&matX, n, 1, n, d_x, CT::DTYPE, CUDSS_LAYOUT_COL_MAJOR));

    CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB));
    CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
    CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> f_times, s_times;
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        f_times.push_back(elapsed_ms(t0));

        auto t1 = Clock::now();
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
        CHECK_CUDA(cudaDeviceSynchronize());
        s_times.push_back(elapsed_ms(t1));
    }
    printf("  %-24s factor=%8.3f ms  solve=%7.3f ms\n", label, median(f_times), median(s_times));

    CHECK_CUDSS(cudssMatrixDestroy(matA));
    CHECK_CUDSS(cudssMatrixDestroy(matB));
    CHECK_CUDSS(cudssMatrixDestroy(matX));
    CHECK_CUDSS(cudssDataDestroy(dss, data));
    CHECK_CUDSS(cudssConfigDestroy(cfg));
    CHECK_CUDA(cudaFree(d_rp));
    CHECK_CUDA(cudaFree(d_ci));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_x));
}

template <typename C>
static void run_suite(cublasHandle_t blas, cusparseHandle_t sp, cusolverDnHandle_t sol, cudssHandle_t dss) {
    using CT = ComplexTraits<C>;
    using R = typename CT::Real;
    printf("\n========================================================================\n"
           "Scaled-Up Tier 12 Complex Benchmark — Native CUDA 12.8 + cuDSS 0.7.0 (Complex<%s>)\n"
           "========================================================================\n",
           CT::NAME);

    // 1. Complex BLAS-3
    if (env_matches("SCALE_FILTER", "blas3")) {
        printf("\n[1] Scaled Complex BLAS-3 (cuBLAS gemm / herk / trsm)\n");
        for (int n : {2048, 4096}) {
            int reps = (n <= 2048) ? 5 : 3;
            auto ah = make_complex_general<C>(n, n, 100);
            auto bh = make_complex_general<C>(n, n, 200);
            C *dA, *dB, *dC;
            size_t bytes = sizeof(C) * (size_t)n * n;
            CHECK_CUDA(cudaMalloc(&dA, bytes));
            CHECK_CUDA(cudaMalloc(&dB, bytes));
            CHECK_CUDA(cudaMalloc(&dC, bytes));
            CHECK_CUDA(cudaMemcpy(dA, ah.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dB, bh.data(), bytes, cudaMemcpyHostToDevice));
            C one = CT::make(1.0, 0.0), zero = CT::make(0.0, 0.0);
            R r_one = (R)1.0, r_zero = (R)0.0;

            CHECK_CUBLAS(CT::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t;
            for (int i = 0; i < reps; ++i) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(CT::gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            double ms = median(t);
            printf("  zgemm (%dx%d):       %8.3f ms  (%8.1f GFLOP/s)\n", n, n, ms, 8.0 * std::pow((double)n, 3) / (ms * 1e6));

            CHECK_CUBLAS(CT::herk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &r_one, dA, n, &r_zero, dC, n));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.clear();
            for (int i = 0; i < reps; ++i) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(CT::herk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &r_one, dA, n, &r_zero, dC, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            ms = median(t);
            printf("  zherk (%dx%d):       %8.3f ms  (%8.1f GFLOP/s)\n", n, n, ms, 4.0 * std::pow((double)n, 3) / (ms * 1e6));
            CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC));
        }
        {
            int n = 2048;
            auto ah = make_complex_general<C>(n, n, 300);
            auto bh = make_complex_general<C>(n, n, 400);
            C *dA, *dB;
            size_t bytes = sizeof(C) * (size_t)n * n;
            CHECK_CUDA(cudaMalloc(&dA, bytes)); CHECK_CUDA(cudaMalloc(&dB, bytes));
            CHECK_CUDA(cudaMemcpy(dA, ah.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dB, bh.data(), bytes, cudaMemcpyHostToDevice));
            C one = CT::make(1.0, 0.0);
            CHECK_CUBLAS(CT::trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one, dA, n, dB, n));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) {
                auto t0 = Clock::now();
                CHECK_CUBLAS(CT::trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one, dA, n, dB, n));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            double ms = median(t);
            printf("  ztrsm (2048x2048):     %8.3f ms  (%8.1f GFLOP/s)\n", ms, 4.0 * std::pow((double)n, 3) / (ms * 1e6));
            CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB));
        }
    }

    // 2. Complex Sparse Algebra (cuSPARSE SpMV & SpMM)
    if (env_matches("SCALE_FILTER", "sparse")) {
        printf("\n[2] Scaled Complex Sparse Algebra (cuSPARSE, 2D 512^2 = 262K & 3D 64^3 = 262K)\n");
        std::vector<int> rp, ci; std::vector<C> vals;
        make_2d_magnetic_laplacian(512, 512, 0.2, 0.35, rp, ci, vals);
        bench_sparse_case(sp, "2D 512^2", 512 * 512, rp, ci, vals);

        make_3d_magnetic_laplacian(64, 64, 64, 0.2, 0.35, rp, ci, vals);
        bench_sparse_case(sp, "3D 64^3", 64 * 64 * 64, rp, ci, vals);
    }

    // 3. Complex Dense Direct (cuSOLVER potrf, getrf, geqrf)
    if (env_matches("SCALE_FILTER", "dense")) {
        printf("\n[3] Scaled Complex Dense Direct (cuSOLVER potrf / getrf / geqrf)\n");
        int* d_info; CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        for (int n : {2048, 4096}) {
            int reps = 3;
            size_t bytes = sizeof(C) * (size_t)n * n;
            auto hpd_h = make_hermitian_diag_dom<C>(n, 4.0, 700);
            auto gen_h = make_complex_general<C>(n, n, 800);
            C *d_orig, *d_work_mat;
            CHECK_CUDA(cudaMalloc(&d_orig, bytes)); CHECK_CUDA(cudaMalloc(&d_work_mat, bytes));

            // potrf
            CHECK_CUDA(cudaMemcpy(d_orig, hpd_h.data(), bytes, cudaMemcpyHostToDevice));
            int lwork = 0;
            CHECK_CUSOLVER(CT::potrf_buf(sol, CUBLAS_FILL_MODE_LOWER, n, d_work_mat, n, &lwork));
            C* d_ws; CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::potrf(sol, CUBLAS_FILL_MODE_LOWER, n, d_work_mat, n, d_ws, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t;
            for (int i = 0; i < reps; ++i) {
                CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::potrf(sol, CUBLAS_FILL_MODE_LOWER, n, d_work_mat, n, d_ws, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            double ms = median(t);
            printf("  zpotrf (%4dx%-4d):   %8.3f ms  (%7.1f GFLOP/s)\n", n, n, ms, (4.0 / 3.0) * std::pow((double)n, 3) / (ms * 1e6));
            CHECK_CUDA(cudaFree(d_ws));

            // getrf
            CHECK_CUDA(cudaMemcpy(d_orig, gen_h.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUSOLVER(CT::getrf_buf(sol, n, n, d_work_mat, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            int* d_ipiv; CHECK_CUDA(cudaMalloc(&d_ipiv, sizeof(int) * n));
            CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::getrf(sol, n, n, d_work_mat, n, d_ws, d_ipiv, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.clear();
            for (int i = 0; i < reps; ++i) {
                CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::getrf(sol, n, n, d_work_mat, n, d_ws, d_ipiv, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            ms = median(t);
            printf("  zgetrf (%4dx%-4d):   %8.3f ms  (%7.1f GFLOP/s)\n", n, n, ms, (8.0 / 3.0) * std::pow((double)n, 3) / (ms * 1e6));
            CHECK_CUDA(cudaFree(d_ws)); CHECK_CUDA(cudaFree(d_ipiv));

            // geqrf
            CHECK_CUSOLVER(CT::geqrf_buf(sol, n, n, d_work_mat, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            C* d_tau; CHECK_CUDA(cudaMalloc(&d_tau, sizeof(C) * n));
            CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::geqrf(sol, n, n, d_work_mat, n, d_tau, d_ws, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.clear();
            for (int i = 0; i < reps; ++i) {
                CHECK_CUDA(cudaMemcpy(d_work_mat, d_orig, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::geqrf(sol, n, n, d_work_mat, n, d_tau, d_ws, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            ms = median(t);
            printf("  zgeqrf (%4dx%-4d):   %8.3f ms  (%7.1f GFLOP/s)\n", n, n, ms, (16.0 / 3.0) * std::pow((double)n, 3) / (ms * 1e6));
            CHECK_CUDA(cudaFree(d_ws)); CHECK_CUDA(cudaFree(d_tau));
            CHECK_CUDA(cudaFree(d_orig)); CHECK_CUDA(cudaFree(d_work_mat));
        }
        CHECK_CUDA(cudaFree(d_info));
    }

    // 4. Complex Spectral (cuSOLVER heevd, hegvd, gesvd)
    if (env_matches("SCALE_FILTER", "spectral")) {
        printf("\n[4] Scaled Complex Spectral (cuSOLVER heevd / hegvd / gesvd)\n");
        int* d_info; CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        for (int n : {512, 1024}) {
            size_t bytes = sizeof(C) * (size_t)n * n;
            auto ah = make_hermitian_diag_dom<C>(n, 1.5, 900);
            auto bh = make_hermitian_diag_dom<C>(n, 4.0, 950);
            auto gh = make_complex_general<C>(n, n, 980);
            C *dA0, *dB0, *dG0, *dA, *dB;
            R *dW;
            CHECK_CUDA(cudaMalloc(&dA0, bytes)); CHECK_CUDA(cudaMalloc(&dB0, bytes));
            CHECK_CUDA(cudaMalloc(&dG0, bytes)); CHECK_CUDA(cudaMalloc(&dA, bytes));
            CHECK_CUDA(cudaMalloc(&dB, bytes)); CHECK_CUDA(cudaMalloc(&dW, sizeof(R) * n));
            CHECK_CUDA(cudaMemcpy(dA0, ah.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dB0, bh.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dG0, gh.data(), bytes, cudaMemcpyHostToDevice));

            int lwork = 0;
            CHECK_CUSOLVER(CT::heevd_buf(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lwork));
            C* d_ws; CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            CHECK_CUDA(cudaMemcpy(dA, dA0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::heevd(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, d_ws, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> t;
            for (int i = 0; i < 3; ++i) {
                CHECK_CUDA(cudaMemcpy(dA, dA0, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::heevd(sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, d_ws, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            printf("  zheevd (%4dx%-4d):   %8.3f ms\n", n, n, median(t));
            CHECK_CUDA(cudaFree(d_ws));

            CHECK_CUSOLVER(CT::hegvd_buf(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, &lwork));
            CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            CHECK_CUDA(cudaMemcpy(dA, dA0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(dB, dB0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::hegvd(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, d_ws, lwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.clear();
            for (int i = 0; i < 3; ++i) {
                CHECK_CUDA(cudaMemcpy(dA, dA0, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(dB, dB0, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::hegvd(sol, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, d_ws, lwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            printf("  zhegvd (%4dx%-4d):   %8.3f ms\n", n, n, median(t));
            CHECK_CUDA(cudaFree(d_ws));

            CHECK_CUSOLVER(CT::gesvd_buf(sol, n, n, &lwork));
            CHECK_CUDA(cudaMalloc(&d_ws, sizeof(C) * std::max(1, lwork)));
            C *dU, *dVT; R* d_rwork;
            CHECK_CUDA(cudaMalloc(&dU, bytes)); CHECK_CUDA(cudaMalloc(&dVT, bytes));
            CHECK_CUDA(cudaMalloc(&d_rwork, sizeof(R) * n));
            CHECK_CUDA(cudaMemcpy(dA, dG0, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(CT::gesvd(sol, 'S', 'S', n, n, dA, n, dW, dU, n, dVT, n, d_ws, lwork, d_rwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t.clear();
            for (int i = 0; i < 3; ++i) {
                CHECK_CUDA(cudaMemcpy(dA, dG0, bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                CHECK_CUSOLVER(CT::gesvd(sol, 'S', 'S', n, n, dA, n, dW, dU, n, dVT, n, d_ws, lwork, d_rwork, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                t.push_back(elapsed_ms(t0));
            }
            printf("  zgesvd (%4dx%-4d):   %8.3f ms\n", n, n, median(t));
            CHECK_CUDA(cudaFree(d_ws)); CHECK_CUDA(cudaFree(dU)); CHECK_CUDA(cudaFree(dVT)); CHECK_CUDA(cudaFree(d_rwork));
            CHECK_CUDA(cudaFree(dA0)); CHECK_CUDA(cudaFree(dB0)); CHECK_CUDA(cudaFree(dG0));
            CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dW));
        }
        CHECK_CUDA(cudaFree(d_info));
    }

    // 5. Complex Sparse Direct (cuDSS 0.7.0)
    if (env_matches("SCALE_FILTER", "direct")) {
        printf("\n[5] Scaled Complex Sparse Direct (cuDSS 0.7.0)\n");
        std::vector<int> rp, ci; std::vector<C> vals;

        make_2d_magnetic_laplacian(256, 256, 0.25, 0.35, rp, ci, vals);
        bench_cudss(dss, "SparseChol 2D 256^2:", 256 * 256, rp, ci, vals, CUDSS_MTYPE_HPD, 5);

        make_3d_magnetic_laplacian(24, 24, 24, 0.25, 0.35, rp, ci, vals);
        bench_cudss(dss, "SparseChol 3D 24^3:", 24 * 24 * 24, rp, ci, vals, CUDSS_MTYPE_HPD, 5);

        make_2d_complex_convdiff(256, 256, rp, ci, vals);
        bench_cudss(dss, "SparseLu 2D 256^2:", 256 * 256, rp, ci, vals, CUDSS_MTYPE_GENERAL, 3);

        make_3d_complex_convdiff(20, 20, 20, rp, ci, vals);
        bench_cudss(dss, "SparseLu 3D 20^3:", 20 * 20 * 20, rp, ci, vals, CUDSS_MTYPE_GENERAL, 3);

        make_2d_magnetic_laplacian(128, 128, -1.75, 0.35, rp, ci, vals);
        bench_cudss(dss, "SparseLdlt H 2D 128^2:", 128 * 128, rp, ci, vals, CUDSS_MTYPE_HERMITIAN, 3);

        make_3d_magnetic_laplacian(16, 16, 16, -2.25, 0.35, rp, ci, vals);
        bench_cudss(dss, "SparseLdlt H 3D 16^3:", 16 * 16 * 16, rp, ci, vals, CUDSS_MTYPE_HERMITIAN, 3);

        make_2d_helmholtz_sym(128, 128, 1.5, 0.4, rp, ci, vals);
        bench_cudss(dss, "SparseLdlt S 2D 128^2:", 128 * 128, rp, ci, vals, CUDSS_MTYPE_SYMMETRIC, 3);

        make_3d_helmholtz_sym(16, 16, 16, 2.0, 0.4, rp, ci, vals);
        bench_cudss(dss, "SparseLdlt S 3D 16^3:", 16 * 16 * 16, rp, ci, vals, CUDSS_MTYPE_SYMMETRIC, 3);
    }
}

int main() {
    cublasHandle_t blas; cusparseHandle_t sp; cusolverDnHandle_t sol; cudssHandle_t dss;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));
    CHECK_CUDSS(cudssCreate(&dss));

    if (env_matches("SCALE_PREC", "f64")) {
        run_suite<cuDoubleComplex>(blas, sp, sol, dss);
    }
    if (env_matches("SCALE_PREC", "f32")) {
        run_suite<cuFloatComplex>(blas, sp, sol, dss);
    }

    CHECK_CUDSS(cudssDestroy(dss));
    CHECK_CUSOLVER(cusolverDnDestroy(sol));
    CHECK_CUSPARSE(cusparseDestroy(sp));
    CHECK_CUBLAS(cublasDestroy(blas));
    return 0;
}
