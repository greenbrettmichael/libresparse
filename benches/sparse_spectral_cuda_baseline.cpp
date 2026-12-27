// Native NVIDIA cuBLAS + cuSPARSE + cuSOLVER + cuDSS 0.7.0 reference benchmark
// matching benches/sparse_spectral.rs on identical workloads:
// 1. Preconditioned LOBPCG (cuSPARSE SpMM + cuBLAS GEMM + cuSPARSE IC(0) / Jacobi)
// 2. Thick-Restart Lanczos (cuSPARSE SpMV + cuBLAS GEMV/GEMM + small symmetric eig)
// 3. Krylov-Schur Arnoldi (cuSPARSE SpMV + cuBLAS GEMV/GEMM + small real Schur)
// 4. Shift-and-Invert Spectral Transformation (cuDSS 0.7.0 Symmetric LDLT & General LU
//    + cuBLAS Lanczos/Arnoldi)
// 5. Randomized & Truncated SVD (HMT: cuSPARSE SpMM / cuBLAS GEMM + cuSOLVER geqrf/orgqr/gesvd,
//    plus full dense cusolverDn*gesvd reference)
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/sparse_spectral_cuda_baseline.cpp \
//     -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/sparse_spectral_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/sparse_spectral_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

static double det_gauss(uint64_t seed) {
    double u1 = double((splitmix64(seed * 2 + 1) >> 11) + 1) * (1.0 / double((1ULL << 53) + 1));
    double u2 = double(splitmix64(seed * 2 + 2) >> 11) * (1.0 / double(1ULL << 53));
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

template <typename T> constexpr cudaDataType cuda_dtype();
template <> constexpr cudaDataType cuda_dtype<double>() { return CUDA_R_64F; }
template <> constexpr cudaDataType cuda_dtype<float>() { return CUDA_R_32F; }

template <typename T> constexpr const char* type_name();
template <> constexpr const char* type_name<double>() { return "f64"; }
template <> constexpr const char* type_name<float>() { return "f32"; }

// Typed cuBLAS wrappers
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const double* x, double* r) {
    return cublasDnrm2(h, n, x, 1, r);
}
static cublasStatus_t call_nrm2(cublasHandle_t h, int n, const float* x, float* r) {
    return cublasSnrm2(h, n, x, 1, r);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, double a, double* x) {
    return cublasDscal(h, n, &a, x, 1);
}
static cublasStatus_t call_scal(cublasHandle_t h, int n, float a, float* x) {
    return cublasSscal(h, n, &a, x, 1);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, double a, const double* x, double* y) {
    return cublasDaxpy(h, n, &a, x, 1, y, 1);
}
static cublasStatus_t call_axpy(cublasHandle_t h, int n, float a, const float* x, float* y) {
    return cublasSaxpy(h, n, &a, x, 1, y, 1);
}
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                double a, const double* A, int lda, const double* x, double b, double* y) {
    return cublasDgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}
static cublasStatus_t call_gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                float a, const float* A, int lda, const float* x, float b, float* y) {
    return cublasSgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}
static cublasStatus_t call_gemm(cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
                                int m, int n, int k, double a, const double* A, int lda,
                                const double* B, int ldb, double b, double* C, int ldc) {
    return cublasDgemm(h, opA, opB, m, n, k, &a, A, lda, B, ldb, &b, C, ldc);
}
static cublasStatus_t call_gemm(cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
                                int m, int n, int k, float a, const float* A, int lda,
                                const float* B, int ldb, float b, float* C, int ldc) {
    return cublasSgemm(h, opA, opB, m, n, k, &a, A, lda, B, ldb, &b, C, ldc);
}

// Typed cuSOLVER wrappers
static cusolverStatus_t call_geqrf_buf(cusolverDnHandle_t h, int m, int n, double* A, int lda, int* lwork) {
    return cusolverDnDgeqrf_bufferSize(h, m, n, A, lda, lwork);
}
static cusolverStatus_t call_geqrf_buf(cusolverDnHandle_t h, int m, int n, float* A, int lda, int* lwork) {
    return cusolverDnSgeqrf_bufferSize(h, m, n, A, lda, lwork);
}
static cusolverStatus_t call_geqrf(cusolverDnHandle_t h, int m, int n, double* A, int lda,
                                   double* tau, double* work, int lwork, int* info) {
    return cusolverDnDgeqrf(h, m, n, A, lda, tau, work, lwork, info);
}
static cusolverStatus_t call_geqrf(cusolverDnHandle_t h, int m, int n, float* A, int lda,
                                   float* tau, float* work, int lwork, int* info) {
    return cusolverDnSgeqrf(h, m, n, A, lda, tau, work, lwork, info);
}
static cusolverStatus_t call_orgqr_buf(cusolverDnHandle_t h, int m, int n, int k, const double* A, int lda,
                                       const double* tau, int* lwork) {
    return cusolverDnDorgqr_bufferSize(h, m, n, k, A, lda, tau, lwork);
}
static cusolverStatus_t call_orgqr_buf(cusolverDnHandle_t h, int m, int n, int k, const float* A, int lda,
                                       const float* tau, int* lwork) {
    return cusolverDnSorgqr_bufferSize(h, m, n, k, A, lda, tau, lwork);
}
static cusolverStatus_t call_orgqr(cusolverDnHandle_t h, int m, int n, int k, double* A, int lda,
                                   const double* tau, double* work, int lwork, int* info) {
    return cusolverDnDorgqr(h, m, n, k, A, lda, tau, work, lwork, info);
}
static cusolverStatus_t call_orgqr(cusolverDnHandle_t h, int m, int n, int k, float* A, int lda,
                                   const float* tau, float* work, int lwork, int* info) {
    return cusolverDnSorgqr(h, m, n, k, A, lda, tau, work, lwork, info);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork, double*) {
    return cusolverDnDgesvd_bufferSize(h, m, n, lwork);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lwork, float*) {
    return cusolverDnSgesvd_bufferSize(h, m, n, lwork);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt,
                                   int m, int n, double* A, int lda, double* S, double* U, int ldu,
                                   double* VT, int ldvt, double* work, int lwork, double* rwork, int* info) {
    return cusolverDnDgesvd(h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info);
}
static cusolverStatus_t call_gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt,
                                   int m, int n, float* A, int lda, float* S, float* U, int ldu,
                                   float* VT, int ldvt, float* work, int lwork, float* rwork, int* info) {
    return cusolverDnSgesvd(h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info);
}

// ============================================================================
// Small Host f64 Dense Spectral Helpers (for tiny projected m x m problems)
// ============================================================================

static void cpu_sym_eigen(int n, std::vector<double>& a, std::vector<double>& w, std::vector<double>& z) {
    // Cyclic Jacobi for small symmetric n x n (n <= 64), ascending eigenvalues.
    z.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) z[i + i * n] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int q = 0; q < n; ++q)
            for (int p = 0; p < q; ++p)
                off += a[p + q * n] * a[p + q * n];
        if (off < 1e-30) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = a[p + q * n];
                if (std::abs(apq) < 1e-16) continue;
                double app = a[p + p * n], aqq = a[q + q * n];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? 1.0 / (tau + std::hypot(1.0, tau))
                                        : -1.0 / (-tau + std::hypot(1.0, tau));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                a[p + p * n] = app - t * apq;
                a[q + q * n] = aqq + t * apq;
                a[p + q * n] = a[q + p * n] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = a[r + p * n], arq = a[r + q * n];
                    a[r + p * n] = a[p + r * n] = c * arp - s * arq;
                    a[r + q * n] = a[q + r * n] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double zrp = z[r + p * n], zrq = z[r + q * n];
                    z[r + p * n] = c * zrp - s * zrq;
                    z[r + q * n] = s * zrp + c * zrq;
                }
            }
        }
    }
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int i, int j) { return a[i + i * n] < a[j + j * n]; });
    w.resize(n);
    std::vector<double> z_sorted(n * n);
    for (int j = 0; j < n; ++j) {
        w[j] = a[idx[j] + idx[j] * n];
        for (int i = 0; i < n; ++i) z_sorted[i + j * n] = z[i + idx[j] * n];
    }
    z.swap(z_sorted);
}

// ============================================================================
// Matrix Generators (identical to benches/sparse_spectral.rs)
// ============================================================================

template <typename T>
struct HostCsr {
    int m, n, nnz;
    std::vector<int> rp, ci;
    std::vector<T> vals;
};

template <typename T>
HostCsr<T> build_poisson_2d(int g, double shift = 0.0) {
    int n = g * g;
    HostCsr<T> a{n, n, 0, {0}, {}, {}};
    a.ci.reserve(5 * n);
    a.vals.reserve(5 * n);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0)); }
            a.ci.push_back(u); a.vals.push_back(T(4.0 - shift));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    a.nnz = (int)a.ci.size();
    return a;
}

template <typename T>
HostCsr<T> build_poisson_3d(int g, double shift = 0.0) {
    int n = g * g * g;
    HostCsr<T> a{n, n, 0, {0}, {}, {}};
    a.ci.reserve(7 * n);
    a.vals.reserve(7 * n);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = (z * g + y) * g + x;
                if (z > 0) { a.ci.push_back(u - g * g); a.vals.push_back(T(-1.0)); }
                if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0)); }
                if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0)); }
                a.ci.push_back(u); a.vals.push_back(T(6.0 - shift));
                if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0)); }
                if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0)); }
                if (z + 1 < g) { a.ci.push_back(u + g * g); a.vals.push_back(T(-1.0)); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    a.nnz = (int)a.ci.size();
    return a;
}

template <typename T>
HostCsr<T> build_conv_diff_2d(int g, double bx, double by, double shift = 0.0) {
    int n = g * g;
    HostCsr<T> a{n, n, 0, {0}, {}, {}};
    a.ci.reserve(5 * n);
    a.vals.reserve(5 * n);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(-1.0 - by)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(-1.0 - bx)); }
            a.ci.push_back(u); a.vals.push_back(T(4.0 - shift));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(-1.0 + bx)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(-1.0 + by)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    a.nnz = (int)a.ci.size();
    return a;
}

template <typename T>
HostCsr<T> build_sparse_rsvd_matrix(int m, int n, int nnz_per_row) {
    HostCsr<T> a{m, n, 0, {0}, {}, {}};
    a.ci.reserve((size_t)m * nnz_per_row);
    a.vals.reserve((size_t)m * nnz_per_row);
    std::vector<int> row_cols;
    row_cols.reserve(nnz_per_row);
    for (int i = 0; i < m; ++i) {
        row_cols.clear();
        uint64_t s = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 17ULL;
        while ((int)row_cols.size() < nnz_per_row) {
            s = splitmix64(s);
            int c = (int)(s % (uint64_t)n);
            if (std::find(row_cols.begin(), row_cols.end(), c) == row_cols.end())
                row_cols.push_back(c);
        }
        std::sort(row_cols.begin(), row_cols.end());
        double phase_i = double(i) * 0.0013;
        for (int idx = 0; idx < nnz_per_row; ++idx) {
            int c = row_cols[idx];
            double phase_c = double(c) * 0.0029;
            double low_rank = std::sin(phase_i) * std::cos(phase_c)
                + 0.6 * std::cos(2.0 * phase_i) * std::sin(2.0 * phase_c)
                + 0.35 * std::sin(3.0 * phase_i) * std::sin(3.0 * phase_c)
                + 0.2 * std::cos(5.0 * phase_i) * std::cos(5.0 * phase_c);
            double noise = 0.05 * det_val((uint64_t)i * nnz_per_row + idx + 101ULL);
            a.ci.push_back(c);
            a.vals.push_back(T(low_rank + noise));
        }
        a.rp.push_back((int)a.ci.size());
    }
    a.nnz = (int)a.ci.size();
    return a;
}

template <typename T>
HostCsr<T> transpose_csr(const HostCsr<T>& a) {
    HostCsr<T> at{a.n, a.m, a.nnz, std::vector<int>(a.n + 1, 0), std::vector<int>(a.nnz), std::vector<T>(a.nnz)};
    for (int k = 0; k < a.nnz; ++k) at.rp[a.ci[k] + 1]++;
    for (int i = 0; i < a.n; ++i) at.rp[i + 1] += at.rp[i];
    std::vector<int> cur = at.rp;
    for (int r = 0; r < a.m; ++r) {
        for (int k = a.rp[r]; k < a.rp[r + 1]; ++k) {
            int c = a.ci[k];
            int dst = cur[c]++;
            at.ci[dst] = r;
            at.vals[dst] = a.vals[k];
        }
    }
    return at;
}

template <typename T>
std::vector<T> build_dense_rsvd_matrix(int m, int n) {
    std::vector<T> data((size_t)m * n, T(0));
    int r = 12;
    std::vector<double> u_fac((size_t)m * r), v_fac((size_t)n * r);
    for (int p = 0; p < r; ++p) {
        double sigma = 20.0 * std::pow(0.75, p);
        double scale = sigma / std::pow(double(m) * double(n), 0.25);
        for (int i = 0; i < m; ++i) u_fac[i + p * m] = scale * det_val((uint64_t)p * m + i + 1);
        for (int j = 0; j < n; ++j) v_fac[j + p * n] = det_val((uint64_t)p * n + j + 500000);
    }
    for (int j = 0; j < n; ++j) {
        size_t off = (size_t)j * m;
        for (int i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int p = 0; p < r; ++p) acc += u_fac[i + p * m] * v_fac[j + p * n];
            acc += 1e-3 * det_val(off + i + 9000001ULL);
            data[off + i] = T(acc);
        }
    }
    return data;
}

// ============================================================================
// Native CUDA Thick-Restart Lanczos (cuBLAS + custom Op callback)
// ============================================================================

template <typename T, typename ApplyOp>
struct LanczosOut {
    int restarts;
    int matvecs;
    bool converged;
    double lam0;
};

template <typename T, typename ApplyOp>
LanczosOut<T, ApplyOp> run_cuda_lanczos(
    cublasHandle_t cublas, int n, int k, int m, bool largest, double tol, int max_restarts,
    ApplyOp&& apply_op, T* d_V, T* d_Vtmp, T* d_w, T* d_h, T* d_Q)
{
    std::vector<T> h_init(n);
    for (int i = 0; i < n; ++i) h_init[i] = T(det_gauss((uint64_t)i + 70001ULL));
    CHECK_CUDA(cudaMemcpy(d_V, h_init.data(), (size_t)n * sizeof(T), cudaMemcpyHostToDevice));
    T nrm = 0;
    CHECK_CUBLAS(call_nrm2(cublas, n, d_V, &nrm));
    CHECK_CUBLAS(call_scal(cublas, n, T(1.0 / double(nrm)), d_V));

    std::vector<double> H(m * m, 0.0);
    std::vector<T> h_host(m), h_corr(m), Q_host(m * m);
    int start = 0;
    int matvecs = 0;
    bool converged = false;
    double lam0 = 0.0;
    int restarts = 0;

    for (int cycle = 0; cycle < max_restarts; ++cycle) {
        restarts = cycle + 1;
        int cur_m = m;
        double beta_end = 0.0;

        for (int j = start; j < m; ++j) {
            apply_op(d_V + (size_t)j * n, d_w);
            matvecs++;
            int cols = j + 1;
            // CGS2 GPU orthogonalization against V[:, 0..cols]
            CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_T, n, cols, T(1), d_V, n, d_w, T(0), d_h));
            CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n, cols, T(-1), d_V, n, d_h, T(1), d_w));
            CHECK_CUDA(cudaMemcpy(h_host.data(), d_h, cols * sizeof(T), cudaMemcpyDeviceToHost));

            CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_T, n, cols, T(1), d_V, n, d_w, T(0), d_h));
            CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n, cols, T(-1), d_V, n, d_h, T(1), d_w));
            CHECK_CUDA(cudaMemcpy(h_corr.data(), d_h, cols * sizeof(T), cudaMemcpyDeviceToHost));

            if (j == start && start > 0) {
                for (int r = 0; r < start; ++r) {
                    double v = double(h_host[r]) + double(h_corr[r]);
                    H[r + j * m] = v;
                    H[j + r * m] = v;
                }
            }
            H[j + j * m] = double(h_host[j]) + double(h_corr[j]);

            T beta = 0;
            CHECK_CUBLAS(call_nrm2(cublas, n, d_w, &beta));
            double bd = double(beta);
            if (j + 1 < m) {
                if (bd < 1e-13) {
                    cur_m = j + 1;
                    beta_end = 0.0;
                    break;
                }
                H[(j + 1) + j * m] = bd;
                H[j + (j + 1) * m] = bd;
                CHECK_CUDA(cudaMemcpy(d_V + (size_t)(j + 1) * n, d_w, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUBLAS(call_scal(cublas, n, T(1.0 / bd), d_V + (size_t)(j + 1) * n));
            } else {
                beta_end = bd;
            }
        }

        // Solve cur_m x cur_m projected symmetric problem on host
        std::vector<double> Hsub(cur_m * cur_m, 0.0);
        for (int c = 0; c < cur_m; ++c)
            for (int r = 0; r < cur_m; ++r)
                Hsub[r + c * cur_m] = 0.5 * (H[r + c * m] + H[c + r * m]);
        std::vector<double> evals, evecs;
        cpu_sym_eigen(cur_m, Hsub, evals, evecs);

        std::vector<int> order(cur_m);
        std::iota(order.begin(), order.end(), 0);
        if (largest) std::reverse(order.begin(), order.end());

        int nconv = 0;
        for (int i = 0; i < k && i < cur_m; ++i) {
            int oi = order[i];
            double res = beta_end * std::abs(evecs[(cur_m - 1) + oi * cur_m]);
            if (res <= tol * std::max(1.0, std::abs(evals[oi]))) nconv++;
        }
        lam0 = evals[order[0]];
        if (nconv >= k) {
            converged = true;
            break;
        }

        // Thick restart: keep p Ritz vectors
        int p = std::min(cur_m - 1, std::max(k + (m - k) / 2, k + 4));
        p = std::min(p, m - 2);
        for (int j = 0; j < p; ++j) {
            int oj = order[j];
            for (int r = 0; r < cur_m; ++r) Q_host[r + j * cur_m] = T(evecs[r + oj * cur_m]);
        }
        CHECK_CUDA(cudaMemcpy(d_Q, Q_host.data(), (size_t)cur_m * p * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, p, cur_m, T(1), d_V, n, d_Q, cur_m, T(0), d_Vtmp, n));
        CHECK_CUDA(cudaMemcpy(d_V, d_Vtmp, (size_t)n * p * sizeof(T), cudaMemcpyDeviceToDevice));
        // Place normalized residual into column p
        CHECK_CUDA(cudaMemcpy(d_V + (size_t)p * n, d_w, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
        if (beta_end > 1e-14) {
            CHECK_CUBLAS(call_scal(cublas, n, T(1.0 / beta_end), d_V + (size_t)p * n));
        }

        std::fill(H.begin(), H.end(), 0.0);
        for (int j = 0; j < p; ++j) {
            int oj = order[j];
            H[j + j * m] = evals[oj];
            double b_j = beta_end * evecs[(cur_m - 1) + oj * cur_m];
            H[p + j * m] = b_j;
            H[j + p * m] = b_j;
        }
        start = p;
    }
    return {restarts, matvecs, converged, lam0};
}

// ============================================================================
// Suite 1: Lanczos Benchmark (cuSPARSE SpMV + cuBLAS)
// ============================================================================

template <typename T>
void bench_lanczos_cuda(cublasHandle_t cublas, cusparseHandle_t cusparse) {
    printf("\n=== Section 2 CUDA Baseline: Thick-Restart Lanczos [cuSPARSE+cuBLAS / %s] ===\n", type_name<T>());
    double tol = sizeof(T) == 8 ? 1e-8 : 1e-4;
    int k = 8, m = 48;

    struct Case { const char* name; HostCsr<T> mat; bool do_sa; };
    std::vector<Case> cases;
    cases.push_back({"2D 256^2", build_poisson_2d<T>(256), true});
    cases.push_back({"2D 512^2", build_poisson_2d<T>(512), false});
    cases.push_back({"3D 48^3 ", build_poisson_3d<T>(48), true});

    for (auto& c : cases) {
        int n = c.mat.n, nnz = c.mat.nnz;
        int *d_rp, *d_ci; T *d_val, *d_V, *d_Vtmp, *d_w, *d_h, *d_Q;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_V, (size_t)n * m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Vtmp, (size_t)n * m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_h, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Q, m * m * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, c.mat.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, c.mat.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, c.mat.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t spA;
        cusparseDnVecDescr_t vx, vy;
        CHECK_CUSPARSE(cusparseCreateCsr(&spA, n, n, nnz, d_rp, d_ci, d_val,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx, n, d_V, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vy, n, d_w, cuda_dtype<T>()));
        T alpha = T(1), beta = T(0);
        size_t buf_sz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, spA, vx, &beta, vy, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max<size_t>(buf_sz, 16)));
        CHECK_CUSPARSE(cusparseSpMV_preprocess(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, spA, vx, &beta, vy, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));

        auto apply = [&](const T* x, T* y) {
            CHECK_CUSPARSE(cusparseDnVecSetValues(vx, (void*)x));
            CHECK_CUSPARSE(cusparseDnVecSetValues(vy, (void*)y));
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, spA, vx, &beta, vy, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        };

        std::vector<bool> dirs = c.do_sa ? std::vector<bool>{true, false} : std::vector<bool>{true};
        for (bool largest : dirs) {
            run_cuda_lanczos<T>(cublas, n, k, m, largest, tol, 250, apply, d_V, d_Vtmp, d_w, d_h, d_Q);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            int r_cnt = 0, mv = 0; double lam0 = 0.0; bool conv = false;
            for (int it = 0; it < 3; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                auto out = run_cuda_lanczos<T>(cublas, n, k, m, largest, tol, 250, apply, d_V, d_Vtmp, d_w, d_h, d_Q);
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                r_cnt = out.restarts; mv = out.matvecs; lam0 = out.lam0; conv = out.converged;
            }
            printf("  cuSPARSE Lanczos(%s) %s (n=%-6d, k=%d, m=%d): %7.2f ms (%3d restarts, %4d mv, conv=%d, lam0=%.6f)\n",
                   largest ? "LA" : "SA", c.name, n, k, m, median(times) * 1e3, r_cnt, mv, (int)conv, lam0);
        }

        CHECK_CUDA(cudaFree(d_buf));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vx)); CHECK_CUSPARSE(cusparseDestroyDnVec(vy));
        CHECK_CUSPARSE(cusparseDestroySpMat(spA));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));
        CHECK_CUDA(cudaFree(d_V)); CHECK_CUDA(cudaFree(d_Vtmp)); CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_h)); CHECK_CUDA(cudaFree(d_Q));
    }
}

// ============================================================================
// Suite 2: Shift-and-Invert Benchmark (cuDSS 0.7.0 LDLT & LU + cuBLAS Lanczos)
// ============================================================================

template <typename T>
void bench_shift_invert_cuda(cublasHandle_t cublas, cudssHandle_t cudss) {
    printf("\n=== Section 4 CUDA Baseline: Shift-and-Invert [cuDSS 0.7.0 + cuBLAS / %s] ===\n", type_name<T>());
    double tol = sizeof(T) == 8 ? 1e-8 : 1e-4;
    double sigma = 0.5;
    int k = 8, m = 28;

    struct Case { const char* name; HostCsr<T> mat; bool sym; };
    std::vector<Case> cases;
    cases.push_back({"2D 128^2", build_poisson_2d<T>(128, sigma), true});
    cases.push_back({"2D 256^2", build_poisson_2d<T>(256, sigma), true});
    cases.push_back({"3D 24^3 ", build_poisson_3d<T>(24, sigma), true});
    cases.push_back({"CD 128^2", build_conv_diff_2d<T>(128, 0.35, 0.25, sigma), false});

    for (auto& c : cases) {
        int n = c.mat.n, nnz = c.mat.nnz;
        int *d_rp, *d_ci; T *d_val, *d_V, *d_Vtmp, *d_w, *d_h, *d_Q, *d_rhs, *d_sol;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_V, (size_t)n * m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Vtmp, (size_t)n * m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_h, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Q, m * m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rhs, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sol, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, c.mat.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, c.mat.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, c.mat.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg; cudssData_t data; cudssMatrix_t mA, mB, mX;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));
        cudssMatrixType_t mtype = c.sym ? CUDSS_MTYPE_SYMMETRIC : CUDSS_MTYPE_GENERAL;
        CHECK_CUDSS(cudssMatrixCreateCsr(&mA, n, n, nnz, d_rp, nullptr, d_ci, d_val,
            CUDA_R_32I, cuda_dtype<T>(), mtype, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&mB, n, 1, n, d_rhs, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&mX, n, 1, n, d_sol, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDA(cudaDeviceSynchronize());
        auto tf = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, mA, mX, mB));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, mA, mX, mB));
        CHECK_CUDA(cudaDeviceSynchronize());
        double factor_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count() * 1e3;

        auto apply = [&](const T* x, T* y) {
            CHECK_CUDSS(cudssMatrixSetValues(mB, (void*)x));
            CHECK_CUDSS(cudssMatrixSetValues(mX, (void*)y));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, mA, mX, mB));
        };

        if (c.sym) {
            // Run full Thick-Restart Lanczos on (A - sigma I)^{-1} targeting LargestMagnitude (via LA/SA or |mu|)
            // For sigma=0.5 on Poisson, eigenvalues cluster closely on both sides; time single-solve + Lanczos(LA)
            run_cuda_lanczos<T>(cublas, n, k, m, true, tol, 50, apply, d_V, d_Vtmp, d_w, d_h, d_Q);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            int mv = 0; double mu0 = 0.0;
            for (int it = 0; it < 3; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                auto out = run_cuda_lanczos<T>(cublas, n, k, m, true, tol, 50, apply, d_V, d_Vtmp, d_w, d_h, d_Q);
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                mv = out.matvecs; mu0 = out.lam0;
            }
            printf("  cuDSS ShiftInv-Sym    %s (n=%-5d, k=%d): factor=%7.2f ms | eig=%7.2f ms (%3d solves, nearest=%.6f)\n",
                   c.name, n, k, factor_ms, median(times) * 1e3, mv, sigma + 1.0 / mu0);
        } else {
            // Non-symmetric: measure 1 cuDSS LU solve x 28 solves (1 Arnoldi cycle equivalent) + per-solve latency
            CHECK_CUDA(cudaMemset(d_rhs, 0, n * sizeof(T)));
            apply(d_rhs, d_sol);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                for (int s = 0; s < 28; ++s) apply(d_rhs, d_sol);
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            double s28_ms = median(times) * 1e3;
            printf("  cuDSS ShiftInv-NonSym %s (n=%-5d, k=%d): factor=%7.2f ms | 28-solves=%7.2f ms (%.3f ms/solve)\n",
                   c.name, n, k, factor_ms, s28_ms, s28_ms / 28.0);
        }

        CHECK_CUDSS(cudssMatrixDestroy(mA)); CHECK_CUDSS(cudssMatrixDestroy(mB)); CHECK_CUDSS(cudssMatrixDestroy(mX));
        CHECK_CUDSS(cudssDataDestroy(cudss, data)); CHECK_CUDSS(cudssConfigDestroy(cfg));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));
        CHECK_CUDA(cudaFree(d_V)); CHECK_CUDA(cudaFree(d_Vtmp)); CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_h)); CHECK_CUDA(cudaFree(d_Q));
        CHECK_CUDA(cudaFree(d_rhs)); CHECK_CUDA(cudaFree(d_sol));
    }
}

// ============================================================================
// Suite 3: Randomized & Truncated SVD (HMT) + Full Dense cuSOLVER gesvd
// ============================================================================

template <typename T>
void gpu_thin_qr(cusolverDnHandle_t cusolver, int m, int l, T* d_A, T* d_tau, T* d_work, int lwork, int* d_info) {
    CHECK_CUSOLVER(call_geqrf(cusolver, m, l, d_A, m, d_tau, d_work, lwork, d_info));
    CHECK_CUSOLVER(call_orgqr(cusolver, m, l, l, d_A, m, d_tau, d_work, lwork, d_info));
}

template <typename T>
void bench_rsvd_cuda(cublasHandle_t cublas, cusparseHandle_t cusparse, cusolverDnHandle_t cusolver) {
    printf("\n=== Section 5 CUDA Baseline: Randomized SVD (HMT) [cuSPARSE+cuBLAS+cuSOLVER / %s] ===\n", type_name<T>());
    int p = 10, q = 2;

    // 1. Sparse 100K x 40K (nnz = 1.6M)
    {
        int m = 100000, n = 40000;
        HostCsr<T> a = build_sparse_rsvd_matrix<T>(m, n, 16);
        HostCsr<T> at = transpose_csr(a);

        int *d_rp, *d_ci, *d_trp, *d_tci, *d_info;
        T *d_val, *d_tval;
        CHECK_CUDA(cudaMalloc(&d_rp, (m + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, a.nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, a.nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, at.nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tval, at.nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), a.nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, a.vals.data(), a.nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trp, at.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tci, at.ci.data(), at.nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tval, at.vals.data(), at.nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t spA, spAT;
        CHECK_CUSPARSE(cusparseCreateCsr(&spA, m, n, a.nnz, d_rp, d_ci, d_val,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&spAT, n, m, at.nnz, d_trp, d_tci, d_tval,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));

        for (int k : {16, 32}) {
            int l = k + p;
            std::vector<T> h_omega((size_t)n * l);
            for (size_t i = 0; i < h_omega.size(); ++i) h_omega[i] = T(det_gauss(i + 99));

            T *d_Omega, *d_Y, *d_Z, *d_B, *d_S, *d_Uhat, *d_VT, *d_U, *d_tau;
            CHECK_CUDA(cudaMalloc(&d_Omega, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Y, (size_t)m * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Z, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * l * sizeof(T))); // B^T is n x l (tall) for gesvd!
            CHECK_CUDA(cudaMalloc(&d_S, l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Uhat, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_VT, (size_t)l * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * k * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, l * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_Omega, h_omega.data(), (size_t)n * l * sizeof(T), cudaMemcpyHostToDevice));

            cusparseDnMatDescr_t dnOmega, dnY, dnZ;
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnOmega, n, l, n, d_Omega, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnY, m, l, m, d_Y, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&dnZ, n, l, n, d_Z, cuda_dtype<T>(), CUSPARSE_ORDER_COL));

            T alpha = T(1), beta = T(0);
            size_t b1 = 0, b2 = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, spA, dnOmega, &beta, dnY, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &b1));
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, spAT, dnY, &beta, dnZ, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &b2));
            void* d_spmm_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_spmm_buf, std::max<size_t>({b1, b2, 16})));

            int lw1 = 0, lw2 = 0, lw3 = 0, lw4 = 0, lw5 = 0;
            CHECK_CUSOLVER(call_geqrf_buf(cusolver, m, l, d_Y, m, &lw1));
            CHECK_CUSOLVER(call_orgqr_buf(cusolver, m, l, l, d_Y, m, d_tau, &lw2));
            CHECK_CUSOLVER(call_geqrf_buf(cusolver, n, l, d_Z, n, &lw3));
            CHECK_CUSOLVER(call_orgqr_buf(cusolver, n, l, l, d_Z, n, d_tau, &lw4));
            CHECK_CUSOLVER(call_gesvd_buf(cusolver, n, l, &lw5, (T*)nullptr));
            int lwork = std::max({lw1, lw2, lw3, lw4, lw5, 16});
            T* d_work = nullptr; T* d_rwork = nullptr;
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)std::max(l, 16) * sizeof(T)));

            auto run_once = [&]() {
                CHECK_CUSPARSE(cusparseDnMatSetValues(dnOmega, d_Omega));
                CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, spA, dnOmega, &beta, dnY, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                gpu_thin_qr(cusolver, m, l, d_Y, d_tau, d_work, lwork, d_info);
                for (int pi = 0; pi < q; ++pi) {
                    CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, spAT, dnY, &beta, dnZ, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                    gpu_thin_qr(cusolver, n, l, d_Z, d_tau, d_work, lwork, d_info);
                    CHECK_CUSPARSE(cusparseDnMatSetValues(dnOmega, d_Z));
                    CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, spA, dnOmega, &beta, dnY, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                    gpu_thin_qr(cusolver, m, l, d_Y, d_tau, d_work, lwork, d_info);
                }
                // B^T = A^T * Q (n x l, tall -> gesvd directly!)
                CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, spAT, dnY, &beta, dnZ, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
                CHECK_CUDA(cudaMemcpy(d_B, d_Z, (size_t)n * l * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUSOLVER(call_gesvd(cusolver, 'S', 'S', n, l, d_B, n, d_S, d_Uhat, n, d_VT, l, d_work, lwork, d_rwork, d_info));
                // U = Q * (VT^T)[:, 0..k]
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, m, k, l, T(1), d_Y, m, d_VT, l, T(0), d_U, m));
            };

            run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                run_once();
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            T s0 = 0;
            CHECK_CUDA(cudaMemcpy(&s0, d_S, sizeof(T), cudaMemcpyDeviceToHost));
            printf("  cuSPARSE rsvd_csr   %dx%d (nnz=1.60M, k=%2d, p=10, q=2): %7.2f ms (sigma0=%.3f)\n",
                   m, n, k, median(times) * 1e3, double(s0));

            CHECK_CUDA(cudaFree(d_work)); CHECK_CUDA(cudaFree(d_rwork)); CHECK_CUDA(cudaFree(d_spmm_buf));
            CHECK_CUSPARSE(cusparseDestroyDnMat(dnOmega)); CHECK_CUSPARSE(cusparseDestroyDnMat(dnY)); CHECK_CUSPARSE(cusparseDestroyDnMat(dnZ));
            CHECK_CUDA(cudaFree(d_Omega)); CHECK_CUDA(cudaFree(d_Y)); CHECK_CUDA(cudaFree(d_Z));
            CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_S)); CHECK_CUDA(cudaFree(d_Uhat));
            CHECK_CUDA(cudaFree(d_VT)); CHECK_CUDA(cudaFree(d_U)); CHECK_CUDA(cudaFree(d_tau));
        }
        CHECK_CUSPARSE(cusparseDestroySpMat(spA)); CHECK_CUSPARSE(cusparseDestroySpMat(spAT));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val));
        CHECK_CUDA(cudaFree(d_trp)); CHECK_CUDA(cudaFree(d_tci)); CHECK_CUDA(cudaFree(d_tval));
        CHECK_CUDA(cudaFree(d_info));
    }

    // 2. Dense 4096 x 2048 (rSVD vs full cuSOLVER gesvd)
    {
        int m = 4096, n = 2048;
        std::vector<T> h_A = build_dense_rsvd_matrix<T>(m, n);
        T* d_A; int* d_info;
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));

        for (int k : {16, 32}) {
            int l = k + p;
            std::vector<T> h_omega((size_t)n * l);
            for (size_t i = 0; i < h_omega.size(); ++i) h_omega[i] = T(det_gauss(i + 99));

            T *d_Omega, *d_Y, *d_Z, *d_B, *d_S, *d_Uhat, *d_VT, *d_U, *d_tau;
            CHECK_CUDA(cudaMalloc(&d_Omega, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Y, (size_t)m * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Z, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_S, l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_Uhat, (size_t)n * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_VT, (size_t)l * l * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * k * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_tau, l * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_Omega, h_omega.data(), (size_t)n * l * sizeof(T), cudaMemcpyHostToDevice));

            int lw1 = 0, lw2 = 0, lw3 = 0, lw4 = 0, lw5 = 0;
            CHECK_CUSOLVER(call_geqrf_buf(cusolver, m, l, d_Y, m, &lw1));
            CHECK_CUSOLVER(call_orgqr_buf(cusolver, m, l, l, d_Y, m, d_tau, &lw2));
            CHECK_CUSOLVER(call_geqrf_buf(cusolver, n, l, d_Z, n, &lw3));
            CHECK_CUSOLVER(call_orgqr_buf(cusolver, n, l, l, d_Z, n, d_tau, &lw4));
            CHECK_CUSOLVER(call_gesvd_buf(cusolver, n, l, &lw5, (T*)nullptr));
            int lwork = std::max({lw1, lw2, lw3, lw4, lw5, 16});
            T* d_work = nullptr; T* d_rwork = nullptr;
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)std::max(l, 16) * sizeof(T)));

            auto run_once = [&]() {
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, l, n, T(1), d_A, m, d_Omega, n, T(0), d_Y, m));
                gpu_thin_qr(cusolver, m, l, d_Y, d_tau, d_work, lwork, d_info);
                for (int pi = 0; pi < q; ++pi) {
                    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, l, m, T(1), d_A, m, d_Y, m, T(0), d_Z, n));
                    gpu_thin_qr(cusolver, n, l, d_Z, d_tau, d_work, lwork, d_info);
                    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, l, n, T(1), d_A, m, d_Z, n, T(0), d_Y, m));
                    gpu_thin_qr(cusolver, m, l, d_Y, d_tau, d_work, lwork, d_info);
                }
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, l, m, T(1), d_A, m, d_Y, m, T(0), d_B, n));
                CHECK_CUSOLVER(call_gesvd(cusolver, 'S', 'S', n, l, d_B, n, d_S, d_Uhat, n, d_VT, l, d_work, lwork, d_rwork, d_info));
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, m, k, l, T(1), d_Y, m, d_VT, l, T(0), d_U, m));
            };

            run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> times;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                run_once();
                CHECK_CUDA(cudaDeviceSynchronize());
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            double ms = median(times) * 1e3;
            double flops = double(2 * q + 2) * 2.0 * double(m) * double(n) * double(l);
            double gflops = flops / (ms * 1e-3) / 1e9;
            T s0 = 0;
            CHECK_CUDA(cudaMemcpy(&s0, d_S, sizeof(T), cudaMemcpyDeviceToHost));
            printf("  cuBLAS   rsvd_dense %dx%d (k=%2d, p=10, q=2):             %7.2f ms (%6.1f GFLOP/s, sigma0=%.3f)\n",
                   m, n, k, ms, gflops, double(s0));

            CHECK_CUDA(cudaFree(d_work)); CHECK_CUDA(cudaFree(d_rwork));
            CHECK_CUDA(cudaFree(d_Omega)); CHECK_CUDA(cudaFree(d_Y)); CHECK_CUDA(cudaFree(d_Z));
            CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_S)); CHECK_CUDA(cudaFree(d_Uhat));
            CHECK_CUDA(cudaFree(d_VT)); CHECK_CUDA(cudaFree(d_U)); CHECK_CUDA(cudaFree(d_tau));
        }

        // Full dense cusolverDn*gesvd reference on 4096 x 2048
        {
            T *d_Acpy, *d_S, *d_U, *d_VT;
            CHECK_CUDA(cudaMalloc(&d_Acpy, (size_t)m * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_S, n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * n * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_VT, (size_t)n * n * sizeof(T)));
            int lwork = 0;
            CHECK_CUSOLVER(call_gesvd_buf(cusolver, m, n, &lwork, (T*)nullptr));
            T *d_work, *d_rwork;
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)n * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_Acpy, d_A, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(call_gesvd(cusolver, 'S', 'S', m, n, d_Acpy, m, d_S, d_U, m, d_VT, n, d_work, lwork, d_rwork, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
            T s0 = 0;
            CHECK_CUDA(cudaMemcpy(&s0, d_S, sizeof(T), cudaMemcpyDeviceToHost));
            printf("  cuSOLVER full gesvd %dx%d (exact all %d sv):         %7.2f ms (sigma0=%.3f)\n",
                   m, n, n, ms, double(s0));
            CHECK_CUDA(cudaFree(d_Acpy)); CHECK_CUDA(cudaFree(d_S)); CHECK_CUDA(cudaFree(d_U));
            CHECK_CUDA(cudaFree(d_VT)); CHECK_CUDA(cudaFree(d_work)); CHECK_CUDA(cudaFree(d_rwork));
        }

        CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_info));
    }
}

// ============================================================================
// Suite 0: Preconditioned LOBPCG (cuSPARSE SpMM + cuBLAS GEMM + Jacobi / IC(0))
// ============================================================================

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
static int svqb_ortho_cuda(cublasHandle_t cublas, int n, int m, T* d_V, T* d_AV,
                           T* d_G, T* d_T, T* d_Vtmp, T* d_AVtmp, double tau_drop) {
    if (m <= 0) return 0;
    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, m, n, T(1), d_V, n, d_V, n, T(0), d_G, m));
    std::vector<T> hG(m * m);
    CHECK_CUDA(cudaMemcpy(hG.data(), d_G, (size_t)m * m * sizeof(T), cudaMemcpyDeviceToHost));
    std::vector<double> G(m * m);
    for (int i = 0; i < m * m; ++i) G[i] = double(hG[i]);
    double dmax = 0.0;
    for (int i = 0; i < m; ++i) dmax = std::max(dmax, G[i + i * m]);
    double dfloor = std::max(dmax * tau_drop, 1e-300);
    std::vector<int> alive; std::vector<double> invd;
    for (int i = 0; i < m; ++i) {
        if (G[i + i * m] > dfloor) { alive.push_back(i); invd.push_back(1.0 / std::sqrt(G[i + i * m])); }
    }
    int ma = (int)alive.size();
    if (ma == 0) return 0;
    std::vector<double> C(ma * ma);
    for (int j = 0; j < ma; ++j)
        for (int i = 0; i < ma; ++i)
            C[i + j * ma] = invd[i] * G[alive[i] + alive[j] * m] * invd[j];
    std::vector<double> ev, Z;
    cpu_sym_eigen(ma, C, ev, Z);
    double smax = ev.back();
    if (smax <= 0.0) return 0;
    std::vector<int> keep;
    for (int i = 0; i < ma; ++i) if (ev[i] > smax * tau_drop) keep.push_back(i);
    int mk = (int)keep.size();
    if (mk == 0) return 0;
    std::vector<T> hT(m * mk, T(0));
    for (int oc = 0; oc < mk; ++oc) {
        int ei = keep[oc];
        double invs = 1.0 / std::sqrt(ev[ei]);
        for (int ic = 0; ic < ma; ++ic)
            hT[alive[ic] + oc * m] = T(invd[ic] * Z[ic + ei * ma] * invs);
    }
    CHECK_CUDA(cudaMemcpy(d_T, hT.data(), (size_t)m * mk * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, mk, m, T(1), d_V, n, d_T, m, T(0), d_Vtmp, n));
    CHECK_CUDA(cudaMemcpy(d_V, d_Vtmp, (size_t)n * mk * sizeof(T), cudaMemcpyDeviceToDevice));
    if (d_AV) {
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, mk, m, T(1), d_AV, n, d_T, m, T(0), d_AVtmp, n));
        CHECK_CUDA(cudaMemcpy(d_AV, d_AVtmp, (size_t)n * mk * sizeof(T), cudaMemcpyDeviceToDevice));
    }
    return mk;
}

template <typename T, typename ApplyMat, typename ApplyPrec>
struct LobpcgOut { int iters; bool conv; double lam0; };

template <typename T, typename ApplyMat, typename ApplyPrec>
LobpcgOut<T, ApplyMat, ApplyPrec> run_cuda_lobpcg(
    cublasHandle_t cublas, int n, int k, int bsz, double tol, int max_iter,
    ApplyMat&& apply_a, ApplyPrec&& apply_m,
    T* d_S, T* d_AS, T* d_R, T* d_Tmp1, T* d_Tmp2, T* d_G, T* d_T)
{
    double eps = sizeof(T) == 8 ? 2.22e-16 : 1.19e-7;
    double tau_drop = eps * 100.0;
    int max_s = 3 * bsz;

    std::vector<T> hX((size_t)n * bsz);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = T(det_gauss(i + 42));
    CHECK_CUDA(cudaMemcpy(d_S, hX.data(), (size_t)n * bsz * sizeof(T), cudaMemcpyHostToDevice));
    int nx = svqb_ortho_cuda(cublas, n, bsz, d_S, (T*)nullptr, d_G, d_T, d_Tmp1, d_Tmp2, tau_drop);
    apply_a(d_S, d_AS, nx);

    // Initial Rayleigh-Ritz on X
    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nx, nx, n, T(1), d_S, n, d_AS, n, T(0), d_G, nx));
    std::vector<T> hH(max_s * max_s);
    CHECK_CUDA(cudaMemcpy(hH.data(), d_G, (size_t)nx * nx * sizeof(T), cudaMemcpyDeviceToHost));
    std::vector<double> H(nx * nx), evals, evecs;
    for (int j = 0; j < nx; ++j)
        for (int i = 0; i < nx; ++i) H[i + j * nx] = 0.5 * (double(hH[i + j * nx]) + double(hH[j + i * nx]));
    cpu_sym_eigen(nx, H, evals, evecs);
    std::vector<T> hC(nx * nx);
    for (int i = 0; i < nx * nx; ++i) hC[i] = T(evecs[i]);
    CHECK_CUDA(cudaMemcpy(d_T, hC.data(), (size_t)nx * nx * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, nx, T(1), d_S, n, d_T, nx, T(0), d_Tmp1, n));
    CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, nx, T(1), d_AS, n, d_T, nx, T(0), d_Tmp2, n));
    CHECK_CUDA(cudaMemcpy(d_S, d_Tmp1, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(d_AS, d_Tmp2, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));

    int np = 0;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < max_iter; ++it) {
        iters = it + 1;
        // Compute R = AX - X * diag(evals) and check convergence
        CHECK_CUDA(cudaMemcpy(d_R, d_AS, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));
        int nconv = 0;
        std::vector<int> act;
        for (int j = 0; j < nx; ++j) {
            CHECK_CUBLAS(call_axpy(cublas, n, T(-evals[j]), d_S + (size_t)j * n, d_R + (size_t)j * n));
            T rn = 0;
            CHECK_CUBLAS(call_nrm2(cublas, n, d_R + (size_t)j * n, &rn));
            double thresh = tol * (1.0 + std::abs(evals[j]));
            if (double(rn) <= thresh) {
                if (j < k) nconv++;
            } else {
                act.push_back(j);
            }
        }
        if (nconv >= k || act.empty()) { conv = (nconv >= k); break; }

        int nw = (int)act.size();
        // Pack active residuals into d_Tmp1[:, 0..nw], apply M -> d_S[:, nx..nx+nw]
        for (int c = 0; c < nw; ++c)
            CHECK_CUDA(cudaMemcpy(d_Tmp1 + (size_t)c * n, d_R + (size_t)act[c] * n, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
        T* d_W = d_S + (size_t)nx * n;
        T* d_AW = d_AS + (size_t)nx * n;
        apply_m(d_Tmp1, d_W, nw);

        // CGS2 project W orthogonal to X
        for (int pass = 0; pass < 2; ++pass) {
            CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nx, nw, n, T(1), d_S, n, d_W, n, T(0), d_G, nx));
            CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nw, nx, T(-1), d_S, n, d_G, nx, T(1), d_W, n));
        }
        nw = svqb_ortho_cuda(cublas, n, nw, d_W, (T*)nullptr, d_G, d_T, d_Tmp1, d_Tmp2, tau_drop);
        if (nw == 0) break;
        apply_a(d_W, d_AW, nw);

        // Project existing P (stored at d_S + (nx + max_w? no, keep P in d_R?))
        // Store P at d_S + (nx + nw)*n by keeping previous P in d_Tmp2 before packing!
        // Simple: pack P at d_S + (nx+nw)*n from d_R_P? Even simpler: keep P at offset 2*bsz*n and compact before RR!
        int cur_p = np;
        if (cur_p > 0) {
            T* d_P = d_S + (size_t)(nx + nw) * n;
            T* d_AP = d_AS + (size_t)(nx + nw) * n;
            // Move P from offset 2*bsz to offset nx+nw if needed
            if (nx + nw != 2 * bsz) {
                CHECK_CUDA(cudaMemcpy(d_Tmp1, d_S + (size_t)(2 * bsz) * n, (size_t)n * cur_p * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_Tmp2, d_AS + (size_t)(2 * bsz) * n, (size_t)n * cur_p * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_P, d_Tmp1, (size_t)n * cur_p * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_AP, d_Tmp2, (size_t)n * cur_p * sizeof(T), cudaMemcpyDeviceToDevice));
            }
            int xw = nx + nw;
            for (int pass = 0; pass < 2; ++pass) {
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, xw, cur_p, n, T(1), d_S, n, d_P, n, T(0), d_G, xw));
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, cur_p, xw, T(-1), d_S, n, d_G, xw, T(1), d_P, n));
                CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, cur_p, xw, T(-1), d_AS, n, d_G, xw, T(1), d_AP, n));
            }
            cur_p = svqb_ortho_cuda(cublas, n, cur_p, d_P, d_AP, d_G, d_T, d_Tmp1, d_Tmp2, tau_drop);
        }

        int ns = nx + nw + cur_p;
        // Rayleigh-Ritz on orthonormal S = [X, W, P]
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, ns, ns, n, T(1), d_S, n, d_AS, n, T(0), d_G, ns));
        CHECK_CUDA(cudaMemcpy(hH.data(), d_G, (size_t)ns * ns * sizeof(T), cudaMemcpyDeviceToHost));
        H.resize(ns * ns);
        for (int j = 0; j < ns; ++j)
            for (int i = 0; i < ns; ++i) H[i + j * ns] = 0.5 * (double(hH[i + j * ns]) + double(hH[j + i * ns]));
        cpu_sym_eigen(ns, H, evals, evecs);

        // Update X_new = S * C_X (ns x nx) -> d_Tmp1, AX_new -> d_Tmp2
        std::vector<T> hCX(ns * nx);
        for (int j = 0; j < nx; ++j)
            for (int i = 0; i < ns; ++i) hCX[i + j * ns] = T(evecs[i + j * ns]);
        CHECK_CUDA(cudaMemcpy(d_T, hCX.data(), (size_t)ns * nx * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, ns, T(1), d_S, n, d_T, ns, T(0), d_Tmp1, n));
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, ns, T(1), d_AS, n, d_T, ns, T(0), d_Tmp2, n));

        // Update P_new = [W, P] * C_WP -> d_S + 2*bsz*n, AP_new -> d_AS + 2*bsz*n
        int nwp = nw + cur_p;
        std::vector<T> hCWP(nwp * nx);
        for (int j = 0; j < nx; ++j)
            for (int i = 0; i < nwp; ++i) hCWP[i + j * nwp] = T(evecs[(nx + i) + j * ns]);
        CHECK_CUDA(cudaMemcpy(d_T, hCWP.data(), (size_t)nwp * nx * sizeof(T), cudaMemcpyHostToDevice));
        // Compute into d_R then move to offset 2*bsz to avoid aliasing when nx+nw == 2*bsz
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, nwp, T(1), d_S + (size_t)nx * n, n, d_T, nwp, T(0), d_R, n));
        CHECK_CUDA(cudaMemcpy(d_S + (size_t)(2 * bsz) * n, d_R, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(call_gemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, nx, nwp, T(1), d_AS + (size_t)nx * n, n, d_T, nwp, T(0), d_R, n));
        CHECK_CUDA(cudaMemcpy(d_AS + (size_t)(2 * bsz) * n, d_R, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));

        CHECK_CUDA(cudaMemcpy(d_S, d_Tmp1, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_AS, d_Tmp2, (size_t)n * nx * sizeof(T), cudaMemcpyDeviceToDevice));
        np = nx;
    }
    return {iters, conv, evals.empty() ? 0.0 : evals[0]};
}

template <typename T>
void bench_lobpcg_cuda(cublasHandle_t cublas, cusparseHandle_t cusparse) {
    printf("\n=== Section 1 CUDA Baseline: Preconditioned LOBPCG [cuSPARSE+cuBLAS / %s] ===\n", type_name<T>());
    double tol = sizeof(T) == 8 ? 1e-7 : 1e-3;
    int k = 8, bsz = 10;

    struct Case { const char* name; HostCsr<T> mat; bool do_jacobi; };
    std::vector<Case> cases;
    cases.push_back({"2D 256^2", build_poisson_2d<T>(256), true});
    cases.push_back({"3D 48^3 ", build_poisson_3d<T>(48), false});

    for (auto& c : cases) {
        int n = c.mat.n, nnz = c.mat.nnz;
        int *d_rp, *d_ci; T *d_val, *d_ic_val;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ic_val, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, c.mat.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, c.mat.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, c.mat.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ic_val, c.mat.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        int max_s = 3 * bsz;
        T *d_S, *d_AS, *d_R, *d_Tmp1, *d_Tmp2, *d_G, *d_T, *d_Mid;
        CHECK_CUDA(cudaMalloc(&d_S, (size_t)n * max_s * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_AS, (size_t)n * max_s * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_R, (size_t)n * bsz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Tmp1, (size_t)n * bsz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Tmp2, (size_t)n * bsz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Mid, (size_t)n * bsz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_G, (size_t)max_s * max_s * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_T, (size_t)max_s * max_s * sizeof(T)));

        cusparseSpMatDescr_t spA;
        CHECK_CUSPARSE(cusparseCreateCsr(&spA, n, n, nnz, d_rp, d_ci, d_val,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseDnMatDescr_t dnX, dnY;
        CHECK_CUSPARSE(cusparseCreateDnMat(&dnX, n, bsz, n, d_S, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
        CHECK_CUSPARSE(cusparseCreateDnMat(&dnY, n, bsz, n, d_AS, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
        T alpha = T(1), beta = T(0);
        size_t spmm_sz = 0;
        CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, spA, dnX, &beta, dnY, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &spmm_sz));
        void* d_spmm_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spmm_buf, std::max<size_t>(spmm_sz, 16)));

        auto apply_a = [&](const T* X, T* Y, int ncols) {
            cusparseDnMatDescr_t dx, dy;
            CHECK_CUSPARSE(cusparseCreateDnMat(&dx, n, ncols, n, (void*)X, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&dy, n, ncols, n, (void*)Y, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, spA, dx, &beta, dy, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_spmm_buf));
            CHECK_CUSPARSE(cusparseDestroyDnMat(dx));
            CHECK_CUSPARSE(cusparseDestroyDnMat(dy));
        };

        // 1. Jacobi (for uniform-diagonal Poisson, M = (1/d) I)
        if (c.do_jacobi) {
            T inv_d = T(0.25);
            auto apply_jac = [&](const T* R, T* W, int ncols) {
                CHECK_CUDA(cudaMemcpy(W, R, (size_t)n * ncols * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUBLAS(call_scal(cublas, n * ncols, inv_d, W));
            };
            run_cuda_lobpcg<T>(cublas, n, k, bsz, tol, 300, apply_a, apply_jac, d_S, d_AS, d_R, d_Tmp1, d_Tmp2, d_G, d_T);
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            auto out = run_cuda_lobpcg<T>(cublas, n, k, bsz, tol, 300, apply_a, apply_jac, d_S, d_AS, d_R, d_Tmp1, d_Tmp2, d_G, d_T);
            CHECK_CUDA(cudaDeviceSynchronize());
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
            printf("  cuSPARSE LOBPCG+Jacobi %s (n=%-6d, k=%d): solve=%7.2f ms (%3d iters, conv=%d, lam0=%.6e)\n",
                   c.name, n, k, ms, out.iters, (int)out.conv, out.lam0);
        }

        // 2. cuSPARSE IC(0) (strongest native CUDA preconditioner)
        cusparseMatDescr_t dgen;
        CHECK_CUSPARSE(cusparseCreateMatDescr(&dgen));
        CHECK_CUSPARSE(cusparseSetMatType(dgen, CUSPARSE_MATRIX_TYPE_GENERAL));
        CHECK_CUSPARSE(cusparseSetMatIndexBase(dgen, CUSPARSE_INDEX_BASE_ZERO));
        csric02Info_t ic_info;
        CHECK_CUSPARSE(cusparseCreateCsric02Info(&ic_info));
        int ic_sz = 0;
        CHECK_CUSPARSE(call_csric02_buf(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, &ic_sz));
        void* d_ic_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ic_buf, std::max(ic_sz, 16)));

        CHECK_CUDA(cudaDeviceSynchronize());
        auto ts0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(call_csric02_analysis(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUSPARSE(call_csric02(cusparse, n, nnz, dgen, d_ic_val, d_rp, d_ci, ic_info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));

        cusparseSpMatDescr_t spL;
        CHECK_CUSPARSE(cusparseCreateCsr(&spL, n, n, nnz, d_rp, d_ci, d_ic_val,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseFillMode_t fillL = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t diagNU = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(spL, CUSPARSE_SPMAT_FILL_MODE, &fillL, sizeof(fillL)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(spL, CUSPARSE_SPMAT_DIAG_TYPE, &diagNU, sizeof(diagNU)));

        cusparseDnVecDescr_t vIn, vMid, vOut;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vIn, n, d_Tmp1, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vMid, n, d_Mid, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vOut, n, d_S, cuda_dtype<T>()));
        cusparseSpSVDescr_t svL, svLt;
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svL));
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svLt));
        size_t szL = 0, szLt = 0;
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spL, vIn, vMid, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, &szL));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &alpha, spL, vMid, vOut, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt, &szLt));
        void *d_bufL = nullptr, *d_bufLt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_bufL, std::max<size_t>(szL, 16)));
        CHECK_CUDA(cudaMalloc(&d_bufLt, std::max<size_t>(szLt, 16)));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spL, vIn, vMid, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, d_bufL));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &alpha, spL, vMid, vOut, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt, d_bufLt));
        CHECK_CUDA(cudaDeviceSynchronize());
        double ic_setup_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count() * 1e3;

        auto apply_ic0 = [&](const T* R, T* W, int ncols) {
            for (int col = 0; col < ncols; ++col) {
                CHECK_CUSPARSE(cusparseDnVecSetValues(vIn, (void*)(R + (size_t)col * n)));
                CHECK_CUSPARSE(cusparseDnVecSetValues(vOut, (void*)(W + (size_t)col * n)));
                CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spL, vIn, vMid, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
                CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &alpha, spL, vMid, vOut, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLt));
            }
        };

        run_cuda_lobpcg<T>(cublas, n, k, bsz, tol, 300, apply_a, apply_ic0, d_S, d_AS, d_R, d_Tmp1, d_Tmp2, d_G, d_T);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        auto out = run_cuda_lobpcg<T>(cublas, n, k, bsz, tol, 300, apply_a, apply_ic0, d_S, d_AS, d_R, d_Tmp1, d_Tmp2, d_G, d_T);
        CHECK_CUDA(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        printf("  cuSPARSE LOBPCG+IC(0)  %s (n=%-6d, k=%d): setup=%6.2f ms | solve=%7.2f ms (%3d iters, conv=%d, lam0=%.6e)\n",
               c.name, n, k, ic_setup_ms, ms, out.iters, (int)out.conv, out.lam0);

        CHECK_CUSPARSE(cusparseSpSV_destroyDescr(svL)); CHECK_CUSPARSE(cusparseSpSV_destroyDescr(svLt));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vIn)); CHECK_CUSPARSE(cusparseDestroyDnVec(vMid)); CHECK_CUSPARSE(cusparseDestroyDnVec(vOut));
        CHECK_CUSPARSE(cusparseDestroySpMat(spL)); CHECK_CUSPARSE(cusparseDestroyCsric02Info(ic_info));
        CHECK_CUSPARSE(cusparseDestroyMatDescr(dgen));
        CHECK_CUDA(cudaFree(d_bufL)); CHECK_CUDA(cudaFree(d_bufLt)); CHECK_CUDA(cudaFree(d_ic_buf));
        CHECK_CUDA(cudaFree(d_spmm_buf));
        CHECK_CUSPARSE(cusparseDestroyDnMat(dnX)); CHECK_CUSPARSE(cusparseDestroyDnMat(dnY));
        CHECK_CUSPARSE(cusparseDestroySpMat(spA));
        CHECK_CUDA(cudaFree(d_rp)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_val)); CHECK_CUDA(cudaFree(d_ic_val));
        CHECK_CUDA(cudaFree(d_S)); CHECK_CUDA(cudaFree(d_AS)); CHECK_CUDA(cudaFree(d_R));
        CHECK_CUDA(cudaFree(d_Tmp1)); CHECK_CUDA(cudaFree(d_Tmp2)); CHECK_CUDA(cudaFree(d_Mid));
        CHECK_CUDA(cudaFree(d_G)); CHECK_CUDA(cudaFree(d_T));
    }
}

template <typename T>
void run_all(cublasHandle_t cublas, cusparseHandle_t cusparse, cusolverDnHandle_t cusolver, cudssHandle_t cudss) {
    bench_lobpcg_cuda<T>(cublas, cusparse);
    bench_lanczos_cuda<T>(cublas, cusparse);
    bench_shift_invert_cuda<T>(cublas, cudss);
    bench_rsvd_cuda<T>(cublas, cusparse, cusolver);
}

int main() {
    cublasHandle_t cublas;
    cusparseHandle_t cusparse;
    cusolverDnHandle_t cusolver;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
    CHECK_CUDSS(cudssCreate(&cudss));

    run_all<double>(cublas, cusparse, cusolver, cudss);
    run_all<float>(cublas, cusparse, cusolver, cudss);

    CHECK_CUDSS(cudssDestroy(cudss));
    CHECK_CUSOLVER(cusolverDnDestroy(cusolver));
    CHECK_CUSPARSE(cusparseDestroy(cusparse));
    CHECK_CUBLAS(cublasDestroy(cublas));
    return 0;
}
