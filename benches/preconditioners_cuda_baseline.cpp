// Native NVIDIA cuBLAS + cuSPARSE + cuDSS 0.7.0 reference benchmark
// matching benches/preconditioners.rs on identical workloads:
// 1. SPD Preconditioned PCG:
//    - 2D Poisson 256^2 (n = 65,536, nnz = 326,656): cuSPARSE csric02 (analysis + factor + refactor) + SpSV PCG
//    - 3D Poisson 48^3  (n = 110,592, nnz = 760,320): cuSPARSE csric02 (analysis + factor + refactor) + SpSV PCG
// 2. Nonsymmetric Preconditioned GMRES(30):
//    - 2D Convection-Diffusion 256^2 (n = 65,536, cx=1.5, cy=0.8): cuSPARSE csrilu02 + SpSV GMRES(30)
//    - 3D Convection-Diffusion 40^3  (n = 64,000, cx=1.2, cy=0.7, cz=0.5): cuSPARSE csrilu02 + SpSV GMRES(30)
// 3. Hard Ill-Scaled Direct Solves (cuDSS 0.7.0):
//    - Zero-diagonal ill-scaled 2D 128^2 (n = 16,384, 10^10 entry span): cuDSS General LU with matching
//    - Ill-scaled symmetric-indefinite KKT saddle-point (n = 11,520, 10^10 H-span): cuDSS Symmetric LDLT
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/preconditioners_cuda_baseline.cpp \
//     -lcudart -lcublas -lcusparse -lcudss \
//     -o target/preconditioners_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/preconditioners_cuda_baseline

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

// Typed cuBLAS wrappers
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

// Typed cuSPARSE csric02 & csrilu02 wrappers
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

static cusparseStatus_t call_csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                          double* val, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseDcsrilu02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
static cusparseStatus_t call_csrilu02_buf(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                          float* val, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseScsrilu02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
static cusparseStatus_t call_csrilu02_analysis(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                               const double* val, const int* rp, const int* ci,
                                               csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsrilu02_analysis(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csrilu02_analysis(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                               const float* val, const int* rp, const int* ci,
                                               csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsrilu02_analysis(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csrilu02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                      double* val, const int* rp, const int* ci, csrilu02Info_t info,
                                      cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsrilu02(h, n, nnz, d, val, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_csrilu02(cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d,
                                      float* val, const int* rp, const int* ci, csrilu02Info_t info,
                                      cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsrilu02(h, n, nnz, d, val, rp, ci, info, pol, buf);
}

template <typename T>
struct HostCsr {
    int n = 0;
    std::vector<int> rp;
    std::vector<int> ci;
    std::vector<T> vals;
    int nnz() const { return (int)ci.size(); }
};

template <typename T>
HostCsr<T> build_poisson_2d(int g) {
    HostCsr<T> a;
    a.n = g * g;
    a.rp.reserve(a.n + 1);
    a.ci.reserve(5 * a.n);
    a.vals.reserve(5 * a.n);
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
HostCsr<T> build_poisson_3d(int g) {
    HostCsr<T> a;
    a.n = g * g * g;
    int g2 = g * g;
    a.rp.reserve(a.n + 1);
    a.ci.reserve(7 * a.n);
    a.vals.reserve(7 * a.n);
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
HostCsr<T> build_conv_diff_2d(int g, double cx, double cy) {
    HostCsr<T> a;
    a.n = g * g;
    a.rp.reserve(a.n + 1);
    a.ci.reserve(5 * a.n);
    a.vals.reserve(5 * a.n);
    a.rp.push_back(0);
    double ax = std::abs(cx), ay = std::abs(cy);
    double w = -1.0 - std::max(cx, 0.0);
    double e = -1.0 - std::max(-cx, 0.0);
    double s = -1.0 - std::max(cy, 0.0);
    double no = -1.0 - std::max(-cy, 0.0);
    double d = 4.0 + ax + ay;
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(s)); }
            if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(w)); }
            a.ci.push_back(u); a.vals.push_back(T(d));
            if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(e)); }
            if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(no)); }
            a.rp.push_back((int)a.ci.size());
        }
    }
    return a;
}

template <typename T>
HostCsr<T> build_conv_diff_3d(int g, double cx, double cy, double cz) {
    HostCsr<T> a;
    a.n = g * g * g;
    int g2 = g * g;
    a.rp.reserve(a.n + 1);
    a.ci.reserve(7 * a.n);
    a.vals.reserve(7 * a.n);
    a.rp.push_back(0);
    double w = -1.0 - std::max(cx, 0.0);
    double e = -1.0 - std::max(-cx, 0.0);
    double s = -1.0 - std::max(cy, 0.0);
    double no = -1.0 - std::max(-cy, 0.0);
    double b = -1.0 - std::max(cz, 0.0);
    double t = -1.0 - std::max(-cz, 0.0);
    double d = 6.0 + std::abs(cx) + std::abs(cy) + std::abs(cz);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                int u = z * g2 + y * g + x;
                if (z > 0) { a.ci.push_back(u - g2); a.vals.push_back(T(b)); }
                if (y > 0) { a.ci.push_back(u - g); a.vals.push_back(T(s)); }
                if (x > 0) { a.ci.push_back(u - 1); a.vals.push_back(T(w)); }
                a.ci.push_back(u); a.vals.push_back(T(d));
                if (x + 1 < g) { a.ci.push_back(u + 1); a.vals.push_back(T(e)); }
                if (y + 1 < g) { a.ci.push_back(u + g); a.vals.push_back(T(no)); }
                if (z + 1 < g) { a.ci.push_back(u + g2); a.vals.push_back(T(t)); }
                a.rp.push_back((int)a.ci.size());
            }
        }
    }
    return a;
}

template <typename T>
HostCsr<T> build_zero_diag_ill_scaled_2d(int g) {
    auto base = build_conv_diff_2d<double>(g, 1.0, 0.5);
    int n = base.n;
    HostCsr<T> out;
    out.n = n;
    out.rp.reserve(n + 1);
    out.ci.reserve(base.nnz());
    out.vals.reserve(base.nnz());
    out.rp.push_back(0);
    for (int r = 0; r < n; ++r) {
        int src_r = (r + 17) % n;
        double rs = std::pow(10.0, -3.0 + 6.0 * double(r) / double(n - 1));
        for (int p = base.rp[src_r]; p < base.rp[src_r + 1]; ++p) {
            int c = base.ci[p];
            if (c == r) continue; // guarantee zero main diagonal
            double cs = std::pow(10.0, 2.0 - 4.0 * double(c) / double(n - 1));
            out.ci.push_back(c);
            out.vals.push_back(T(base.vals[p] * rs * cs));
        }
        out.rp.push_back((int)out.ci.size());
    }
    return out;
}

template <typename T>
HostCsr<T> build_ill_scaled_kkt_2d(int g) {
    // Velocity grid g x g (n_u = g^2), pressure grid (g/2) x (g/2) (n_p = (g/2)^2).
    // Symmetric matrix [H, B^T; B, -1e-6 D_p] with 10^8 scale disparity in H.
    int n_u = g * g;
    int gp = g / 2;
    int n_p = gp * gp;
    int n = n_u + n_p;
    std::vector<double> su(n_u), sp(n_p);
    for (int i = 0; i < n_u; ++i) {
        su[i] = std::pow(10.0, -2.0 + 4.0 * double(i) / double(n_u - 1));
    }
    for (int j = 0; j < n_p; ++j) {
        sp[j] = std::pow(10.0, -1.5 + 3.0 * double(j) / double(n_p - 1));
    }
    std::vector<std::vector<std::pair<int, double>>> rows(n);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) rows[u].push_back({u - g, -1.0 * su[u] * su[u - g]});
            if (x > 0) rows[u].push_back({u - 1, -1.0 * su[u] * su[u - 1]});
            rows[u].push_back({u, 4.5 * su[u] * su[u]});
            if (x + 1 < g) rows[u].push_back({u + 1, -1.0 * su[u] * su[u + 1]});
            if (y + 1 < g) rows[u].push_back({u + g, -1.0 * su[u] * su[u + g]});
        }
    }
    for (int py = 0; py < gp; ++py) {
        for (int px = 0; px < gp; ++px) {
            int p = py * gp + px;
            int pr = n_u + p;
            int coords[4][2] = {{2 * px, 2 * py}, {2 * px + 1, 2 * py}, {2 * px, 2 * py + 1}, {2 * px + 1, 2 * py + 1}};
            double signs[4] = {1.0, -1.0, 0.5, -0.5};
            for (int k = 0; k < 4; ++k) {
                int u = coords[k][1] * g + coords[k][0];
                double val = signs[k] * su[u] * sp[p];
                rows[u].push_back({pr, val});
                rows[pr].push_back({u, val});
            }
            rows[pr].push_back({pr, -1.0e-6 * sp[p] * sp[p]});
        }
    }
    HostCsr<T> out;
    out.n = n;
    out.rp.reserve(n + 1);
    out.rp.push_back(0);
    for (int r = 0; r < n; ++r) {
        std::sort(rows[r].begin(), rows[r].end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : rows[r]) {
            out.ci.push_back(kv.first);
            out.vals.push_back(T(kv.second));
        }
        out.rp.push_back((int)out.ci.size());
    }
    return out;
}

template <typename T>
HostCsr<T> extract_upper_triangle(const HostCsr<T>& a) {
    HostCsr<T> u;
    u.n = a.n;
    u.rp.reserve(a.n + 1);
    u.rp.push_back(0);
    for (int r = 0; r < a.n; ++r) {
        for (int p = a.rp[r]; p < a.rp[r + 1]; ++p) {
            if (a.ci[p] >= r) {
                u.ci.push_back(a.ci[p]);
                u.vals.push_back(a.vals[p]);
            }
        }
        u.rp.push_back((int)u.ci.size());
    }
    return u;
}

template <typename T>
std::vector<T> host_spmv(const HostCsr<T>& a, const std::vector<T>& x) {
    std::vector<T> y(a.n, T(0));
    for (int r = 0; r < a.n; ++r) {
        double s = 0.0;
        for (int p = a.rp[r]; p < a.rp[r + 1]; ++p) {
            s += double(a.vals[p]) * double(x[a.ci[p]]);
        }
        y[r] = T(s);
    }
    return y;
}

template <typename T>
double host_rel_res(const HostCsr<T>& a, const std::vector<T>& x, const std::vector<T>& b) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < a.n; ++r) {
        double ax = 0.0;
        for (int p = a.rp[r]; p < a.rp[r + 1]; ++p) {
            ax += double(a.vals[p]) * double(x[a.ci[p]]);
        }
        double d = double(b[r]) - ax;
        num += d * d;
        den += double(b[r]) * double(b[r]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// ============================================================================
// Benchmark 1: cuSPARSE csric02 + SpSV PCG (SPD)
// ============================================================================
template <typename T>
void bench_cusparse_ic0_pcg(cublasHandle_t cublas, cusparseHandle_t cusparse,
                            const char* label, const HostCsr<T>& a, double rtol, int max_iters) {
    int n = a.n, nnz = a.nnz();
    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_val = nullptr, *d_ic_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ic_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, a.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

    // RHS matching benches/preconditioners.rs (seed 1001)
    std::vector<T> h_b(n);
    for (int i = 0; i < n; ++i) h_b[i] = T(det_val(1001ULL + (uint64_t)i));

    T *d_b = nullptr, *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr, *d_tmp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_r, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_p, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_ap, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), n * sizeof(T), cudaMemcpyHostToDevice));

    // Setup cuSPARSE SpMV for A
    cusparseSpMatDescr_t matA = nullptr;
    cusparseDnVecDescr_t vecP = nullptr, vecAP = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecP, n, d_p, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecAP, n, d_ap, cuda_dtype<T>()));
    T one = T(1), zero = T(0);
    size_t spmv_buf_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &one, matA, vecP, &zero, vecAP, cuda_dtype<T>(),
                                           CUSPARSE_SPMV_ALG_DEFAULT, &spmv_buf_sz));
    void* d_spmv_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_buf_sz, 16)));

    // IC(0) setup & refactorize timing
    cusparseMatDescr_t descr_ic = nullptr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_ic));
    CHECK_CUSPARSE(cusparseSetMatType(descr_ic, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_ic, CUSPARSE_INDEX_BASE_ZERO));
    csric02Info_t info_ic = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsric02Info(&info_ic));

    int ic_buf_sz = 0;
    CHECK_CUSPARSE(call_csric02_buf(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci, info_ic, &ic_buf_sz));
    void* d_ic_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ic_buf, std::max<int>(ic_buf_sz, 16)));

    // SpSV descriptors for L and L^T
    cusparseSpMatDescr_t matL = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_ic_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    cusparseFillMode_t fill_lower = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_nonunit = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fill_lower, sizeof(fill_lower)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diag_nonunit, sizeof(diag_nonunit)));

    cusparseDnVecDescr_t vecR = nullptr, vecTmp = nullptr, vecZ = nullptr;
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecR, n, d_r, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecTmp, n, d_tmp, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecZ, n, d_z, cuda_dtype<T>()));

    cusparseSpSVDescr_t spsvL = nullptr, spsvLT = nullptr;
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvL));
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvLT));
    size_t svL_sz = 0, svLT_sz = 0;
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                           cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &svL_sz));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                           cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, &svLT_sz));
    void *d_svL_buf = nullptr, *d_svLT_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_svL_buf, std::max<size_t>(svL_sz, 16)));
    CHECK_CUDA(cudaMalloc(&d_svLT_buf, std::max<size_t>(svLT_sz, 16)));

    // Warmup + measure full setup (ic02 analysis + factor + SpSV analysis)
    auto do_full_setup = [&]() {
        CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(call_csric02_analysis(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                             info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUSPARSE(call_csric02(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                    info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_svL_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, d_svLT_buf));
    };
    do_full_setup();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> setup_ms, refac_ms, apply_ms, solve_ms;
    for (int it = 0; it < 3; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        do_full_setup();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        setup_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    for (int it = 0; it < 5; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDA(cudaMemcpy(d_ic_val, d_val, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(call_csric02(cusparse, n, nnz, descr_ic, d_ic_val, d_rp, d_ci,
                                    info_ic, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        refac_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    // Single apply latency
    CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
    for (int it = 0; it < 10; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        apply_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    int final_iters = 0;
    double final_rel = 0.0;
    auto run_pcg = [&]() {
        CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
        T bnorm = T(0);
        CHECK_CUBLAS(call_nrm2(cublas, n, d_b, &bnorm));
        double tol = rtol * double(bnorm);

        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
        CHECK_CUDA(cudaMemcpy(d_p, d_z, n * sizeof(T), cudaMemcpyDeviceToDevice));
        T rz = T(0);
        CHECK_CUBLAS(call_dot(cublas, n, d_r, d_z, &rz));
        int k = 0;
        T rnorm = bnorm;
        for (; k < max_iters; ++k) {
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP,
                                        &zero, vecAP, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            T pap = T(0);
            CHECK_CUBLAS(call_dot(cublas, n, d_p, d_ap, &pap));
            T alpha = rz / pap;
            CHECK_CUBLAS(call_axpy(cublas, n, alpha, d_p, d_x));
            CHECK_CUBLAS(call_axpy(cublas, n, -alpha, d_ap, d_r));
            CHECK_CUBLAS(call_nrm2(cublas, n, d_r, &rnorm));
            if (double(rnorm) <= tol) { ++k; break; }
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecR, vecTmp,
                                              cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
            CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, vecTmp, vecZ,
                                              cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
            T rz_new = T(0);
            CHECK_CUBLAS(call_dot(cublas, n, d_r, d_z, &rz_new));
            T beta = rz_new / rz;
            CHECK_CUBLAS(call_scal(cublas, n, beta, d_p));
            CHECK_CUBLAS(call_axpy(cublas, n, T(1), d_z, d_p));
            rz = rz_new;
        }
        final_iters = k;
        final_rel = double(rnorm) / double(bnorm);
    };
    run_pcg();
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int it = 0; it < 3; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        run_pcg();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        solve_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    printf("[SPD %s %s] cuSPARSE csric02+SpSV : setup=%.3f ms | refac=%.3f ms | apply=%.3f ms | PCG=%.3f ms (%d iters, res=%.2e)\n",
           label, type_name<T>(), median(setup_ms), median(refac_ms), median(apply_ms),
           median(solve_ms), final_iters, final_rel);

    cusparseSpSV_destroyDescr(spsvL);
    cusparseSpSV_destroyDescr(spsvLT);
    cusparseDestroyCsric02Info(info_ic);
    cusparseDestroyMatDescr(descr_ic);
    cusparseDestroySpMat(matL);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecAP);
    cusparseDestroyDnVec(vecR);
    cusparseDestroyDnVec(vecTmp);
    cusparseDestroyDnVec(vecZ);
    cudaFree(d_svL_buf); cudaFree(d_svLT_buf); cudaFree(d_ic_buf); cudaFree(d_spmv_buf);
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_val); cudaFree(d_ic_val);
    cudaFree(d_b); cudaFree(d_x); cudaFree(d_r); cudaFree(d_z); cudaFree(d_p); cudaFree(d_ap); cudaFree(d_tmp);
}

// ============================================================================
// Benchmark 2: cuSPARSE csrilu02 + SpSV Right-Preconditioned GMRES(30)
// ============================================================================
template <typename T>
void bench_cusparse_ilu0_gmres(cublasHandle_t cublas, cusparseHandle_t cusparse,
                               const char* label, const HostCsr<T>& a, double rtol, int restart, int max_iters) {
    int n = a.n, nnz = a.nnz();
    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_val = nullptr, *d_lu_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_lu_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, a.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

    std::vector<T> h_b(n);
    for (int i = 0; i < n; ++i) h_b[i] = T(det_val(2002ULL + (uint64_t)i));

    T *d_b = nullptr, *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_w = nullptr, *d_tmp = nullptr;
    T *d_V = nullptr; // n x (restart + 1) col-major
    CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_r, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_w, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_V, size_t(n) * size_t(restart + 1) * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), n * sizeof(T), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA = nullptr, matL = nullptr, matU = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_lu_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateCsr(&matU, n, n, nnz, d_rp, d_ci, d_lu_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
    cusparseFillMode_t fl = CUSPARSE_FILL_MODE_LOWER, fu = CUSPARSE_FILL_MODE_UPPER;
    cusparseDiagType_t du = CUSPARSE_DIAG_TYPE_UNIT, dn = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fl, sizeof(fl)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &du, sizeof(du)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_FILL_MODE, &fu, sizeof(fu)));
    CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_DIAG_TYPE, &dn, sizeof(dn)));

    cusparseDnVecDescr_t vecX = nullptr, vecZ = nullptr, vecW = nullptr, vecTmp = nullptr, vecIn = nullptr;
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecZ, n, d_z, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecW, n, d_w, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecTmp, n, d_tmp, cuda_dtype<T>()));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecIn, n, d_r, cuda_dtype<T>()));

    T one = T(1), zero = T(0);
    size_t spmv_sz = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &one, matA, vecZ, &zero, vecW, cuda_dtype<T>(),
                                           CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
    void* d_spmv_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 16)));

    cusparseMatDescr_t descr_lu = nullptr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr_lu));
    CHECK_CUSPARSE(cusparseSetMatType(descr_lu, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr_lu, CUSPARSE_INDEX_BASE_ZERO));
    csrilu02Info_t info_lu = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsrilu02Info(&info_lu));
    int lu_buf_sz = 0;
    CHECK_CUSPARSE(call_csrilu02_buf(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci, info_lu, &lu_buf_sz));
    void* d_lu_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lu_buf, std::max<int>(lu_buf_sz, 16)));

    cusparseSpSVDescr_t spsvL = nullptr, spsvU = nullptr;
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvL));
    CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvU));
    size_t svL_sz = 0, svU_sz = 0;
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                           cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &svL_sz));
    CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecZ,
                                           cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU, &svU_sz));
    void *d_svL_buf = nullptr, *d_svU_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_svL_buf, std::max<size_t>(svL_sz, 16)));
    CHECK_CUDA(cudaMalloc(&d_svU_buf, std::max<size_t>(svU_sz, 16)));

    auto do_full_setup = [&]() {
        CHECK_CUDA(cudaMemcpy(d_lu_val, d_val, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(call_csrilu02_analysis(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                              info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUSPARSE(call_csrilu02(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                     info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_svL_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecZ,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU, d_svU_buf));
    };
    do_full_setup();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> setup_ms, refac_ms, apply_ms, solve_ms;
    for (int it = 0; it < 3; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        do_full_setup();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        setup_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    for (int it = 0; it < 5; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDA(cudaMemcpy(d_lu_val, d_val, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(call_csrilu02(cusparse, n, nnz, descr_lu, d_lu_val, d_rp, d_ci,
                                     info_lu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_lu_buf));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        refac_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    auto apply_pre = [&](T* src) {
        CHECK_CUSPARSE(cusparseDnVecSetValues(vecIn, src));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vecIn, vecTmp,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vecTmp, vecZ,
                                          cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU));
    };
    for (int it = 0; it < 10; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        apply_pre(d_b);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        apply_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    int final_iters = 0;
    double final_rel = 0.0;
    T* d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_y, (restart + 1) * sizeof(T)));

    auto run_gmres = [&]() {
        CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
        T bnorm = T(0);
        CHECK_CUBLAS(call_nrm2(cublas, n, d_b, &bnorm));
        double tol = rtol * double(bnorm);

        int total_iters = 0;
        double cur_res = double(bnorm);
        std::vector<double> H((restart + 1) * restart, 0.0);
        std::vector<double> cs(restart, 0.0), sn(restart, 0.0), g(restart + 1, 0.0);

        while (total_iters < max_iters) {
            // r = b - A x
            CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
            if (total_iters > 0) {
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecX,
                                            &zero, vecW, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
                CHECK_CUBLAS(call_axpy(cublas, n, T(-1), d_w, d_r));
            }
            T beta = T(0);
            CHECK_CUBLAS(call_nrm2(cublas, n, d_r, &beta));
            cur_res = double(beta);
            if (cur_res <= tol) break;

            // V[:, 0] = r / beta
            CHECK_CUDA(cudaMemcpy(d_V, d_r, n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(call_scal(cublas, n, T(1.0 / double(beta)), d_V));
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = double(beta);

            int m_done = 0;
            for (int j = 0; j < restart && total_iters < max_iters; ++j) {
                // z = M^{-1} V[:, j]; w = A z
                apply_pre(d_V + size_t(j) * n);
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecZ,
                                            &zero, vecW, cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
                // MGS
                for (int i = 0; i <= j; ++i) {
                    T hij = T(0);
                    CHECK_CUBLAS(call_dot(cublas, n, d_V + size_t(i) * n, d_w, &hij));
                    H[i + j * (restart + 1)] = double(hij);
                    CHECK_CUBLAS(call_axpy(cublas, n, -hij, d_V + size_t(i) * n, d_w));
                }
                T hnext = T(0);
                CHECK_CUBLAS(call_nrm2(cublas, n, d_w, &hnext));
                H[(j + 1) + j * (restart + 1)] = double(hnext);
                if (double(hnext) > 0.0) {
                    T* vj1 = d_V + size_t(j + 1) * n;
                    CHECK_CUDA(cudaMemcpy(vj1, d_w, n * sizeof(T), cudaMemcpyDeviceToDevice));
                    CHECK_CUBLAS(call_scal(cublas, n, T(1.0 / double(hnext)), vj1));
                }
                // Apply previous Givens rotations
                for (int i = 0; i < j; ++i) {
                    double t = cs[i] * H[i + j * (restart + 1)] + sn[i] * H[(i + 1) + j * (restart + 1)];
                    H[(i + 1) + j * (restart + 1)] = -sn[i] * H[i + j * (restart + 1)] + cs[i] * H[(i + 1) + j * (restart + 1)];
                    H[i + j * (restart + 1)] = t;
                }
                double a0 = H[j + j * (restart + 1)];
                double b0 = H[(j + 1) + j * (restart + 1)];
                double r0 = std::hypot(a0, b0);
                cs[j] = (r0 > 0.0) ? a0 / r0 : 1.0;
                sn[j] = (r0 > 0.0) ? b0 / r0 : 0.0;
                H[j + j * (restart + 1)] = r0;
                H[(j + 1) + j * (restart + 1)] = 0.0;
                double gj = g[j];
                g[j] = cs[j] * gj;
                g[j + 1] = -sn[j] * gj;
                ++total_iters;
                m_done = j + 1;
                cur_res = std::abs(g[j + 1]);
                if (cur_res <= tol) break;
            }

            // Back-solve H[0..m_done, 0..m_done] y = g[0..m_done]
            std::vector<T> hy(m_done, T(0));
            std::vector<double> yd(m_done, 0.0);
            for (int i = m_done - 1; i >= 0; --i) {
                double s = g[i];
                for (int k = i + 1; k < m_done; ++k) s -= H[i + k * (restart + 1)] * yd[k];
                yd[i] = s / H[i + i * (restart + 1)];
                hy[i] = T(yd[i]);
            }
            CHECK_CUDA(cudaMemcpy(d_y, hy.data(), m_done * sizeof(T), cudaMemcpyHostToDevice));
            // r = V[:, 0..m_done] * y; z = M^{-1} r; x += z
            CHECK_CUBLAS(call_gemv(cublas, CUBLAS_OP_N, n, m_done, T(1), d_V, n, d_y, T(0), d_r));
            apply_pre(d_r);
            CHECK_CUBLAS(call_axpy(cublas, n, T(1), d_z, d_x));
            if (cur_res <= tol) break;
        }
        final_iters = total_iters;
        final_rel = cur_res / double(bnorm);
    };

    run_gmres();
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int it = 0; it < 3; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        run_gmres();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        solve_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    printf("[NS  %s %s] cuSPARSE csrilu02+SpSV: setup=%.3f ms | refac=%.3f ms | apply=%.3f ms | GMRES=%.3f ms (%d iters, res=%.2e)\n",
           label, type_name<T>(), median(setup_ms), median(refac_ms), median(apply_ms),
           median(solve_ms), final_iters, final_rel);

    cudaFree(d_y);
    cusparseSpSV_destroyDescr(spsvL);
    cusparseSpSV_destroyDescr(spsvU);
    cusparseDestroyCsrilu02Info(info_lu);
    cusparseDestroyMatDescr(descr_lu);
    cusparseDestroySpMat(matL);
    cusparseDestroySpMat(matU);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecZ);
    cusparseDestroyDnVec(vecW);
    cusparseDestroyDnVec(vecTmp);
    cusparseDestroyDnVec(vecIn);
    cudaFree(d_svL_buf); cudaFree(d_svU_buf); cudaFree(d_lu_buf); cudaFree(d_spmv_buf);
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_val); cudaFree(d_lu_val);
    cudaFree(d_b); cudaFree(d_x); cudaFree(d_r); cudaFree(d_z); cudaFree(d_w); cudaFree(d_tmp); cudaFree(d_V);
}

// ============================================================================
// Benchmark 3: cuDSS 0.7.0 Hard Direct Solves (General LU+Matching & Sym Indefinite)
// ============================================================================
template <typename T>
void bench_cudss_direct(cudssHandle_t cudss, const char* label,
                        const HostCsr<T>& a_full, bool symmetric, bool use_matching) {
    HostCsr<T> a_mat = symmetric ? extract_upper_triangle(a_full) : a_full;
    int n = a_mat.n, nnz = a_mat.nnz();

    std::vector<T> h_x_true(n);
    for (int i = 0; i < n; ++i) h_x_true[i] = T(det_val(3003ULL + (uint64_t)i));
    std::vector<T> h_b = host_spmv(a_full, h_x_true);
    std::vector<T> h_x(n, T(0));

    int *d_rp = nullptr, *d_ci = nullptr;
    T *d_val = nullptr, *d_b = nullptr, *d_x = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, nnz * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_rp, a_mat.rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, a_mat.ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, a_mat.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), n * sizeof(T), cudaMemcpyHostToDevice));

    cudssConfig_t cfg = nullptr;
    cudssData_t data = nullptr;
    CHECK_CUDSS(cudssConfigCreate(&cfg));
    CHECK_CUDSS(cudssDataCreate(cudss, &data));
    if (use_matching) {
        int m_on = 1;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_USE_MATCHING, &m_on, sizeof(m_on)));
    }

    cudssMatrix_t matA = nullptr, vecB = nullptr, vecX = nullptr;
    cudssMatrixType_t mtype = symmetric ? CUDSS_MTYPE_SYMMETRIC : CUDSS_MTYPE_GENERAL;
    cudssMatrixViewType_t mview = symmetric ? CUDSS_MVIEW_UPPER : CUDSS_MVIEW_FULL;
    CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_val,
                                     CUDA_R_32I, cuda_dtype<T>(), mtype, mview, CUDSS_BASE_ZERO));
    CHECK_CUDSS(cudssMatrixCreateDn(&vecB, n, 1, n, d_b, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
    CHECK_CUDSS(cudssMatrixCreateDn(&vecX, n, 1, n, d_x, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

    // Warmup
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, vecX, vecB));
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, vecX, vecB));
    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, vecX, vecB));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> ana_ms, fac_ms, slv_ms;
    for (int it = 0; it < 3; ++it) {
        cudssData_t d2 = nullptr;
        CHECK_CUDSS(cudssDataCreate(cudss, &d2));
        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, d2, matA, vecX, vecB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, d2, matA, vecX, vecB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t2 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, d2, matA, vecX, vecB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t3 = std::chrono::steady_clock::now();
        ana_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        fac_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        slv_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        cudssDataDestroy(cudss, d2);
    }

    CHECK_CUDA(cudaMemcpy(h_x.data(), d_x, n * sizeof(T), cudaMemcpyDeviceToHost));
    double rel = host_rel_res(a_full, h_x, h_b);

    printf("[DIR %s %s] cuDSS 0.7.0           : analyze=%.3f ms | factor=%.3f ms | solve=%.3f ms | total=%.3f ms (res=%.2e)\n",
           label, type_name<T>(), median(ana_ms), median(fac_ms), median(slv_ms),
           median(ana_ms) + median(fac_ms) + median(slv_ms), rel);

    cudssMatrixDestroy(matA);
    cudssMatrixDestroy(vecB);
    cudssMatrixDestroy(vecX);
    cudssDataDestroy(cudss, data);
    cudssConfigDestroy(cfg);
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_val); cudaFree(d_b); cudaFree(d_x);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("=== Preconditioners, Equilibration & RCM Native CUDA 12.8 Baseline (%s) ===\n\n", prop.name);

    cublasHandle_t cublas = nullptr;
    cusparseHandle_t cusparse = nullptr;
    cudssHandle_t cudss = nullptr;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));
    CHECK_CUDSS(cudssCreate(&cudss));

    printf("--- 1. SPD Preconditioners + PCG (cuSPARSE csric02 + SpSV) ---\n");
    {
        auto a2d_d = build_poisson_2d<double>(256);
        auto a2d_f = build_poisson_2d<float>(256);
        auto a3d_d = build_poisson_3d<double>(48);
        auto a3d_f = build_poisson_3d<float>(48);
        bench_cusparse_ic0_pcg(cublas, cusparse, "2D-256^2", a2d_d, 1e-8, 1000);
        bench_cusparse_ic0_pcg(cublas, cusparse, "2D-256^2", a2d_f, 1e-4, 1000);
        bench_cusparse_ic0_pcg(cublas, cusparse, "3D-48^3 ", a3d_d, 1e-8, 1000);
        bench_cusparse_ic0_pcg(cublas, cusparse, "3D-48^3 ", a3d_f, 1e-4, 1000);
    }

    printf("\n--- 2. Nonsymmetric Preconditioners + GMRES(30) (cuSPARSE csrilu02 + SpSV) ---\n");
    {
        auto c2d_d = build_conv_diff_2d<double>(256, 1.5, 0.8);
        auto c2d_f = build_conv_diff_2d<float>(256, 1.5, 0.8);
        auto c3d_d = build_conv_diff_3d<double>(40, 1.2, 0.7, 0.5);
        auto c3d_f = build_conv_diff_3d<float>(40, 1.2, 0.7, 0.5);
        bench_cusparse_ilu0_gmres(cublas, cusparse, "2D-256^2", c2d_d, 1e-8, 30, 1000);
        bench_cusparse_ilu0_gmres(cublas, cusparse, "2D-256^2", c2d_f, 1e-4, 30, 1000);
        bench_cusparse_ilu0_gmres(cublas, cusparse, "3D-40^3 ", c3d_d, 1e-8, 30, 1000);
        bench_cusparse_ilu0_gmres(cublas, cusparse, "3D-40^3 ", c3d_f, 1e-4, 30, 1000);
    }

    printf("\n--- 3. Hard Ill-Scaled Direct Solves (cuDSS 0.7.0) ---\n");
    {
        auto zd_d = build_zero_diag_ill_scaled_2d<double>(128);
        auto zd_f = build_zero_diag_ill_scaled_2d<float>(128);
        bench_cudss_direct(cudss, "ZeroDiag-128^2", zd_d, false, true);
        bench_cudss_direct(cudss, "ZeroDiag-128^2", zd_f, false, true);

        auto kkt_d = build_ill_scaled_kkt_2d<double>(96);
        auto kkt_f = build_ill_scaled_kkt_2d<float>(96);
        bench_cudss_direct(cudss, "KKT-96^2      ", kkt_d, true, false);
        bench_cudss_direct(cudss, "KKT-96^2      ", kkt_f, true, false);
    }

    cudssDestroy(cudss);
    cusparseDestroy(cusparse);
    cublasDestroy(cublas);
    return 0;
}
