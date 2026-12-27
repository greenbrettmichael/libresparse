// Native NVIDIA cuBLAS + cuSPARSE + cuSOLVER + cuDSS reference benchmark
// matching benches/vbsr_schur_and_ls.rs on identical scaled workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations \
//     -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/vbsr_schur_and_ls_cuda_baseline.cpp \
//     -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//     -o target/vbsr_schur_and_ls_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/vbsr_schur_and_ls_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <utility>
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

// Typed cuBLAS / cuSOLVER / cuSPARSE wrappers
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
static cublasStatus_t call_gemv(
    cublasHandle_t h, cublasOperation_t op, int m, int n, double a,
    const double* A, int lda, const double* x, double b, double* y) {
    return cublasDgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}
static cublasStatus_t call_gemv(
    cublasHandle_t h, cublasOperation_t op, int m, int n, float a,
    const float* A, int lda, const float* x, float b, float* y) {
    return cublasSgemv(h, op, m, n, &a, A, lda, x, 1, &b, y, 1);
}

static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* a, int lda, int* lw) {
    return cusolverDnDpotrf_bufferSize(h, u, n, a, lda, lw);
}
static cusolverStatus_t call_potrf_buf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* a, int lda, int* lw) {
    return cusolverDnSpotrf_bufferSize(h, u, n, a, lda, lw);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, double* a, int lda, double* w, int lw, int* info) {
    return cusolverDnDpotrf(h, u, n, a, lda, w, lw, info);
}
static cusolverStatus_t call_potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, float* a, int lda, float* w, int lw, int* info) {
    return cusolverDnSpotrf(h, u, n, a, lda, w, lw, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs, const double* a, int lda, double* b, int ldb, int* info) {
    return cusolverDnDpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
}
static cusolverStatus_t call_potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs, const float* a, int lda, float* b, int ldb, int* info) {
    return cusolverDnSpotrs(h, u, n, nrhs, a, lda, b, ldb, info);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lw, double) {
    return cusolverDnDgesvd_bufferSize(h, m, n, lw);
}
static cusolverStatus_t call_gesvd_buf(cusolverDnHandle_t h, int m, int n, int* lw, float) {
    return cusolverDnSgesvd_bufferSize(h, m, n, lw);
}
static cusolverStatus_t call_gesvd(
    cusolverDnHandle_t h, signed char ju, signed char jvt, int m, int n,
    double* a, int lda, double* s, double* u, int ldu, double* vt, int ldvt,
    double* work, int lwork, double* rwork, int* info) {
    return cusolverDnDgesvd(h, ju, jvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);
}
static cusolverStatus_t call_gesvd(
    cusolverDnHandle_t h, signed char ju, signed char jvt, int m, int n,
    float* a, int lda, float* s, float* u, int ldu, float* vt, int ldvt,
    float* work, int lwork, float* rwork, int* info) {
    return cusolverDnSgesvd(h, ju, jvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);
}

static cusparseStatus_t call_ilu0_buf(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci,
    csrilu02Info_t info, int* bs) {
    return cusparseDcsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
}
static cusparseStatus_t call_ilu0_buf(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci,
    csrilu02Info_t info, int* bs) {
    return cusparseScsrilu02_bufferSize(h, n, nnz, d, v, rp, ci, info, bs);
}
static cusparseStatus_t call_ilu0_analysis(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const double* v, const int* rp, const int* ci,
    csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_ilu0_analysis(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, const float* v, const int* rp, const int* ci,
    csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsrilu02_analysis(h, n, nnz, d, v, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_ilu0(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, double* v, const int* rp, const int* ci,
    csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseDcsrilu02(h, n, nnz, d, v, rp, ci, info, pol, buf);
}
static cusparseStatus_t call_ilu0(
    cusparseHandle_t h, int n, int nnz, cusparseMatDescr_t d, float* v, const int* rp, const int* ci,
    csrilu02Info_t info, cusparseSolvePolicy_t pol, void* buf) {
    return cusparseScsrilu02(h, n, nnz, d, v, rp, ci, info, pol, buf);
}

// ============================================================================
// Matrix Generators (exact mirror of benches/vbsr_schur_and_ls.rs)
// ============================================================================

template <typename T>
static void build_poisson_2d(int g, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0)); }
            ci.push_back(u); vals.push_back(T(4.0));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_convdiff_2d(int g, double bx, double by, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0 - by)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0 - bx)); }
            ci.push_back(u); vals.push_back(T(4.2 + std::abs(bx) + std::abs(by)));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0 + bx)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0 + by)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_convdiff_3d(int g, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g * g;
    auto idx = [&](int x, int y, int z) { return x + g * (y + g * z); };
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(7 * n); vals.reserve(7 * n);
    rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                if (z > 0) { ci.push_back(idx(x, y, z - 1)); vals.push_back(T(-1.2)); }
                if (y > 0) { ci.push_back(idx(x, y - 1, z)); vals.push_back(T(-1.1)); }
                if (x > 0) { ci.push_back(idx(x - 1, y, z)); vals.push_back(T(-1.3)); }
                ci.push_back(idx(x, y, z)); vals.push_back(T(7.2));
                if (x + 1 < g) { ci.push_back(idx(x + 1, y, z)); vals.push_back(T(-0.7)); }
                if (y + 1 < g) { ci.push_back(idx(x, y + 1, z)); vals.push_back(T(-0.9)); }
                if (z + 1 < g) { ci.push_back(idx(x, y, z + 1)); vals.push_back(T(-0.8)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void build_indefinite_2d(int g, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-0.6)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-0.6)); }
            double sign = ((x + y) % 2 == 0) ? 1.0 : -1.0;
            ci.push_back(u); vals.push_back(T(sign * 3.5));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-0.6)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-0.6)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_indefinite_3d(int g, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g * g;
    auto idx = [&](int x, int y, int z) { return x + g * (y + g * z); };
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(7 * n); vals.reserve(7 * n);
    rp.push_back(0);
    for (int z = 0; z < g; ++z) {
        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                if (z > 0) { ci.push_back(idx(x, y, z - 1)); vals.push_back(T(-0.5)); }
                if (y > 0) { ci.push_back(idx(x, y - 1, z)); vals.push_back(T(-0.5)); }
                if (x > 0) { ci.push_back(idx(x - 1, y, z)); vals.push_back(T(-0.5)); }
                double sign = ((x + y + z) % 2 == 0) ? 1.0 : -1.0;
                ci.push_back(idx(x, y, z)); vals.push_back(T(sign * 4.5));
                if (x + 1 < g) { ci.push_back(idx(x + 1, y, z)); vals.push_back(T(-0.5)); }
                if (y + 1 < g) { ci.push_back(idx(x, y + 1, z)); vals.push_back(T(-0.5)); }
                if (z + 1 < g) { ci.push_back(idx(x, y, z + 1)); vals.push_back(T(-0.5)); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void build_rect_jacobian(int m, int n, int nnz_per_row,
                                std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(m + 1); ci.reserve((size_t)m * nnz_per_row); vals.reserve((size_t)m * nnz_per_row);
    rp.push_back(0);
    std::vector<int> cols;
    cols.reserve(nnz_per_row);
    for (int r = 0; r < m; ++r) {
        cols.clear();
        cols.push_back(r % n);
        for (int k = 1; k < nnz_per_row; ++k) {
            int c = (int)(splitmix64((uint64_t)r * 31 + (uint64_t)k * 131 + 17) % (uint64_t)n);
            cols.push_back(c);
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (size_t idx = 0; idx < cols.size(); ++idx) {
            int c = cols[idx];
            ci.push_back(c);
            double v = (c == r % n)
                ? (3.5 + 0.25 * det_val((uint64_t)r + 1))
                : (0.35 * det_val((uint64_t)r * 17 + (uint64_t)idx + 5));
            vals.push_back(T(v));
        }
        rp.push_back((int)ci.size());
    }
}

template <typename T>
static void transpose_csr(int m, int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<T>& vals,
                          std::vector<int>& trp, std::vector<int>& tci, std::vector<T>& tvals) {
    trp.assign(n + 1, 0);
    for (int c : ci) trp[c + 1]++;
    for (int i = 0; i < n; ++i) trp[i + 1] += trp[i];
    tci.resize(ci.size());
    tvals.resize(vals.size());
    std::vector<int> cur = trp;
    for (int r = 0; r < m; ++r) {
        for (int k = rp[r]; k < rp[r + 1]; ++k) {
            int c = ci[k];
            int dst = cur[c]++;
            tci[dst] = r;
            tvals[dst] = vals[k];
        }
    }
}

// Build scalar CSR of the exact BAL E matrix (num_cams x num_pts, mixed {6,9} x 3 blocks)
template <typename T>
static void build_ba_e_csr(int num_cams, int num_pts, int obs_per_pt,
                           int& n_b, int& n_c,
                           std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals,
                           std::vector<int>& s_rp, std::vector<int>& s_ci, std::vector<T>& s_vals) {
    std::vector<int> cam_sizes(num_cams), cam_off(num_cams + 1, 0);
    for (int i = 0; i < num_cams; ++i) {
        cam_sizes[i] = (i % 2 == 0) ? 6 : 9;
        cam_off[i + 1] = cam_off[i] + cam_sizes[i];
    }
    n_b = cam_off[num_cams];
    n_c = num_pts * 3;

    std::vector<std::vector<int>> cam_obs(num_cams);
    std::vector<std::vector<int>> pt_obs(num_pts);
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

    // Build scalar CSR of E
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n_b + 1);
    rp.push_back(0);
    uint64_t seed = 1000;
    for (int c = 0; c < num_cams; ++c) {
        int rs = cam_sizes[c];
        // Generate blocks in same order as VBSR builder
        std::vector<std::vector<T>> row_vals(rs);
        std::vector<int> row_cols;
        row_cols.reserve(cam_obs[c].size() * 3);
        for (int p : cam_obs[c]) {
            for (int lc = 0; lc < 3; ++lc) row_cols.push_back(p * 3 + lc);
            for (int lr = 0; lr < rs; ++lr) {
                for (int lc = 0; lc < 3; ++lc) {
                    seed += 1;
                    row_vals[lr].push_back(T(0.15 * det_val(seed)));
                }
            }
        }
        for (int lr = 0; lr < rs; ++lr) {
            ci.insert(ci.end(), row_cols.begin(), row_cols.end());
            vals.insert(vals.end(), row_vals[lr].begin(), row_vals[lr].end());
            rp.push_back((int)ci.size());
        }
    }

    // Build SPD Schur matrix pattern S (same block co-visibility as BlockSchurEliminator)
    std::vector<std::set<int>> cam_adj(num_cams);
    for (int c = 0; c < num_cams; ++c) cam_adj[c].insert(c);
    for (int p = 0; p < num_pts; ++p) {
        for (int ci1 : pt_obs[p]) {
            for (int ci2 : pt_obs[p]) cam_adj[ci1].insert(ci2);
        }
    }
    s_rp.clear(); s_ci.clear(); s_vals.clear();
    s_rp.reserve(n_b + 1);
    s_rp.push_back(0);
    for (int c1 = 0; c1 < num_cams; ++c1) {
        for (int lr = 0; lr < cam_sizes[c1]; ++lr) {
            int row = cam_off[c1] + lr;
            for (int c2 : cam_adj[c1]) {
                for (int lc = 0; lc < cam_sizes[c2]; ++lc) {
                    int col = cam_off[c2] + lc;
                    s_ci.push_back(col);
                    if (row == col) s_vals.push_back(T(50.0));
                    else s_vals.push_back(T(-0.01));
                }
            }
            s_rp.push_back((int)s_ci.size());
        }
    }
}

template <typename T>
static std::vector<T> make_dense_mat(int m, int n, uint64_t seed_off) {
    std::vector<T> a((size_t)m * n);
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            double v = det_val(seed_off + (uint64_t)c * m + r);
            if (r == c) v += 3.0;
            a[(size_t)c * m + r] = T(v);
        }
    }
    return a;
}

// ============================================================================
// [1] cuSPARSE SpMV on VBSR-equivalent E + cuSOLVER/cuDSS Schur Solve
// ============================================================================

template <typename T>
static void bench_ba_baselines(cusparseHandle_t sp, cusolverDnHandle_t sol, cudssHandle_t cudss) {
    printf("\n[1] Native CUDA BA References (%s): cuSPARSE SpMV + cuSOLVER Dense Schur + cuDSS Sparse Schur\n", type_name<T>());
    struct BaCase { const char* name; int cams; int pts; int obs; bool do_dense; };
    for (BaCase bc : {
        BaCase{"BA-320x16K", 320, 16000, 12, true},
        BaCase{"BA-800x40K", 800, 40000, 12, false},
    }) {
        int n_b = 0, n_c = 0;
        std::vector<int> rp, ci, s_rp, s_ci;
        std::vector<T> vals, s_vals;
        build_ba_e_csr(bc.cams, bc.pts, bc.obs, n_b, n_c, rp, ci, vals, s_rp, s_ci, s_vals);
        int nnz = (int)vals.size();

        // cuSPARSE CSR SpMV NoTrans & Trans on E
        std::vector<int> trp, tci;
        std::vector<T> tvals;
        transpose_csr(n_b, n_c, rp, ci, vals, trp, tci, tvals);

        int *d_rp, *d_ci, *d_trp, *d_tci;
        T *d_vals, *d_tvals, *d_xc, *d_xb, *d_yb, *d_yc;
        CHECK_CUDA(cudaMalloc(&d_rp, (n_b + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n_c + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tvals, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_xc, (size_t)n_c * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_xb, (size_t)n_b * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_yb, (size_t)n_b * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_yc, (size_t)n_c * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n_b + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trp, trp.data(), (n_c + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tci, tci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tvals, tvals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> hxc(n_c, T(1.0)), hxb(n_b, T(1.0));
        CHECK_CUDA(cudaMemcpy(d_xc, hxc.data(), (size_t)n_c * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_xb, hxb.data(), (size_t)n_b * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matE, matET;
        cusparseDnVecDescr_t vx_c, vx_b, vy_b, vy_c;
        CHECK_CUSPARSE(cusparseCreateCsr(&matE, n_b, n_c, nnz, d_rp, d_ci, d_vals,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matET, n_c, n_b, nnz, d_trp, d_tci, d_tvals,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx_c, n_c, d_xc, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx_b, n_b, d_xb, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vy_b, n_b, d_yb, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vy_c, n_c, d_yc, cuda_dtype<T>()));

        T one = T(1.0), zero = T(0.0);
        size_t bsz1 = 0, bsz2 = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vx_c, &zero, vy_b,
                                               cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &bsz1));
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vx_b, &zero, vy_c,
                                               cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &bsz2));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max({bsz1, bsz2, (size_t)16})));

        CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vx_c, &zero, vy_b,
                                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vx_b, &zero, vy_c,
                                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_nt, t_t;
        for (int it = 0; it < 9; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matE, vx_c, &zero, vy_b,
                                        cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_nt.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            auto t1 = std::chrono::steady_clock::now();
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matET, vx_b, &zero, vy_c,
                                        cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
        }
        double bytes = (double(nnz) * (sizeof(T) + sizeof(int)) + double(n_b + n_c) * sizeof(T));
        double mnt = median(t_nt), mt = median(t_t);
        printf("  %-10s cuSPARSE CSR SpMV (%dx%d, %d nnz): NoTrans=%.3f ms (%.1f GB/s) | Trans=%.3f ms (%.1f GB/s)\n",
               bc.name, n_b, n_c, nnz, mnt, bytes / (mnt * 1e6), mt, bytes / (mt * 1e6));

        cudaFree(d_buf);
        cusparseDestroyDnVec(vy_c); cusparseDestroyDnVec(vy_b); cusparseDestroyDnVec(vx_b); cusparseDestroyDnVec(vx_c);
        cusparseDestroySpMat(matET); cusparseDestroySpMat(matE);
        cudaFree(d_yc); cudaFree(d_yb); cudaFree(d_xb); cudaFree(d_xc);
        cudaFree(d_tvals); cudaFree(d_tci); cudaFree(d_trp);
        cudaFree(d_vals); cudaFree(d_ci); cudaFree(d_rp);

        // Dense Schur solve via cuSOLVER potrf + potrs
        if (bc.do_dense) {
            std::vector<T> hS((size_t)n_b * n_b, T(0.0));
            for (int r = 0; r < n_b; ++r)
                for (int k = s_rp[r]; k < s_rp[r + 1]; ++k)
                    hS[(size_t)s_ci[k] * n_b + r] = s_vals[k];
            T *d_S0, *d_S, *d_b, *d_work;
            int *d_info, lwork = 0;
            CHECK_CUDA(cudaMalloc(&d_S0, (size_t)n_b * n_b * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_S, (size_t)n_b * n_b * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, (size_t)n_b * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
            CHECK_CUDA(cudaMemcpy(d_S0, hS.data(), (size_t)n_b * n_b * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, hxb.data(), (size_t)n_b * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUSOLVER(call_potrf_buf(sol, CUBLAS_FILL_MODE_LOWER, n_b, d_S, n_b, &lwork));
            CHECK_CUDA(cudaMalloc(&d_work, (size_t)std::max(lwork, 1) * sizeof(T)));

            CHECK_CUDA(cudaMemcpy(d_S, d_S0, (size_t)n_b * n_b * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(call_potrf(sol, CUBLAS_FILL_MODE_LOWER, n_b, d_S, n_b, d_work, lwork, d_info));
            CHECK_CUSOLVER(call_potrs(sol, CUBLAS_FILL_MODE_LOWER, n_b, 1, d_S, n_b, d_b, n_b, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> td;
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaMemcpy(d_S, d_S0, (size_t)n_b * n_b * sizeof(T), cudaMemcpyDeviceToDevice));
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUSOLVER(call_potrf(sol, CUBLAS_FILL_MODE_LOWER, n_b, d_S, n_b, d_work, lwork, d_info));
                CHECK_CUSOLVER(call_potrs(sol, CUBLAS_FILL_MODE_LOWER, n_b, 1, d_S, n_b, d_b, n_b, d_info));
                CHECK_CUDA(cudaDeviceSynchronize());
                td.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("  %-10s cuSOLVER DENSE_SCHUR potrf+potrs (n_b=%d): %.2f ms\n", bc.name, n_b, median(td));
            cudaFree(d_work); cudaFree(d_info); cudaFree(d_b); cudaFree(d_S); cudaFree(d_S0);
        }

        // Sparse Schur solve via cuDSS SPD Cholesky
        {
            int snnz = (int)s_vals.size();
            int *d_srp, *d_sci;
            T *d_sv, *d_sb, *d_sx;
            CHECK_CUDA(cudaMalloc(&d_srp, (n_b + 1) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_sci, (size_t)snnz * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_sv, (size_t)snnz * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_sb, (size_t)n_b * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_sx, (size_t)n_b * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_srp, s_rp.data(), (n_b + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sci, s_ci.data(), (size_t)snnz * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sv, s_vals.data(), (size_t)snnz * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sb, hxb.data(), (size_t)n_b * sizeof(T), cudaMemcpyHostToDevice));

            cudssConfig_t cfg; cudssData_t data;
            CHECK_CUDSS(cudssConfigCreate(&cfg));
            CHECK_CUDSS(cudssDataCreate(cudss, &data));
            cudssMatrix_t matS, matB, matX;
            CHECK_CUDSS(cudssMatrixCreateCsr(&matS, n_b, n_b, snnz, d_srp, nullptr, d_sci, d_sv,
                                             CUDA_R_32I, cuda_dtype<T>(), CUDSS_MTYPE_SPD,
                                             CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
            CHECK_CUDSS(cudssMatrixCreateDn(&matB, n_b, 1, n_b, d_sb, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));
            CHECK_CUDSS(cudssMatrixCreateDn(&matX, n_b, 1, n_b, d_sx, cuda_dtype<T>(), CUDSS_LAYOUT_COL_MAJOR));

            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, matS, matX, matB));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, matS, matX, matB));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matS, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matS, matX, matB));
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matS, matX, matB));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("  %-10s cuDSS SPARSE_SCHUR fac+sol (n_b=%d, nnz=%d): %.2f ms\n", bc.name, n_b, snnz, median(ts));
            cudssMatrixDestroy(matX); cudssMatrixDestroy(matB); cudssMatrixDestroy(matS);
            cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
            cudaFree(d_sx); cudaFree(d_sb); cudaFree(d_sv); cudaFree(d_sci); cudaFree(d_srp);
        }
    }
}

// ============================================================================
// [2] Scaled Krylov Solvers using cuSPARSE + cuBLAS (LSQR, FGMRES+ILU0, FCG)
// ============================================================================

template <typename T>
static void bench_krylov_baselines(cublasHandle_t blas, cusparseHandle_t sp) {
    printf("\n[2] Native cuSPARSE + cuBLAS Krylov Baselines (%s)\n", type_name<T>());
    const double tol = (sizeof(T) == 8) ? 1e-10 : 1e-5;

    // 2A. Damped LSQR on 200,000 x 80,000 sparse Jacobian (10 nnz/row ~ 2.0M nnz)
    {
        int m = 200000, n = 80000;
        std::vector<int> rp, ci, trp, tci;
        std::vector<T> vals, tvals;
        build_rect_jacobian(m, n, 10, rp, ci, vals);
        transpose_csr(m, n, rp, ci, vals, trp, tci, tvals);
        int nnz = (int)vals.size();

        int *d_rp, *d_ci, *d_trp, *d_tci;
        T *d_v, *d_tv, *d_b, *d_u, *d_vvec, *d_w, *d_x, *d_tmp;
        CHECK_CUDA(cudaMalloc(&d_rp, (m + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tv, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, (size_t)m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_u, (size_t)m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_vvec, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)std::max(m, n) * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_trp, trp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tci, tci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tv, tvals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> hb(m);
        for (int i = 0; i < m; ++i) hb[i] = T(det_val((uint64_t)i + 77));
        CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)m * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA, matAT;
        cusparseDnVecDescr_t vu, vv, vw, vtmp_m, vtmp_n;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, m, n, nnz, d_rp, d_ci, d_v,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matAT, n, m, nnz, d_trp, d_tci, d_tv,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vu, m, d_u, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vv, n, d_vvec, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vw, n, d_w, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vtmp_m, m, d_tmp, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vtmp_n, n, d_tmp, cuda_dtype<T>()));

        T one = T(1.0), zero = T(0.0);
        size_t b1 = 0, b2 = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vv, &zero, vtmp_m,
                                               cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &b1));
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matAT, vu, &zero, vtmp_n,
                                               cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &b2));
        void* d_spbuf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spbuf, std::max({b1, b2, (size_t)16})));

        // Standard damped LSQR (lambda = 0.5) using cuSPARSE SpMV + cuBLAS L1
        auto run_lsqr = [&](int& out_iters) -> double {
            const double damp = 0.5;
            CHECK_CUDA(cudaMemset(d_x, 0, (size_t)n * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_u, d_b, (size_t)m * sizeof(T), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            T beta_t = T(0);
            CHECK_CUBLAS(call_nrm2(blas, m, d_u, &beta_t));
            double beta = double(beta_t);
            CHECK_CUBLAS(call_scal(blas, m, T(1.0 / beta), d_u));
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matAT, vu, &zero, vv,
                                        cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spbuf));
            T alpha_t = T(0);
            CHECK_CUBLAS(call_nrm2(blas, n, d_vvec, &alpha_t));
            double alpha = double(alpha_t);
            CHECK_CUBLAS(call_scal(blas, n, T(1.0 / alpha), d_vvec));
            CHECK_CUDA(cudaMemcpy(d_w, d_vvec, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
            double phibar = beta, rhobar = alpha, atb0 = alpha * beta;
            int iters = 0;
            for (int it = 1; it <= 300; ++it) {
                iters = it;
                T neg_a = T(-alpha);
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vv, &neg_a, vu,
                                            cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spbuf));
                CHECK_CUBLAS(call_nrm2(blas, m, d_u, &beta_t));
                beta = double(beta_t);
                if (beta > 0) CHECK_CUBLAS(call_scal(blas, m, T(1.0 / beta), d_u));

                T neg_b = T(-beta);
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matAT, vu, &neg_b, vv,
                                            cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_spbuf));
                CHECK_CUBLAS(call_nrm2(blas, n, d_vvec, &alpha_t));
                alpha = double(alpha_t);
                if (alpha > 0) CHECK_CUBLAS(call_scal(blas, n, T(1.0 / alpha), d_vvec));

                double rhobar1 = std::hypot(rhobar, damp);
                double cs1 = rhobar / rhobar1;
                double phibar1 = cs1 * phibar;
                double rho = std::hypot(rhobar1, beta);
                double c = rhobar1 / rho;
                double s = beta / rho;
                double theta = s * alpha;
                rhobar = -c * alpha;
                double phi = c * phibar1;
                phibar = s * phibar1;

                CHECK_CUBLAS(call_axpy(blas, n, T(phi / rho), d_w, d_x));
                CHECK_CUBLAS(call_scal(blas, n, T(-theta / rho), d_w));
                CHECK_CUBLAS(call_axpy(blas, n, T(1.0), d_vvec, d_w));

                double grad_est = std::abs(phibar * alpha * c);
                if (grad_est <= tol * atb0) break;
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            out_iters = iters;
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        int iters = 0;
        run_lsqr(iters); // warmup
        std::vector<double> tlsqr;
        for (int k = 0; k < 5; ++k) tlsqr.push_back(run_lsqr(iters));
        double ml = median(tlsqr);
        printf("  cuSPARSE+cuBLAS LSQR (%dx%d, %d nnz, damped): %2d iters in %.2f ms (%.3f ms/iter)\n",
               m, n, nnz, iters, ml, ml / std::max(iters, 1));

        cudaFree(d_spbuf);
        cusparseDestroyDnVec(vtmp_n); cusparseDestroyDnVec(vtmp_m); cusparseDestroyDnVec(vw);
        cusparseDestroyDnVec(vv); cusparseDestroyDnVec(vu);
        cusparseDestroySpMat(matAT); cusparseDestroySpMat(matA);
        cudaFree(d_tmp); cudaFree(d_x); cudaFree(d_w); cudaFree(d_vvec); cudaFree(d_u); cudaFree(d_b);
        cudaFree(d_tv); cudaFree(d_tci); cudaFree(d_trp); cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);
    }

    // 2B. FGMRES(30) + ILU0 on 2D convection-diffusion 400^2 (160,000 unknowns)
    {
        int g = 400;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_convdiff_2d(g, 0.3, -0.2, rp, ci, vals);
        int n = g * g, nnz = (int)vals.size();

        int *d_rp, *d_ci;
        T *d_v, *d_ilu, *d_b, *d_x, *d_V, *d_Z, *d_w, *d_tmp;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ilu, (size_t)nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_V, (size_t)n * 31 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Z, (size_t)n * 30 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)n * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ilu, vals.data(), (size_t)nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> hb(n);
        for (int i = 0; i < n; ++i) hb[i] = T(det_val((uint64_t)i + 33));
        CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)n * sizeof(T), cudaMemcpyHostToDevice));

        // Factorize ILU(0) via cuSPARSE
        cusparseMatDescr_t desc_m;
        csrilu02Info_t info_ilu;
        CHECK_CUSPARSE(cusparseCreateMatDescr(&desc_m));
        CHECK_CUSPARSE(cusparseSetMatType(desc_m, CUSPARSE_MATRIX_TYPE_GENERAL));
        CHECK_CUSPARSE(cusparseSetMatIndexBase(desc_m, CUSPARSE_INDEX_BASE_ZERO));
        CHECK_CUSPARSE(cusparseCreateCsrilu02Info(&info_ilu));
        int ilu_bsz = 0;
        CHECK_CUSPARSE(call_ilu0_buf(sp, n, nnz, desc_m, d_ilu, d_rp, d_ci, info_ilu, &ilu_bsz));
        void* d_ilubuf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ilubuf, std::max(ilu_bsz, 16)));
        CHECK_CUSPARSE(call_ilu0_analysis(sp, n, nnz, desc_m, d_ilu, d_rp, d_ci, info_ilu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ilubuf));
        CHECK_CUSPARSE(call_ilu0(sp, n, nnz, desc_m, d_ilu, d_rp, d_ci, info_ilu, CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ilubuf));

        // Build SpMV + L/U SpSV descriptors
        cusparseSpMatDescr_t matA, matL, matU;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_v,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_ilu,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matU, n, n, nnz, d_rp, d_ci, d_ilu,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseFillMode_t fillL = CUSPARSE_FILL_MODE_LOWER, fillU = CUSPARSE_FILL_MODE_UPPER;
        cusparseDiagType_t diagU = CUSPARSE_DIAG_TYPE_UNIT, diagN = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fillL, sizeof(fillL)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &diagU, sizeof(diagU)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_FILL_MODE, &fillU, sizeof(fillU)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_DIAG_TYPE, &diagN, sizeof(diagN)));

        cusparseSpSVDescr_t spsvL, spsvU;
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvL));
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvU));
        cusparseDnVecDescr_t vw, vtmp, vx;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vw, n, d_w, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vtmp, n, d_tmp, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx, n, d_x, cuda_dtype<T>()));

        T one = T(1.0), zero = T(0.0);
        size_t b_mv = 0, b_l = 0, b_u = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vx, &zero, vw,
                                               cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &b_mv));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vw, vtmp,
                                               cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &b_l));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vtmp, vw,
                                               cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU, &b_u));
        void *d_mvb = nullptr, *d_lb = nullptr, *d_ub = nullptr;
        CHECK_CUDA(cudaMalloc(&d_mvb, std::max(b_mv, (size_t)16)));
        CHECK_CUDA(cudaMalloc(&d_lb, std::max(b_l, (size_t)16)));
        CHECK_CUDA(cudaMalloc(&d_ub, std::max(b_u, (size_t)16)));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vw, vtmp,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_lb));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vtmp, vw,
                                             cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU, d_ub));

        auto run_fgmres = [&](int& out_iters) -> double {
            const int restart = 30;
            CHECK_CUDA(cudaMemset(d_x, 0, (size_t)n * sizeof(T)));
            auto t0 = std::chrono::steady_clock::now();
            T bnorm_t = T(0);
            CHECK_CUBLAS(call_nrm2(blas, n, d_b, &bnorm_t));
            double bnorm = double(bnorm_t);
            double H[31][30], cs[30], sn[30], gvec[31];
            int total = 0;
            bool done = false;
            while (!done && total < 500) {
                // r = b - A x
                CHECK_CUDA(cudaMemcpy(d_V, d_b, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
                if (total > 0) {
                    T neg1 = T(-1.0);
                    CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &neg1, matA, vx, &one, vw,
                                                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_mvb));
                    CHECK_CUBLAS(call_axpy(blas, n, T(1.0), d_w, d_V));
                }
                T r_t = T(0);
                CHECK_CUBLAS(call_nrm2(blas, n, d_V, &r_t));
                double beta = double(r_t);
                if (beta <= tol * bnorm) break;
                CHECK_CUBLAS(call_scal(blas, n, T(1.0 / beta), d_V));
                std::memset(gvec, 0, sizeof(gvec));
                gvec[0] = beta;
                int k_done = 0;
                for (int j = 0; j < restart && total < 500; ++j) {
                    // z_j = M^{-1} v_j
                    cusparseDnVecDescr_t vvj, vzj, vvj1;
                    CHECK_CUSPARSE(cusparseCreateDnVec(&vvj, n, d_V + (size_t)j * n, cuda_dtype<T>()));
                    CHECK_CUSPARSE(cusparseCreateDnVec(&vzj, n, d_Z + (size_t)j * n, cuda_dtype<T>()));
                    CHECK_CUSPARSE(cusparseCreateDnVec(&vvj1, n, d_V + (size_t)(j + 1) * n, cuda_dtype<T>()));
                    CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, vvj, vtmp,
                                                      cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
                    CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, vtmp, vzj,
                                                      cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsvU));
                    // w = A z_j -> stored directly into V_{j+1}
                    CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vzj, &zero, vvj1,
                                                cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_mvb));
                    cusparseDestroyDnVec(vvj1); cusparseDestroyDnVec(vzj); cusparseDestroyDnVec(vvj);

                    T* vj1 = d_V + (size_t)(j + 1) * n;
                    for (int i = 0; i <= j; ++i) {
                        T hij = T(0);
                        CHECK_CUBLAS(call_dot(blas, n, d_V + (size_t)i * n, vj1, &hij));
                        H[i][j] = double(hij);
                        CHECK_CUBLAS(call_axpy(blas, n, T(-double(hij)), d_V + (size_t)i * n, vj1));
                    }
                    T h_next = T(0);
                    CHECK_CUBLAS(call_nrm2(blas, n, vj1, &h_next));
                    H[j + 1][j] = double(h_next);
                    if (H[j + 1][j] > 0) CHECK_CUBLAS(call_scal(blas, n, T(1.0 / H[j + 1][j]), vj1));

                    for (int i = 0; i < j; ++i) {
                        double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                        H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                        H[i][j] = tmp;
                    }
                    double r_g = std::hypot(H[j][j], H[j + 1][j]);
                    cs[j] = H[j][j] / r_g;
                    sn[j] = H[j + 1][j] / r_g;
                    H[j][j] = r_g;
                    H[j + 1][j] = 0.0;
                    gvec[j + 1] = -sn[j] * gvec[j];
                    gvec[j] = cs[j] * gvec[j];
                    total++;
                    k_done = j + 1;
                    if (std::abs(gvec[j + 1]) <= tol * bnorm) { done = true; break; }
                }
                // Back-solve H y = g and x += Z y
                std::vector<double> y(k_done, 0.0);
                for (int i = k_done - 1; i >= 0; --i) {
                    double s = gvec[i];
                    for (int j = i + 1; j < k_done; ++j) s -= H[i][j] * y[j];
                    y[i] = s / H[i][i];
                }
                for (int j = 0; j < k_done; ++j) {
                    CHECK_CUBLAS(call_axpy(blas, n, T(y[j]), d_Z + (size_t)j * n, d_x));
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            out_iters = total;
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        int fg_it = 0;
        run_fgmres(fg_it); // warmup
        std::vector<double> tfg;
        for (int k = 0; k < 5; ++k) tfg.push_back(run_fgmres(fg_it));
        double mfg = median(tfg);
        printf("  cuSPARSE+cuBLAS FGMRES(30)+ILU0 (2D CD 400^2, n=%d): %2d iters in %.2f ms (%.3f ms/iter)\n",
               n, fg_it, mfg, mfg / std::max(fg_it, 1));

        cudaFree(d_ub); cudaFree(d_lb); cudaFree(d_mvb); cudaFree(d_ilubuf);
        cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vtmp); cusparseDestroyDnVec(vw);
        cusparseSpSV_destroyDescr(spsvU); cusparseSpSV_destroyDescr(spsvL);
        cusparseDestroySpMat(matU); cusparseDestroySpMat(matL); cusparseDestroySpMat(matA);
        cusparseDestroyCsrilu02Info(info_ilu); cusparseDestroyMatDescr(desc_m);
        cudaFree(d_tmp); cudaFree(d_w); cudaFree(d_Z); cudaFree(d_V); cudaFree(d_x); cudaFree(d_b);
        cudaFree(d_ilu); cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);
    }
}

// ============================================================================
// [3] Rank-Revealing LS References: cuSOLVER geqrf (ceiling) & gesvd + gemv
// ============================================================================

template <typename T>
static void bench_dense_ls_baselines(cublasHandle_t blas, cusolverDnHandle_t sol) {
    printf("\n[3] Native cuSOLVER Dense LS References (%s): Xgeqrf (unpivoted ceiling) & gesvd+gemv\n", type_name<T>());
    cusolverDnParams_t params;
    CHECK_CUSOLVER(cusolverDnCreateParams(&params));

    // Unpivoted Xgeqrf as speed ceiling for geqp3
    for (auto [m, n] : std::vector<std::pair<int,int>>{{1024, 1024}, {2048, 2048}, {4096, 2048}}) {
        auto hA = make_dense_mat<T>(m, n, 42);
        int k = std::min(m, n);
        T *d_A0, *d_A, *d_tau;
        int *d_info;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tau, (size_t)k * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));

        size_t ws_dev = 0, ws_host = 0;
        CHECK_CUSOLVER(cusolverDnXgeqrf_bufferSize(sol, params, m, n, cuda_dtype<T>(), d_A, m,
                                                   cuda_dtype<T>(), d_tau, cuda_dtype<T>(), &ws_dev, &ws_host));
        void *d_ws = nullptr;
        std::vector<uint8_t> h_ws(std::max(ws_host, (size_t)1));
        CHECK_CUDA(cudaMalloc(&d_ws, std::max(ws_dev, (size_t)16)));

        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnXgeqrf(sol, params, m, n, cuda_dtype<T>(), d_A, m, cuda_dtype<T>(), d_tau,
                                        cuda_dtype<T>(), d_ws, ws_dev, h_ws.data(), ws_host, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> tqr;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(cusolverDnXgeqrf(sol, params, m, n, cuda_dtype<T>(), d_A, m, cuda_dtype<T>(), d_tau,
                                            cuda_dtype<T>(), d_ws, ws_dev, h_ws.data(), ws_host, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            tqr.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        double mq = median(tqr);
        double flops = 2.0 * m * n * (double)n - (2.0 / 3.0) * n * n * (double)n;
        printf("  cuSOLVER Xgeqrf unpivoted (%4dx%4d): %7.2f ms (%6.1f GFLOP/s)\n", m, n, mq, flops / (mq * 1e6));
        cudaFree(d_ws); cudaFree(d_info); cudaFree(d_tau); cudaFree(d_A); cudaFree(d_A0);
    }

    // gesvd (thin SVD) + gemv for gelsd comparison
    for (auto [m, n] : std::vector<std::pair<int,int>>{{512, 512}, {1024, 1024}, {2048, 1024}}) {
        auto hA = make_dense_mat<T>(m, n, 77);
        std::vector<T> hb(m);
        for (int i = 0; i < m; ++i) hb[i] = T(det_val((uint64_t)i + 19));
        int k = std::min(m, n);
        T *d_A0, *d_A, *d_S, *d_U, *d_VT, *d_b, *d_y, *d_x, *d_work, *d_rwork = nullptr;
        int *d_info, lwork = 0;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_S, (size_t)k * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_U, (size_t)m * k * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_VT, (size_t)k * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, (size_t)m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, (size_t)k * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)m * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)m * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUSOLVER(call_gesvd_buf(sol, m, n, &lwork, T(0)));
        CHECK_CUDA(cudaMalloc(&d_work, (size_t)std::max(lwork, 1) * sizeof(T)));

        auto run_svd_ls = [&]() -> double {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)m * n * sizeof(T), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(call_gesvd(sol, 'S', 'S', m, n, d_A, m, d_S, d_U, m, d_VT, k, d_work, lwork, d_rwork, d_info));
            CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_T, m, k, T(1.0), d_U, m, d_b, T(0.0), d_y));
            // Scale on host (negligible for k<=1024) + V^T^T * y
            std::vector<T> hS(k), hy(k);
            CHECK_CUDA(cudaMemcpy(hS.data(), d_S, (size_t)k * sizeof(T), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hy.data(), d_y, (size_t)k * sizeof(T), cudaMemcpyDeviceToHost));
            double rcond = (sizeof(T) == 8 ? 1e-14 : 1e-6) * double(hS[0]);
            for (int i = 0; i < k; ++i) hy[i] = (double(hS[i]) > rcond) ? T(double(hy[i]) / double(hS[i])) : T(0.0);
            CHECK_CUDA(cudaMemcpy(d_y, hy.data(), (size_t)k * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(call_gemv(blas, CUBLAS_OP_T, k, n, T(1.0), d_VT, k, d_y, T(0.0), d_x));
            CHECK_CUDA(cudaDeviceSynchronize());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        run_svd_ls(); // warmup
        std::vector<double> tsvd;
        for (int it = 0; it < 3; ++it) tsvd.push_back(run_svd_ls());
        printf("  cuSOLVER gesvd+gemv LS    (%4dx%4d): %7.2f ms\n", m, n, median(tsvd));

        cudaFree(d_work); cudaFree(d_info); cudaFree(d_x); cudaFree(d_y); cudaFree(d_b);
        cudaFree(d_VT); cudaFree(d_U); cudaFree(d_S); cudaFree(d_A); cudaFree(d_A0);
    }

    cusolverDnDestroyParams(params);
}

// ============================================================================
// [4] Mixed-Precision Iterative Refinement (cuSOLVER IRS & cuDSS)
// ============================================================================

static void bench_mixed_precision_baselines(cusolverDnHandle_t sol, cudssHandle_t cudss) {
    printf("\n[4] Native Mixed-Precision Iterative Refinement (f32 -> f64)\n");
    cusolverDnParams_t params;
    CHECK_CUSOLVER(cusolverDnCreateParams(&params));

    // 4A. Dense LU: full f64 Xgetrf+Xgetrs vs cusolverDnDSgesv vs cusolverDnIRSXgesv (GMRES-IR)
    for (int n : {2048, 4096, 8192}) {
        auto hA = make_dense_mat<double>(n, n, 123);
        std::vector<double> hb(n);
        for (int i = 0; i < n; ++i) hb[i] = det_val((uint64_t)i + 999);

        double *d_A0, *d_A, *d_b, *d_x;
        int64_t *d_piv64;
        int *d_piv32, *d_info;
        CHECK_CUDA(cudaMalloc(&d_A0, (size_t)n * n * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)n * n * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_piv64, (size_t)n * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&d_piv32, (size_t)n * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_A0, hA.data(), (size_t)n * n * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

        // Full f64 Xgetrf + Xgetrs
        size_t ws_dev = 0, ws_host = 0;
        CHECK_CUSOLVER(cusolverDnXgetrf_bufferSize(sol, params, n, n, CUDA_R_64F, d_A, n, CUDA_R_64F, &ws_dev, &ws_host));
        void* d_ws = nullptr;
        std::vector<uint8_t> h_ws(std::max(ws_host, (size_t)1));
        CHECK_CUDA(cudaMalloc(&d_ws, std::max(ws_dev, (size_t)16)));

        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, d_b, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnXgetrf(sol, params, n, n, CUDA_R_64F, d_A, n, d_piv64, CUDA_R_64F, d_ws, ws_dev, h_ws.data(), ws_host, d_info));
        CHECK_CUSOLVER(cusolverDnXgetrs(sol, params, CUBLAS_OP_N, n, 1, CUDA_R_64F, d_A, n, d_piv64, CUDA_R_64F, d_x, n, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_f64;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, d_b, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(cusolverDnXgetrf(sol, params, n, n, CUDA_R_64F, d_A, n, d_piv64, CUDA_R_64F, d_ws, ws_dev, h_ws.data(), ws_host, d_info));
            CHECK_CUSOLVER(cusolverDnXgetrs(sol, params, CUBLAS_OP_N, n, 1, CUDA_R_64F, d_A, n, d_piv64, CUDA_R_64F, d_x, n, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_f64.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        cudaFree(d_ws);

        // Native cusolverDnDSgesv (f32 LU + f64 classical IR)
        size_t ds_bytes = 0;
        CHECK_CUSOLVER(cusolverDnDSgesv_bufferSize(sol, n, 1, d_A, n, d_piv32, d_b, n, d_x, n, nullptr, &ds_bytes));
        void* d_ds = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ds, std::max(ds_bytes, (size_t)16)));
        int ds_iter = 0;
        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnDSgesv(sol, n, 1, d_A, n, d_piv32, d_b, n, d_x, n, d_ds, ds_bytes, &ds_iter, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_ds;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(cusolverDnDSgesv(sol, n, 1, d_A, n, d_piv32, d_b, n, d_x, n, d_ds, ds_bytes, &ds_iter, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_ds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        cudaFree(d_ds);

        // Native cusolverDnIRSXgesv (f32 LU + f64 GMRES-IR)
        cusolverDnIRSParams_t irs_p;
        cusolverDnIRSInfos_t irs_i;
        CHECK_CUSOLVER(cusolverDnIRSParamsCreate(&irs_p));
        CHECK_CUSOLVER(cusolverDnIRSInfosCreate(&irs_i));
        CHECK_CUSOLVER(cusolverDnIRSParamsSetSolverPrecisions(irs_p, CUSOLVER_R_64F, CUSOLVER_R_32F));
        CHECK_CUSOLVER(cusolverDnIRSParamsSetRefinementSolver(irs_p, CUSOLVER_IRS_REFINE_GMRES));
        CHECK_CUSOLVER(cusolverDnIRSParamsSetTol(irs_p, 1e-12));
        CHECK_CUSOLVER(cusolverDnIRSParamsSetMaxIters(irs_p, 15));
        size_t irs_bytes = 0;
        CHECK_CUSOLVER(cusolverDnIRSXgesv_bufferSize(sol, irs_p, n, 1, &irs_bytes));
        void* d_irs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_irs, std::max(irs_bytes, (size_t)16)));
        int irs_iter = 0;
        CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
        CHECK_CUSOLVER(cusolverDnIRSXgesv(sol, irs_p, irs_i, n, 1, d_A, n, d_b, n, d_x, n, d_irs, irs_bytes, &irs_iter, d_info));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_irs;
        for (int it = 0; it < 3; ++it) {
            CHECK_CUDA(cudaMemcpy(d_A, d_A0, (size_t)n * n * sizeof(double), cudaMemcpyDeviceToDevice));
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(cusolverDnIRSXgesv(sol, irs_p, irs_i, n, 1, d_A, n, d_b, n, d_x, n, d_irs, irs_bytes, &irs_iter, d_info));
            CHECK_CUDA(cudaDeviceSynchronize());
            t_irs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        cudaFree(d_irs);
        cusolverDnIRSInfosDestroy(irs_i);
        cusolverDnIRSParamsDestroy(irs_p);

        double m64 = median(t_f64), mds = median(t_ds), mirs = median(t_irs);
        printf("  cuSOLVER DenseLU n=%4d: f64=%6.2f ms | DSgesv(IR)=%6.2f ms (%.2fx, %d it) | IRSXgesv(GMRES-IR)=%6.2f ms (%.2fx, %d it)\n",
               n, m64, mds, m64 / mds, ds_iter, mirs, m64 / mirs, irs_iter);

        cudaFree(d_info); cudaFree(d_piv32); cudaFree(d_piv64);
        cudaFree(d_x); cudaFree(d_b); cudaFree(d_A); cudaFree(d_A0);
    }

    // 4B. cuDSS Indefinite Symmetric LDL^T & Unsymmetric LU (f64 vs f32, 2D 256^2 and 3D 24^3)
    auto bench_cudss_pair = [&](const char* label, cudssMatrixType_t mtype,
                                const std::vector<int>& rp, const std::vector<int>& ci,
                                const std::vector<double>& vals64) {
        int n = (int)rp.size() - 1;
        int nnz = (int)vals64.size();
        std::vector<float> vals32(nnz);
        for (int i = 0; i < nnz; ++i) vals32[i] = float(vals64[i]);
        std::vector<double> hb64(n);
        std::vector<float> hb32(n);
        for (int i = 0; i < n; ++i) { hb64[i] = det_val((uint64_t)i + 41); hb32[i] = float(hb64[i]); }

        auto run_one = [&](bool is_f64) -> double {
            int *d_rp, *d_ci;
            void *d_v, *d_b, *d_x;
            size_t es = is_f64 ? sizeof(double) : sizeof(float);
            cudaDataType dt = is_f64 ? CUDA_R_64F : CUDA_R_32F;
            CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_v, (size_t)nnz * es));
            CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * es));
            CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * es));
            CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, is_f64 ? (const void*)vals64.data() : (const void*)vals32.data(), (size_t)nnz * es, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, is_f64 ? (const void*)hb64.data() : (const void*)hb32.data(), (size_t)n * es, cudaMemcpyHostToDevice));

            cudssConfig_t cfg; cudssData_t data;
            CHECK_CUDSS(cudssConfigCreate(&cfg));
            CHECK_CUDSS(cudssDataCreate(cudss, &data));
            cudssMatrix_t matA, matB, matX;
            CHECK_CUDSS(cudssMatrixCreateCsr(&matA, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                             CUDA_R_32I, dt, mtype, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
            CHECK_CUDSS(cudssMatrixCreateDn(&matB, n, 1, n, d_b, dt, CUDSS_LAYOUT_COL_MAJOR));
            CHECK_CUDSS(cudssMatrixCreateDn(&matX, n, 1, n, d_x, dt, CUDSS_LAYOUT_COL_MAJOR));

            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, matA, matX, matB));
            CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> ts;
            for (int it = 0; it < 5; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_REFACTORIZATION, cfg, data, matA, matX, matB));
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB));
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            cudssMatrixDestroy(matX); cudssMatrixDestroy(matB); cudssMatrixDestroy(matA);
            cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
            cudaFree(d_x); cudaFree(d_b); cudaFree(d_v); cudaFree(d_ci); cudaFree(d_rp);
            return median(ts);
        };

        double t64 = run_one(true);
        double t32 = run_one(false);
        printf("  cuDSS %-28s (n=%5d): f64 fac+sol=%6.2f ms | f32 fac+sol=%6.2f ms\n", label, n, t64, t32);
    };

    {
        std::vector<int> rp, ci; std::vector<double> v;
        build_indefinite_2d(256, rp, ci, v);
        bench_cudss_pair("SYMMETRIC 2D indef 256^2", CUDSS_MTYPE_SYMMETRIC, rp, ci, v);
        build_indefinite_3d(24, rp, ci, v);
        bench_cudss_pair("SYMMETRIC 3D indef 24^3", CUDSS_MTYPE_SYMMETRIC, rp, ci, v);
        build_convdiff_2d(256, 0.3, -0.2, rp, ci, v);
        bench_cudss_pair("GENERAL 2D CD 256^2", CUDSS_MTYPE_GENERAL, rp, ci, v);
        build_convdiff_3d(24, rp, ci, v);
        bench_cudss_pair("GENERAL 3D CD 24^3", CUDSS_MTYPE_GENERAL, rp, ci, v);
    }

    cusolverDnDestroyParams(params);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Native CUDA VBSR, Block Schur & Rank-Revealing LS Scaled Baseline on %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    cublasHandle_t blas;
    cusparseHandle_t sp;
    cusolverDnHandle_t sol;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));
    CHECK_CUDSS(cudssCreate(&cudss));

    bench_ba_baselines<double>(sp, sol, cudss);
    bench_krylov_baselines<double>(blas, sp);
    bench_dense_ls_baselines<double>(blas, sol);

    bench_ba_baselines<float>(sp, sol, cudss);
    bench_krylov_baselines<float>(blas, sp);
    bench_dense_ls_baselines<float>(blas, sol);

    bench_mixed_precision_baselines(sol, cudss);

    cudssDestroy(cudss);
    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    cublasDestroy(blas);
    return 0;
}
