// Native CUDA 12.8 (cuBLAS + cuSPARSE + cuSOLVER + cuDSS 0.7.0 + NVRTC CUDA kernels)
// baseline matching `benches/optimization_and_nonlinear.rs` identically.
// Uses NVRTC to compile the elementwise CUDA kernels at startup so the host code compiles
// cleanly with any modern host C++ compiler (including GCC 15 / glibc 2.41).
//
// Compile & run:
//   g++ -O3 -std=c++17 benches/optimization_and_nonlinear_cuda_baseline.cpp \
//       -I"$CUDA_PATH/include" -I/usr/local/include \
//       -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//       -Wl,-rpath,"$CUDA_PATH/lib64:/usr/local/lib" \
//       -lcuda -lnvrtc -lcudart -lcublas -lcusparse -lcusolver -lcudss \
//       -o /tmp/optimization_and_nonlinear_cuda_baseline
//   /tmp/optimization_and_nonlinear_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverDn.h>
#include <cudss.h>

#define CHECK_CU(x)                                                                   \
    do {                                                                              \
        CUresult res__ = (x);                                                         \
        if (res__ != CUDA_SUCCESS) {                                                  \
            const char* s__ = nullptr;                                                \
            cuGetErrorString(res__, &s__);                                            \
            fprintf(stderr, "CUDA driver error %d (%s) at %s:%d\n", (int)res__,       \
                    s__ ? s__ : "?", __FILE__, __LINE__);                             \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_NVRTC(x)                                                                \
    do {                                                                              \
        nvrtcResult res__ = (x);                                                      \
        if (res__ != NVRTC_SUCCESS) {                                                 \
            fprintf(stderr, "NVRTC error %d (%s) at %s:%d\n", (int)res__,             \
                    nvrtcGetErrorString(res__), __FILE__, __LINE__);                  \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUDA(x)                                                                 \
    do {                                                                              \
        cudaError_t err__ = (x);                                                      \
        if (err__ != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err__,              \
                    cudaGetErrorString(err__), __FILE__, __LINE__);                   \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUBLAS(x)                                                               \
    do {                                                                              \
        cublasStatus_t st__ = (x);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                          \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st__, __FILE__, __LINE__); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUSPARSE(x)                                                             \
    do {                                                                              \
        cusparseStatus_t st__ = (x);                                                  \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                                        \
            fprintf(stderr, "cuSPARSE error %d (%s) at %s:%d\n", (int)st__,           \
                    cusparseGetErrorString(st__), __FILE__, __LINE__);                \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUSOLVER(x)                                                             \
    do {                                                                              \
        cusolverStatus_t st__ = (x);                                                  \
        if (st__ != CUSOLVER_STATUS_SUCCESS) {                                        \
            fprintf(stderr, "cuSOLVER error %d at %s:%d\n", (int)st__, __FILE__, __LINE__); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUDSS(x)                                                                \
    do {                                                                              \
        cudssStatus_t st__ = (x);                                                     \
        if (st__ != CUDSS_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuDSS error %d at %s:%d\n", (int)st__, __FILE__, __LINE__); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static double bench_cuda(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median_ms(samples);
}

static inline double lcg(uint64_t& st) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    double u = (double)(st >> 11) * (1.0 / (double)(1ULL << 53));
    return u * 2.0 - 1.0;
}

// ============================================================================
// NVRTC Kernels (Exact Counterparts to benches/optimization_and_nonlinear.rs)
// ============================================================================

static const char* kKernelSource = R"CUDA(
typedef unsigned int u32;

#define DEFINE_KERNELS(T, SFX)                                                              \
extern "C" __global__ void irls_cauchy_##SFX(                                               \
    const T* r, T* block_cost, T* sqrt_w, int num_blocks, int bs, T delta_sq) {             \
    int b = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (b >= num_blocks) return;                                                            \
    int base = b * bs;                                                                      \
    T s = (T)0;                                                                             \
    for (int j = 0; j < bs; ++j) { T v = r[base + j]; s += v * v; }                         \
    T t = (T)1 + s / delta_sq;                                                              \
    block_cost[b] = (T)0.5 * delta_sq * log(t);                                             \
    T sw = rsqrt(t);                                                                        \
    for (int j = 0; j < bs; ++j) sqrt_w[base + j] = sw;                                     \
}                                                                                           \
extern "C" __global__ void dense_reg_res_##SFX(const T* u, const T* y, T* r, int m) {       \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < m) { T ui = u[i]; r[i] = ui + (T)0.2 * ui * ui * ui - y[i]; }                   \
}                                                                                           \
extern "C" __global__ void dense_reg_jac_weighted_##SFX(                                    \
    const T* A, const T* u, const T* sw, T* Jw, int m, int n) {                             \
    int idx = blockIdx.x * blockDim.x + threadIdx.x;                                        \
    int total = m * n;                                                                      \
    if (idx < total) {                                                                      \
        int r = idx % m;                                                                    \
        T ur = u[r];                                                                        \
        Jw[idx] = sw[r] * ((T)1 + (T)0.6 * ur * ur) * A[idx];                               \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void elem_mul_##SFX(const T* a, const T* b, T* dst, int n) {          \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) dst[i] = a[i] * b[i];                                                        \
}                                                                                           \
extern "C" __global__ void dense_add_damp_diag_##SFX(                                       \
    T* H, const T* H_orig, int n, T lambda, T min_d) {                                      \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) {                                                                            \
        T d = H_orig[i + i * n];                                                            \
        if (d < min_d) d = min_d;                                                           \
        H[i + i * n] = H_orig[i + i * n] + lambda * d;                                      \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void sparse_grid_res_##SFX(                                           \
    const T* x, const T* target, const u32* eu, const u32* ev, T* r, int n, int m) {        \
    int row = blockIdx.x * blockDim.x + threadIdx.x;                                        \
    if (row >= m) return;                                                                   \
    if (row < n) {                                                                          \
        T d = x[row] - target[row];                                                         \
        r[row] = d + (T)0.25 * d * d * d;                                                   \
    } else {                                                                                \
        int e = row - n;                                                                    \
        T d = x[ev[e]] - x[eu[e]] - target[row];                                            \
        r[row] = d + (T)0.15 * d * d * d;                                                   \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void sparse_grid_jac_##SFX(                                           \
    const T* x, const T* target, const u32* eu, const u32* ev, T* vals, int n, int m) {     \
    int row = blockIdx.x * blockDim.x + threadIdx.x;                                        \
    if (row >= m) return;                                                                   \
    if (row < n) {                                                                          \
        T d = x[row] - target[row];                                                         \
        vals[row] = (T)1 + (T)0.75 * d * d;                                                 \
    } else {                                                                                \
        int e = row - n;                                                                    \
        T d = x[ev[e]] - x[eu[e]] - target[row];                                            \
        T g = (T)1 + (T)0.45 * d * d;                                                       \
        vals[n + 2 * e] = -g;                                                               \
        vals[n + 2 * e + 1] = g;                                                            \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void csr_add_damp_diag_##SFX(                                         \
    const int* rp, const int* ci, const T* base_vals, T* out_vals, int n, T lam, T min_d) { \
    int r = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (r >= n) return;                                                                     \
    int s = rp[r], e = rp[r + 1];                                                           \
    for (int k = s; k < e; ++k) {                                                           \
        if (ci[k] == r) {                                                                   \
            T d = base_vals[k];                                                             \
            if (d < min_d) d = min_d;                                                       \
            out_vals[k] = base_vals[k] + lam * d;                                           \
        } else {                                                                            \
            out_vals[k] = base_vals[k];                                                     \
        }                                                                                   \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void bratu_res_##SFX(                                                 \
    const T* lap_u, const T* u, T* f, T scale, int n) {                                     \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) {                                                                            \
        T ui = fmin(fmax(u[i], (T)-4), (T)4);                                               \
        f[i] = lap_u[i] - scale * exp(ui);                                                  \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void fd_jvp_##SFX(                                                    \
    const T* f_pert, const T* f0, T* jv, T inv_eps, int n) {                                \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) jv[i] = (f_pert[i] - f0[i]) * inv_eps;                                       \
}                                                                                           \
extern "C" __global__ void admm_build_rhs_##SFX(                                            \
    const T* x, const T* q, const T* z, const T* y, T* rhs, int n, T sigma, T inv_rho) {    \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) {                                                                            \
        rhs[i] = sigma * x[i] - q[i];                                                       \
        rhs[n + i] = z[i] - inv_rho * y[i];                                                 \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void admm_update_##SFX(                                               \
    T* x, T* z, T* y, const T* sol, const T* l, const T* u,                                 \
    int n, T alpha, T rho, T inv_rho) {                                                     \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) {                                                                            \
        T x_tilde = sol[i];                                                                 \
        T nu = sol[n + i];                                                                  \
        T z_prev = z[i];                                                                    \
        T z_tilde = z_prev + inv_rho * (nu - y[i]);                                         \
        T x_new = alpha * x_tilde + ((T)1 - alpha) * x[i];                                  \
        T z_hat = alpha * z_tilde + ((T)1 - alpha) * z_prev;                                \
        T z_unc = z_hat + inv_rho * y[i];                                                   \
        T z_new = fmin(fmax(z_unc, l[i]), u[i]);                                            \
        x[i] = x_new;                                                                       \
        z[i] = z_new;                                                                       \
        y[i] = y[i] + rho * (z_hat - z_new);                                                \
    }                                                                                       \
}                                                                                           \
extern "C" __global__ void vec_sub_##SFX(const T* a, const T* b, T* dst, int n) {           \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) dst[i] = a[i] - b[i];                                                        \
}                                                                                           \
extern "C" __global__ void vec_add3_##SFX(const T* a, const T* b, const T* c, T* dst, int n) { \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (i < n) dst[i] = a[i] + b[i] + c[i];                                                 \
}

DEFINE_KERNELS(float, f32)
DEFINE_KERNELS(double, f64)
)CUDA";

struct KernelBundle {
    CUmodule mod = nullptr;
    CUfunction irls_cauchy = nullptr;
    CUfunction dense_reg_res = nullptr;
    CUfunction dense_reg_jac_weighted = nullptr;
    CUfunction elem_mul = nullptr;
    CUfunction dense_add_damp_diag = nullptr;
    CUfunction sparse_grid_res = nullptr;
    CUfunction sparse_grid_jac = nullptr;
    CUfunction csr_add_damp_diag = nullptr;
    CUfunction bratu_res = nullptr;
    CUfunction fd_jvp = nullptr;
    CUfunction admm_build_rhs = nullptr;
    CUfunction admm_update = nullptr;
    CUfunction vec_sub = nullptr;
    CUfunction vec_add3 = nullptr;
};

static CUmodule compile_kernels_nvrtc() {
    int dev = 0, major = 8, minor = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    std::string arch = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);
    const char* opts[] = {arch.c_str(), "--use_fast_math"};

    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, kKernelSource, "opt_nonlinear_kernels.cu", 0, nullptr, nullptr));
    nvrtcResult res = nvrtcCompileProgram(prog, 1, opts); // exact IEEE math (no --use_fast_math)
    if (res != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        fprintf(stderr, "NVRTC compile error:\n%s\n", log.c_str());
        exit(1);
    }
    size_t ptx_sz = 0;
    CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
    std::vector<char> ptx(ptx_sz);
    CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
    CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    CUmodule mod = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.data()));
    return mod;
}

static KernelBundle load_bundle(CUmodule mod, const char* sfx) {
    KernelBundle b;
    b.mod = mod;
    auto get = [&](const char* base) -> CUfunction {
        std::string nm = std::string(base) + "_" + sfx;
        CUfunction fn = nullptr;
        CHECK_CU(cuModuleGetFunction(&fn, mod, nm.c_str()));
        return fn;
    };
    b.irls_cauchy = get("irls_cauchy");
    b.dense_reg_res = get("dense_reg_res");
    b.dense_reg_jac_weighted = get("dense_reg_jac_weighted");
    b.elem_mul = get("elem_mul");
    b.dense_add_damp_diag = get("dense_add_damp_diag");
    b.sparse_grid_res = get("sparse_grid_res");
    b.sparse_grid_jac = get("sparse_grid_jac");
    b.csr_add_damp_diag = get("csr_add_damp_diag");
    b.bratu_res = get("bratu_res");
    b.fd_jvp = get("fd_jvp");
    b.admm_build_rhs = get("admm_build_rhs");
    b.admm_update = get("admm_update");
    b.vec_sub = get("vec_sub");
    b.vec_add3 = get("vec_add3");
    return b;
}

static inline void launch1d(CUfunction fn, int total, int threads, void** args) {
    unsigned int grid = (unsigned int)((total + threads - 1) / threads);
    if (grid == 0) return;
    CHECK_CU(cuLaunchKernel(fn, grid, 1, 1, (unsigned int)threads, 1, 1, 0, nullptr, args, nullptr));
}

// ============================================================================
// Typed CUDA Traits (f32 / f64)
// ============================================================================

template <typename T> struct CudaTraits;

template <> struct CudaTraits<float> {
    static constexpr cudaDataType dtype = CUDA_R_32F;
    static constexpr const char* name = "f32";
    static cublasStatus_t dot(cublasHandle_t h, int n, const float* x, const float* y, float* r) {
        return cublasSdot(h, n, x, 1, y, 1, r);
    }
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const float* x, float* r) {
        return cublasSnrm2(h, n, x, 1, r);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, const float* a, const float* x, float* y) {
        return cublasSaxpy(h, n, a, x, 1, y, 1);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const float* a, float* x) {
        return cublasSscal(h, n, a, x, 1);
    }
    static cublasStatus_t iamax(cublasHandle_t h, int n, const float* x, int* idx) {
        return cublasIsamax(h, n, x, 1, idx);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                               const float* a, const float* A, int lda, const float* x,
                               const float* b, float* y) {
        return cublasSgemv(h, op, m, n, a, A, lda, x, 1, b, y, 1);
    }
    static cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans,
                               int n, int k, const float* a, const float* A, int lda,
                               const float* b, float* C, int ldc) {
        return cublasSsyrk(h, uplo, trans, n, k, a, A, lda, b, C, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* A, int lda, int* lwork) {
        return cusolverDnSpotrf_bufferSize(h, uplo, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, float* A, int lda, float* work, int lwork, int* info) {
        return cusolverDnSpotrf(h, uplo, n, A, lda, work, lwork, info);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const float* A, int lda, float* B, int ldb, int* info) {
        return cusolverDnSpotrs(h, uplo, n, nrhs, A, lda, B, ldb, info);
    }
};

template <> struct CudaTraits<double> {
    static constexpr cudaDataType dtype = CUDA_R_64F;
    static constexpr const char* name = "f64";
    static cublasStatus_t dot(cublasHandle_t h, int n, const double* x, const double* y, double* r) {
        return cublasDdot(h, n, x, 1, y, 1, r);
    }
    static cublasStatus_t nrm2(cublasHandle_t h, int n, const double* x, double* r) {
        return cublasDnrm2(h, n, x, 1, r);
    }
    static cublasStatus_t axpy(cublasHandle_t h, int n, const double* a, const double* x, double* y) {
        return cublasDaxpy(h, n, a, x, 1, y, 1);
    }
    static cublasStatus_t scal(cublasHandle_t h, int n, const double* a, double* x) {
        return cublasDscal(h, n, a, x, 1);
    }
    static cublasStatus_t iamax(cublasHandle_t h, int n, const double* x, int* idx) {
        return cublasIdamax(h, n, x, 1, idx);
    }
    static cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                               const double* a, const double* A, int lda, const double* x,
                               const double* b, double* y) {
        return cublasDgemv(h, op, m, n, a, A, lda, x, 1, b, y, 1);
    }
    static cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans,
                               int n, int k, const double* a, const double* A, int lda,
                               const double* b, double* C, int ldc) {
        return cublasDsyrk(h, uplo, trans, n, k, a, A, lda, b, C, ldc);
    }
    static cusolverStatus_t potrf_buf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* A, int lda, int* lwork) {
        return cusolverDnDpotrf_bufferSize(h, uplo, n, A, lda, lwork);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, double* A, int lda, double* work, int lwork, int* info) {
        return cusolverDnDpotrf(h, uplo, n, A, lda, work, lwork, info);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const double* A, int lda, double* B, int ldb, int* info) {
        return cusolverDnDpotrs(h, uplo, n, nrhs, A, lda, B, ldb, info);
    }
};

template <typename T>
static double gpu_inf_norm(cublasHandle_t cublas, const T* d_v, int n) {
    int idx = 1;
    CHECK_CUBLAS(CudaTraits<T>::iamax(cublas, n, d_v, &idx));
    T val = T(0);
    CHECK_CUDA(cudaMemcpy(&val, d_v + (idx - 1), sizeof(T), cudaMemcpyDeviceToHost));
    return std::fabs((double)val);
}

// ============================================================================
// Benchmark Suite Runner
// ============================================================================

template <typename T>
static void run_suite(
    const KernelBundle& kb,
    cublasHandle_t cublas, cusparseHandle_t cusparse,
    cusolverDnHandle_t cusolver, cudssHandle_t cudss
) {
    printf("\n================================================================================\n");
    printf("Optimization & Nonlinear Solvers Native CUDA 12.8 Baseline (%s)\n", CudaTraits<T>::name);
    printf("================================================================================\n");

    const bool is_f64 = (sizeof(T) == 8);
    const int threads = 256;

    // ---- P1a: Sparse 2D Nonlinear Grid NLLS (64x64, n=4096, m=12160) ----
    {
        const int nx = 64, ny = 64, n = nx * ny;
        std::vector<uint32_t> eu_h, ev_h;
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                uint32_t i = (uint32_t)(iy * nx + ix);
                if (ix + 1 < nx) { eu_h.push_back(i); ev_h.push_back(i + 1); }
                if (iy + 1 < ny) { eu_h.push_back(i); ev_h.push_back(i + nx); }
            }
        }
        int num_edges = (int)eu_h.size();
        int m = n + num_edges;
        int j_nnz = n + 2 * num_edges;

        std::vector<T> x_true(n), target_h(m), x0_h(n);
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix)
                x_true[iy * nx + ix] = (T)(0.5 * std::sin(M_PI * ix / nx) * std::sin(M_PI * iy / ny));
        for (int i = 0; i < n; ++i) target_h[i] = x_true[i];
        uint64_t st = 0x17012026ULL;
        for (int e = 0; e < num_edges; ++e) target_h[n + e] = x_true[ev_h[e]] - x_true[eu_h[e]];
        for (int i = 0; i < n; ++i) x0_h[i] = (T)((double)x_true[i] + 0.35 * lcg(st));

        std::vector<int> j_rp(m + 1), j_ci(j_nnz);
        j_rp[0] = 0;
        for (int i = 0; i < n; ++i) { j_ci[i] = i; j_rp[i + 1] = i + 1; }
        for (int e = 0; e < num_edges; ++e) {
            j_ci[n + 2 * e] = (int)eu_h[e];
            j_ci[n + 2 * e + 1] = (int)ev_h[e];
            j_rp[n + e + 1] = n + 2 * (e + 1);
        }

        T *d_x, *d_x_trial, *d_dx, *d_r, *d_r_trial, *d_g, *d_target, *d_j_vals, *d_jt_vals;
        int *d_j_rp, *d_j_ci, *d_jt_rp, *d_jt_ci;
        uint32_t *d_eu, *d_ev;
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x_trial, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_dx, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_r, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_r_trial, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_g, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_target, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_j_vals, j_nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_jt_vals, j_nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_j_rp, (m + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_j_ci, j_nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_jt_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_jt_ci, j_nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_eu, num_edges * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ev, num_edges * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_target, target_h.data(), m * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_j_rp, j_rp.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_j_ci, j_ci.data(), j_nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eu, eu_h.data(), num_edges * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ev, ev_h.data(), num_edges * sizeof(uint32_t), cudaMemcpyHostToDevice));

        auto eval_res = [&](const T* xp, T* rp_out) {
            int nn = n, mm = m;
            void* args[] = {&xp, &d_target, &d_eu, &d_ev, &rp_out, &nn, &mm};
            launch1d(kb.sparse_grid_res, m, threads, args);
        };
        auto eval_jac = [&](const T* xp) {
            int nn = n, mm = m;
            void* args[] = {&xp, &d_target, &d_eu, &d_ev, &d_j_vals, &nn, &mm};
            launch1d(kb.sparse_grid_jac, m, threads, args);
        };

        size_t csc_buf_sz = 0;
        CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(
            cusparse, m, n, j_nnz, d_j_vals, d_j_rp, d_j_ci, d_jt_vals, d_jt_rp, d_jt_ci,
            CudaTraits<T>::dtype, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
            CUSPARSE_CSR2CSC_ALG1, &csc_buf_sz));
        void* d_csc_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_csc_buf, std::max<size_t>(csc_buf_sz, 1)));

        CHECK_CUDA(cudaMemcpy(d_x, x0_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        eval_jac(d_x);
        CHECK_CUSPARSE(cusparseCsr2cscEx2(
            cusparse, m, n, j_nnz, d_j_vals, d_j_rp, d_j_ci, d_jt_vals, d_jt_rp, d_jt_ci,
            CudaTraits<T>::dtype, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
            CUSPARSE_CSR2CSC_ALG1, d_csc_buf));

        cusparseSpMatDescr_t matJ, matJT, matH;
        CHECK_CUSPARSE(cusparseCreateCsr(&matJ, m, n, j_nnz, d_j_rp, d_j_ci, d_j_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateCsr(&matJT, n, m, j_nnz, d_jt_rp, d_jt_ci, d_jt_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateCsr(&matH, n, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CudaTraits<T>::dtype));

        cusparseSpGEMMDescr_t spgemm;
        CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemm));
        T one = T(1), zero = T(0);
        size_t sz1 = 0, sz2 = 0;
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
            CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm, &sz1, nullptr));
        void* d_buf1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf1, std::max<size_t>(sz1, 1)));
        CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
            CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm, &sz1, d_buf1));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
            CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm, &sz2, nullptr));
        void* d_buf2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf2, std::max<size_t>(sz2, 1)));
        CHECK_CUSPARSE(cusparseSpGEMM_compute(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
            CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm, &sz2, d_buf2));
        int64_t h_rows, h_cols, h_nnz;
        CHECK_CUSPARSE(cusparseSpMatGetSize(matH, &h_rows, &h_cols, &h_nnz));
        int *d_h_rp, *d_h_ci;
        T *d_h_vals, *d_h_damp_vals;
        CHECK_CUDA(cudaMalloc(&d_h_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_h_ci, h_nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_h_vals, h_nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_h_damp_vals, h_nnz * sizeof(T)));
        CHECK_CUSPARSE(cusparseCsrSetPointers(matH, d_h_rp, d_h_ci, d_h_vals));
        CHECK_CUSPARSE(cusparseSpGEMM_copy(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
            CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm));

        cusparseDnVecDescr_t vecR, vecG;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecR, m, d_r, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecG, n, d_g, CudaTraits<T>::dtype));
        T neg_one = T(-1);
        size_t spmv_sz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &neg_one, matJT, vecR, &zero, vecG, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
        void* d_spmv_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 1)));

        auto damp_csr = [&](T lam) {
            int nn = n;
            T min_d = T(1e-6);
            void* args[] = {&d_h_rp, &d_h_ci, &d_h_vals, &d_h_damp_vals, &nn, &lam, &min_d};
            launch1d(kb.csr_add_damp_diag, n, threads, args);
        };

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t cH, cB, cX;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&cH, n, n, h_nnz, d_h_rp, nullptr, d_h_ci, d_h_damp_vals,
            CUDA_R_32I, CudaTraits<T>::dtype, CUDSS_MTYPE_SPD, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&cB, n, 1, n, d_g, CudaTraits<T>::dtype, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&cX, n, 1, n, d_dx, CudaTraits<T>::dtype, CUDSS_LAYOUT_COL_MAJOR));
        damp_csr(T(1e-3));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cH, cX, cB));

        int last_iters = 0, last_lsolves = 0;
        double last_cost = 0.0;
        double ms = bench_cuda(1, 3, [&]() {
            CHECK_CUDA(cudaMemcpy(d_x, x0_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            eval_res(d_x, d_r);
            T nrm = T(0);
            CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, m, d_r, &nrm));
            double cost = 0.5 * (double)nrm * (double)nrm;
            double lambda = 1e-3, nu = 2.0;
            const double gtol = is_f64 ? 1e-8 : 1e-4;
            const double stol = is_f64 ? 1e-8 : 1e-4;
            const double ctol = is_f64 ? 1e-10 : 1e-6;
            int iters = 0, lsolves = 0;
            for (int iter = 0; iter < 30; ++iter) {
                eval_jac(d_x);
                CHECK_CUSPARSE(cusparseCsr2cscEx2(
                    cusparse, m, n, j_nnz, d_j_vals, d_j_rp, d_j_ci, d_jt_vals, d_jt_rp, d_jt_ci,
                    CudaTraits<T>::dtype, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
                    CUSPARSE_CSR2CSC_ALG1, d_csc_buf));
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &neg_one, matJT, vecR, &zero, vecG, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
                if (gpu_inf_norm(cublas, d_g, n) <= gtol) break;
                CHECK_CUSPARSE(cusparseSpGEMM_compute(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
                    CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm, &sz2, d_buf2));
                CHECK_CUSPARSE(cusparseSpGEMM_copy(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matJT, matJ, &zero, matH,
                    CudaTraits<T>::dtype, CUSPARSE_SPGEMM_DEFAULT, spgemm));
                bool accepted = false;
                for (int inner = 0; inner < 15; ++inner) {
                    damp_csr((T)lambda);
                    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cH, cX, cB));
                    CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cH, cX, cB));
                    lsolves++;
                    CHECK_CUDA(cudaMemcpy(d_x_trial, d_x, n * sizeof(T), cudaMemcpyDeviceToDevice));
                    CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &one, d_dx, d_x_trial));
                    eval_res(d_x_trial, d_r_trial);
                    T nrm_t = T(0);
                    CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, m, d_r_trial, &nrm_t));
                    double trial_cost = 0.5 * (double)nrm_t * (double)nrm_t;
                    if (trial_cost < cost) {
                        double dc = cost - trial_cost;
                        CHECK_CUDA(cudaMemcpy(d_x, d_x_trial, n * sizeof(T), cudaMemcpyDeviceToDevice));
                        CHECK_CUDA(cudaMemcpy(d_r, d_r_trial, m * sizeof(T), cudaMemcpyDeviceToDevice));
                        cost = trial_cost;
                        lambda = std::max(1e-12, lambda * 0.3333333333333333);
                        nu = 2.0;
                        accepted = true;
                        iters++;
                        T dx_nrm = T(0), x_nrm = T(0);
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_dx, &dx_nrm));
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_x, &x_nrm));
                        if ((double)dx_nrm <= stol * ((double)x_nrm + stol) || dc <= ctol * std::max(1.0, cost)) {
                            iter = 30;
                        }
                        break;
                    } else {
                        lambda *= nu;
                        nu *= 2.0;
                    }
                }
                if (!accepted) break;
            }
            last_iters = iters; last_lsolves = lsolves; last_cost = cost;
        });
        printf("[P1a SparseGrid 64x64 n=4096 m=12160] cuSPARSE+cuDSS LM:     %8.2f ms  iters=%d lsolves=%d cost=%.2e\n",
               ms, last_iters, last_lsolves, last_cost);

        cudssMatrixDestroy(cH); cudssMatrixDestroy(cB); cudssMatrixDestroy(cX);
        cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
        cusparseSpGEMM_destroyDescr(spgemm);
        cusparseDestroyDnVec(vecR); cusparseDestroyDnVec(vecG);
        cusparseDestroySpMat(matJ); cusparseDestroySpMat(matJT); cusparseDestroySpMat(matH);
        cudaFree(d_x); cudaFree(d_x_trial); cudaFree(d_dx); cudaFree(d_r); cudaFree(d_r_trial);
        cudaFree(d_g); cudaFree(d_target); cudaFree(d_j_vals); cudaFree(d_jt_vals);
        cudaFree(d_j_rp); cudaFree(d_j_ci); cudaFree(d_jt_rp); cudaFree(d_jt_ci);
        cudaFree(d_eu); cudaFree(d_ev); cudaFree(d_csc_buf); cudaFree(d_buf1); cudaFree(d_buf2);
        cudaFree(d_h_rp); cudaFree(d_h_ci); cudaFree(d_h_vals); cudaFree(d_h_damp_vals); cudaFree(d_spmv_buf);
    }

    // ---- P1b: Dense Nonlinear Regression NLLS (m=4096, n=256, Cauchy(0.5)) ----
    {
        const int m = 4096, n = 256;
        uint64_t st = 0x17022026ULL;
        double inv_sn = 1.0 / std::sqrt((double)n);
        std::vector<T> a_col(m * n), x_true(n), x0_h(n), y_h(m);
        for (int i = 0; i < m * n; ++i) a_col[i] = (T)(lcg(st) * inv_sn);
        for (int i = 0; i < n; ++i) x_true[i] = (T)(0.5 * std::sin(i * 0.13));

        T *d_A, *d_Jw, *d_H_orig, *d_H, *d_x, *d_x_trial, *d_dx, *d_u, *d_y, *d_r, *d_rw, *d_sw, *d_bc, *d_ones, *d_g;
        CHECK_CUDA(cudaMalloc(&d_A, m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_Jw, m * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_H_orig, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_H, n * n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x_trial, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_dx, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_u, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_r, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rw, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sw, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_bc, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ones, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_g, n * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_A, a_col.data(), m * n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, x_true.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        T one = T(1), zero = T(0), neg_one = T(-1);
        CHECK_CUBLAS(CudaTraits<T>::gemv(cublas, CUBLAS_OP_N, m, n, &one, d_A, m, d_x, &zero, d_u));
        std::vector<T> u_h(m);
        CHECK_CUDA(cudaMemcpy(u_h.data(), d_u, m * sizeof(T), cudaMemcpyDeviceToHost));
        for (int i = 0; i < m; ++i) {
            double uf = (double)u_h[i];
            double out = (i % 20 == 0) ? 4.0 * lcg(st) : 0.0;
            y_h[i] = (T)(uf + 0.2 * uf * uf * uf + out);
        }
        for (int i = 0; i < n; ++i) x0_h[i] = (T)((double)x_true[i] + 0.4 * lcg(st));
        std::vector<T> ones_h(m, T(1));
        CHECK_CUDA(cudaMemcpy(d_y, y_h.data(), m * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ones, ones_h.data(), m * sizeof(T), cudaMemcpyHostToDevice));

        int lwork = 0;
        CHECK_CUSOLVER(CudaTraits<T>::potrf_buf(cusolver, CUBLAS_FILL_MODE_LOWER, n, d_H, n, &lwork));
        T* d_work = nullptr;
        int* d_info = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, std::max(lwork, 1) * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));

        auto eval_res_and_loss = [&]() -> double {
            int mm = m, bs = 1;
            T dsq = T(0.25);
            void* a1[] = {&d_u, &d_y, &d_r, &mm};
            launch1d(kb.dense_reg_res, m, threads, a1);
            void* a2[] = {&d_r, &d_bc, &d_sw, &mm, &bs, &dsq};
            launch1d(kb.irls_cauchy, m, threads, a2);
            T cost_t = T(0);
            CHECK_CUBLAS(CudaTraits<T>::dot(cublas, m, d_bc, d_ones, &cost_t));
            return (double)cost_t;
        };

        int last_iters = 0, last_lsolves = 0;
        double last_cost = 0.0;
        double ms = bench_cuda(1, 3, [&]() {
            CHECK_CUDA(cudaMemcpy(d_x, x0_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(CudaTraits<T>::gemv(cublas, CUBLAS_OP_N, m, n, &one, d_A, m, d_x, &zero, d_u));
            double cost = eval_res_and_loss();
            double lambda = 1e-3, nu = 2.0;
            const double gtol = is_f64 ? 1e-8 : 1e-4;
            const double stol = is_f64 ? 1e-8 : 1e-4;
            const double ctol = is_f64 ? 1e-10 : 1e-6;
            int iters = 0, lsolves = 0;
            for (int iter = 0; iter < 30; ++iter) {
                int mm = m, nn = n;
                void* aj[] = {&d_A, &d_u, &d_sw, &d_Jw, &mm, &nn};
                launch1d(kb.dense_reg_jac_weighted, m * n, threads, aj);
                void* am[] = {&d_sw, &d_r, &d_rw, &mm};
                launch1d(kb.elem_mul, m, threads, am);
                CHECK_CUBLAS(CudaTraits<T>::gemv(cublas, CUBLAS_OP_T, m, n, &neg_one, d_Jw, m, d_rw, &zero, d_g));
                if (gpu_inf_norm(cublas, d_g, n) <= gtol) break;
                CHECK_CUBLAS(CudaTraits<T>::syrk(cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, m, &one, d_Jw, m, &zero, d_H_orig, n));
                bool accepted = false;
                for (int inner = 0; inner < 15; ++inner) {
                    CHECK_CUDA(cudaMemcpy(d_H, d_H_orig, n * n * sizeof(T), cudaMemcpyDeviceToDevice));
                    T lam_t = (T)lambda, min_d = T(1e-6);
                    void* ad[] = {&d_H, &d_H_orig, &nn, &lam_t, &min_d};
                    launch1d(kb.dense_add_damp_diag, n, threads, ad);
                    CHECK_CUDA(cudaMemcpy(d_dx, d_g, n * sizeof(T), cudaMemcpyDeviceToDevice));
                    CHECK_CUSOLVER(CudaTraits<T>::potrf(cusolver, CUBLAS_FILL_MODE_LOWER, n, d_H, n, d_work, lwork, d_info));
                    CHECK_CUSOLVER(CudaTraits<T>::potrs(cusolver, CUBLAS_FILL_MODE_LOWER, n, 1, d_H, n, d_dx, n, d_info));
                    lsolves++;
                    CHECK_CUDA(cudaMemcpy(d_x_trial, d_x, n * sizeof(T), cudaMemcpyDeviceToDevice));
                    CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &one, d_dx, d_x_trial));
                    CHECK_CUBLAS(CudaTraits<T>::gemv(cublas, CUBLAS_OP_N, m, n, &one, d_A, m, d_x_trial, &zero, d_u));
                    double trial_cost = eval_res_and_loss();
                    if (trial_cost < cost) {
                        double dc = cost - trial_cost;
                        CHECK_CUDA(cudaMemcpy(d_x, d_x_trial, n * sizeof(T), cudaMemcpyDeviceToDevice));
                        cost = trial_cost;
                        lambda = std::max(1e-12, lambda * 0.3333333333333333);
                        nu = 2.0;
                        accepted = true;
                        iters++;
                        T dx_nrm = T(0), x_nrm = T(0);
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_dx, &dx_nrm));
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_x, &x_nrm));
                        if ((double)dx_nrm <= stol * ((double)x_nrm + stol) || dc <= ctol * std::max(1.0, cost)) {
                            iter = 30;
                        }
                        break;
                    } else {
                        lambda *= nu;
                        nu *= 2.0;
                    }
                }
                if (!accepted) break;
            }
            last_iters = iters; last_lsolves = lsolves; last_cost = cost;
        });
        printf("[P1b DenseReg m=4096 n=256 Cauchy]    cuBLAS+cuSOLVER LM:    %8.2f ms  iters=%d lsolves=%d cost=%.2e\n",
               ms, last_iters, last_lsolves, last_cost);

        cudaFree(d_A); cudaFree(d_Jw); cudaFree(d_H_orig); cudaFree(d_H); cudaFree(d_x);
        cudaFree(d_x_trial); cudaFree(d_dx); cudaFree(d_u); cudaFree(d_y); cudaFree(d_r);
        cudaFree(d_rw); cudaFree(d_sw); cudaFree(d_bc); cudaFree(d_ones); cudaFree(d_g);
        cudaFree(d_work); cudaFree(d_info);
    }

    // ---- P1c: GPU IRLS Robust Loss Kernel (m = 1,048,576, bs = 4, Cauchy) ----
    {
        const int m = 1048576, bs = 4, nb = m / bs;
        uint64_t st = 0x17032026ULL;
        std::vector<T> r_h(m), ones_h(nb, T(1));
        for (int i = 0; i < m; ++i) r_h[i] = (T)(2.0 * lcg(st));
        T *d_r, *d_bc, *d_sw, *d_ones;
        CHECK_CUDA(cudaMalloc(&d_r, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_bc, nb * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sw, m * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ones, nb * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_r, r_h.data(), m * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ones, ones_h.data(), nb * sizeof(T), cudaMemcpyHostToDevice));
        double ms = bench_cuda(3, 15, [&]() {
            int nblocks = nb, bsz = bs;
            T dsq = T(1);
            void* args[] = {&d_r, &d_bc, &d_sw, &nblocks, &bsz, &dsq};
            launch1d(kb.irls_cauchy, nb, threads, args);
            T sum_t = T(0);
            CHECK_CUBLAS(CudaTraits<T>::dot(cublas, nb, d_bc, d_ones, &sum_t));
        });
        double bytes = (double)(2 * m + nb) * (double)sizeof(T);
        double gbs = bytes / (ms * 1e6);
        printf("[P1c IRLS RobustLoss m=1M bs=4]       Native CUDA Cauchy:    %8.3f ms  (%6.1f GB/s)\n", ms, gbs);
        cudaFree(d_r); cudaFree(d_bc); cudaFree(d_sw); cudaFree(d_ones);
    }

    // ---- P2a: 2D Bratu PDE JFNK (64x64, n=4096, λ=3.0) — Native CUDA GMRES(30) unprec ----
    {
        const int nx = 64, ny = 64, n = nx * ny;
        const double h = 1.0 / (double)(nx + 1);
        const T scale = (T)(3.0 * h * h);
        std::vector<int> rp(n + 1), ci;
        std::vector<T> vals;
        rp[0] = 0;
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int i = iy * nx + ix;
                if (iy > 0) { ci.push_back((iy - 1) * nx + ix); vals.push_back(T(-1)); }
                if (ix > 0) { ci.push_back(iy * nx + ix - 1); vals.push_back(T(-1)); }
                ci.push_back(i); vals.push_back(T(4));
                if (ix + 1 < nx) { ci.push_back(iy * nx + ix + 1); vals.push_back(T(-1)); }
                if (iy + 1 < ny) { ci.push_back((iy + 1) * nx + ix); vals.push_back(T(-1)); }
                rp[i + 1] = (int)ci.size();
            }
        }
        int nnz = (int)ci.size();
        int *d_rp, *d_ci;
        T *d_vals, *d_x, *d_x_pert, *d_f, *d_fp, *d_tmp, *d_dx, *d_w, *d_V;
        const int m_gm = 30;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x_pert, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_f, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_fp, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_dx, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_w, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_V, (size_t)n * (m_gm + 1) * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matL;
        cusparseDnVecDescr_t vx, vtmp;
        CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx, n, d_x, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vtmp, n, d_tmp, CudaTraits<T>::dtype));
        T one = T(1), zero = T(0);
        size_t spmv_sz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matL, vx, &zero, vtmp, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
        void* d_spmv_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 1)));

        auto eval_f = [&](T* x_ptr, T* f_ptr) {
            CHECK_CUSPARSE(cusparseDnVecSetValues(vx, x_ptr));
            CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &one, matL, vx, &zero, vtmp, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            int nn = n;
            T sc = scale;
            void* args[] = {&d_tmp, &x_ptr, &f_ptr, &sc, &nn};
            launch1d(kb.bratu_res, n, threads, args);
        };
        auto launch_jvp = [&](T* fp, T* f0, T* jv, T inv_eps) {
            int nn = n;
            void* args[] = {&fp, &f0, &jv, &inv_eps, &nn};
            launch1d(kb.fd_jvp, n, threads, args);
        };

        int last_nit = 0, last_lit = 0;
        double last_res = 0.0;
        double ms = bench_cuda(1, 3, [&]() {
            CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
            eval_f(d_x, d_f);
            T fn_t = T(0);
            CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_f, &fn_t));
            double f0 = (double)fn_t, fn = f0;
            const double atol = is_f64 ? 1e-9 : 1e-4;
            const double rtol = is_f64 ? 1e-8 : 1e-4;
            const double eps_sqrt = std::sqrt(is_f64 ? 2.220446049250313e-16 : 1.1920929e-7);
            double eta = 0.1;
            int nit = 0, lit = 0;
            for (int iter = 0; iter < 25; ++iter) {
                if (fn <= atol + rtol * f0) break;
                T xn_t = T(0);
                CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_x, &xn_t));
                double x_norm = (double)xn_t;
                CHECK_CUDA(cudaMemset(d_dx, 0, n * sizeof(T)));
                double tol_lin = eta * fn;
                int total_k = 0;
                while (total_k < 300) {
                    CHECK_CUDA(cudaMemcpy(d_V, d_f, n * sizeof(T), cudaMemcpyDeviceToDevice));
                    T neg1 = T(-1);
                    CHECK_CUBLAS(CudaTraits<T>::scal(cublas, n, &neg1, d_V));
                    if (total_k > 0) {
                        T dxn = T(0);
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_dx, &dxn));
                        if ((double)dxn > 0.0) {
                            double eps = eps_sqrt * (1.0 + x_norm) / (double)dxn;
                            CHECK_CUDA(cudaMemcpy(d_x_pert, d_x, n * sizeof(T), cudaMemcpyDeviceToDevice));
                            T eps_t = (T)eps;
                            CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &eps_t, d_dx, d_x_pert));
                            eval_f(d_x_pert, d_fp);
                            launch_jvp(d_fp, d_f, d_w, (T)(1.0 / eps));
                            CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &neg1, d_w, d_V));
                        }
                    }
                    T beta_t = T(0);
                    CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_V, &beta_t));
                    double beta = (double)beta_t;
                    if (beta <= tol_lin || beta == 0.0) break;
                    T inv_b = (T)(1.0 / beta);
                    CHECK_CUBLAS(CudaTraits<T>::scal(cublas, n, &inv_b, d_V));
                    std::vector<double> H((m_gm + 1) * m_gm, 0.0), cs(m_gm, 0.0), sn(m_gm, 0.0), g_gm(m_gm + 1, 0.0);
                    g_gm[0] = beta;
                    int k_done = 0;
                    for (int j = 0; j < m_gm && total_k < 300; ++j) {
                        T* vj = d_V + (size_t)j * n;
                        double eps = eps_sqrt * (1.0 + x_norm);
                        CHECK_CUDA(cudaMemcpy(d_x_pert, d_x, n * sizeof(T), cudaMemcpyDeviceToDevice));
                        T eps_t = (T)eps;
                        CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &eps_t, vj, d_x_pert));
                        eval_f(d_x_pert, d_fp);
                        launch_jvp(d_fp, d_f, d_w, (T)(1.0 / eps));
                        for (int i = 0; i <= j; ++i) {
                            T hij = T(0);
                            CHECK_CUBLAS(CudaTraits<T>::dot(cublas, n, d_V + (size_t)i * n, d_w, &hij));
                            H[i + j * (m_gm + 1)] = (double)hij;
                            T neg_h = -hij;
                            CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &neg_h, d_V + (size_t)i * n, d_w));
                        }
                        T hj1 = T(0);
                        CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_w, &hj1));
                        H[(j + 1) + j * (m_gm + 1)] = (double)hj1;
                        if ((double)hj1 > 0.0) {
                            T inv_h = (T)(1.0 / (double)hj1);
                            CHECK_CUDA(cudaMemcpy(d_V + (size_t)(j + 1) * n, d_w, n * sizeof(T), cudaMemcpyDeviceToDevice));
                            CHECK_CUBLAS(CudaTraits<T>::scal(cublas, n, &inv_h, d_V + (size_t)(j + 1) * n));
                        }
                        for (int i = 0; i < j; ++i) {
                            double tmp = cs[i] * H[i + j * (m_gm + 1)] + sn[i] * H[(i + 1) + j * (m_gm + 1)];
                            H[(i + 1) + j * (m_gm + 1)] = -sn[i] * H[i + j * (m_gm + 1)] + cs[i] * H[(i + 1) + j * (m_gm + 1)];
                            H[i + j * (m_gm + 1)] = tmp;
                        }
                        double a = H[j + j * (m_gm + 1)], b = H[(j + 1) + j * (m_gm + 1)];
                        double r_g = std::hypot(a, b);
                        cs[j] = (r_g > 0.0) ? a / r_g : 1.0;
                        sn[j] = (r_g > 0.0) ? b / r_g : 0.0;
                        H[j + j * (m_gm + 1)] = r_g;
                        H[(j + 1) + j * (m_gm + 1)] = 0.0;
                        double gj = g_gm[j];
                        g_gm[j] = cs[j] * gj;
                        g_gm[j + 1] = -sn[j] * gj;
                        total_k++; lit++; k_done = j + 1;
                        if (std::fabs(g_gm[j + 1]) <= tol_lin) break;
                    }
                    std::vector<double> y_gm(k_done, 0.0);
                    for (int i = k_done - 1; i >= 0; --i) {
                        double s = g_gm[i];
                        for (int j = i + 1; j < k_done; ++j) s -= H[i + j * (m_gm + 1)] * y_gm[j];
                        y_gm[i] = s / H[i + i * (m_gm + 1)];
                    }
                    for (int i = 0; i < k_done; ++i) {
                        T yi = (T)y_gm[i];
                        CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &yi, d_V + (size_t)i * n, d_dx));
                    }
                    if (std::fabs(g_gm[k_done]) <= tol_lin) break;
                }
                CHECK_CUBLAS(CudaTraits<T>::axpy(cublas, n, &one, d_dx, d_x));
                double prev_fn = fn;
                eval_f(d_x, d_f);
                CHECK_CUBLAS(CudaTraits<T>::nrm2(cublas, n, d_f, &fn_t));
                fn = (double)fn_t;
                double eta_new = 0.9 * (fn / prev_fn) * (fn / prev_fn);
                eta = std::min(0.5, std::max(eta_new, 1e-12));
                nit++;
            }
            last_nit = nit; last_lit = lit; last_res = fn;
        });
        printf("[P2a Bratu 64x64 n=4096 λ=3.0]        Native CUDA JFNK:      %8.2f ms  nit=%d lit=%d res=%.2e\n",
               ms, last_nit, last_lit, last_res);

        cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vtmp); cusparseDestroySpMat(matL);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_x); cudaFree(d_x_pert);
        cudaFree(d_f); cudaFree(d_fp); cudaFree(d_tmp); cudaFree(d_dx); cudaFree(d_w); cudaFree(d_V);
        cudaFree(d_spmv_buf);
    }

    // ---- P3a & P3b: Native CUDA cuDSS 0.7.0 ADMM QP (64x64 & 128x128) ----
    const int sizes[2] = {64, 128};
    const char* labels[2] = {"P3a QP 64x64 n=4096", "P3b QP 128x128 n=16384"};
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        int nx = sizes[s_idx], n = nx * nx;
        const T sigma = T(1e-6), rho = T(0.1), inv_rho = T(1.0 / 0.1), alpha = T(1.6);
        std::vector<int> p_rp(n + 1), p_ci;
        std::vector<T> p_vals;
        p_rp[0] = 0;
        for (int iy = 0; iy < nx; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int i = iy * nx + ix;
                if (iy > 0) { p_ci.push_back((iy - 1) * nx + ix); p_vals.push_back(T(-1)); }
                if (ix > 0) { p_ci.push_back(iy * nx + ix - 1); p_vals.push_back(T(-1)); }
                p_ci.push_back(i); p_vals.push_back(T(4));
                if (ix + 1 < nx) { p_ci.push_back(iy * nx + ix + 1); p_vals.push_back(T(-1)); }
                if (iy + 1 < nx) { p_ci.push_back((iy + 1) * nx + ix); p_vals.push_back(T(-1)); }
                p_rp[i + 1] = (int)p_ci.size();
            }
        }
        int p_nnz = (int)p_ci.size();

        int k_dim = 2 * n;
        std::vector<int> k_rp(k_dim + 1), k_ci;
        std::vector<T> k_vals;
        k_rp[0] = 0;
        for (int i = 0; i < n; ++i) {
            for (int idx = p_rp[i]; idx < p_rp[i + 1]; ++idx) {
                int c = p_ci[idx];
                T v = p_vals[idx] + ((c == i) ? sigma : T(0));
                k_ci.push_back(c); k_vals.push_back(v);
            }
            k_ci.push_back(n + i); k_vals.push_back(T(1));
            k_rp[i + 1] = (int)k_ci.size();
        }
        for (int i = 0; i < n; ++i) {
            k_ci.push_back(i); k_vals.push_back(T(1));
            k_ci.push_back(n + i); k_vals.push_back(-inv_rho);
            k_rp[n + i + 1] = (int)k_ci.size();
        }
        int k_nnz = (int)k_ci.size();

        std::vector<T> q_h(n), q2_h(n), l_h(n, T(0)), u_h(n, T(0.25));
        for (int iy = 0; iy < nx; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                double sx = (ix + 1.0) / (nx + 1.0), sy = (iy + 1.0) / (nx + 1.0);
                double base = -2.0 * std::sin(M_PI * sx) * std::sin(M_PI * sy);
                q_h[iy * nx + ix] = (T)base;
                q2_h[iy * nx + ix] = (T)(base * 1.03 + 0.01);
            }
        }

        int *d_k_rp, *d_k_ci, *d_p_rp, *d_p_ci;
        T *d_k_vals, *d_p_vals, *d_q, *d_q2, *d_l, *d_u, *d_x, *d_z, *d_y, *d_rhs, *d_sol, *d_px, *d_rprim, *d_rdual;
        CHECK_CUDA(cudaMalloc(&d_k_rp, (k_dim + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_k_ci, k_nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_k_vals, k_nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_p_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_p_ci, p_nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_p_vals, p_nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_q, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_q2, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_l, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_u, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rhs, k_dim * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_sol, k_dim * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_px, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rprim, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_rdual, n * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_k_rp, k_rp.data(), (k_dim + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k_ci, k_ci.data(), k_nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k_vals, k_vals.data(), k_nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_p_rp, p_rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_p_ci, p_ci.data(), p_nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_p_vals, p_vals.data(), p_nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, q_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q2, q2_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_l, l_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_u, u_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matP;
        cusparseDnVecDescr_t vx, vpx;
        CHECK_CUSPARSE(cusparseCreateCsr(&matP, n, n, p_nnz, d_p_rp, d_p_ci, d_p_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vx, n, d_x, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vpx, n, d_px, CudaTraits<T>::dtype));
        T one = T(1), zero = T(0);
        size_t spmv_sz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, matP, vx, &zero, vpx, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_sz));
        void* d_spmv_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spmv_buf, std::max<size_t>(spmv_sz, 1)));

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t cK, cB, cX;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(cudss, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&cK, k_dim, k_dim, k_nnz, d_k_rp, nullptr, d_k_ci, d_k_vals,
            CUDA_R_32I, CudaTraits<T>::dtype, CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&cB, k_dim, 1, k_dim, d_rhs, CudaTraits<T>::dtype, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&cX, k_dim, 1, k_dim, d_sol, CudaTraits<T>::dtype, CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cK, cX, cB));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cK, cX, cB));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto ts0 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_ANALYSIS, cfg, data, cK, cX, cB));
        CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_FACTORIZATION, cfg, data, cK, cX, cB));
        CHECK_CUDA(cudaDeviceSynchronize());
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        const double eps = is_f64 ? 1e-4 : 1e-3;
        auto run_admm = [&](const T* q_ptr, bool cold, int& out_iters, double& out_pr, double& out_dr) {
            if (cold) {
                CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
                CHECK_CUDA(cudaMemset(d_z, 0, n * sizeof(T)));
                CHECK_CUDA(cudaMemset(d_y, 0, n * sizeof(T)));
            }
            double q_inf = gpu_inf_norm(cublas, q_ptr, n);
            int it = 0, nn = n;
            T sig = sigma, irho = inv_rho, alp = alpha, rh = rho;
            double pr = 0.0, dr = 0.0;
            for (int k = 1; k <= 4000; ++k) {
                void* a_rhs[] = {&d_x, &q_ptr, &d_z, &d_y, &d_rhs, &nn, &sig, &irho};
                launch1d(kb.admm_build_rhs, n, threads, a_rhs);
                CHECK_CUDSS(cudssExecute(cudss, CUDSS_PHASE_SOLVE, cfg, data, cK, cX, cB));
                void* a_upd[] = {&d_x, &d_z, &d_y, &d_sol, &d_l, &d_u, &nn, &alp, &rh, &irho};
                launch1d(kb.admm_update, n, threads, a_upd);
                it = k;
                if (k % 25 == 0) {
                    void* a_sub[] = {&d_x, &d_z, &d_rprim, &nn};
                    launch1d(kb.vec_sub, n, threads, a_sub);
                    pr = gpu_inf_norm(cublas, d_rprim, n);
                    double x_inf = gpu_inf_norm(cublas, d_x, n);
                    double z_inf = gpu_inf_norm(cublas, d_z, n);
                    CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &one, matP, vx, &zero, vpx, CudaTraits<T>::dtype, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
                    void* a_add3[] = {&d_px, &d_y, &q_ptr, &d_rdual, &nn};
                    launch1d(kb.vec_add3, n, threads, a_add3);
                    dr = gpu_inf_norm(cublas, d_rdual, n);
                    double px_inf = gpu_inf_norm(cublas, d_px, n);
                    double y_inf = gpu_inf_norm(cublas, d_y, n);
                    double eps_p = eps + eps * std::max(x_inf, z_inf);
                    double eps_d = eps + eps * std::max({px_inf, y_inf, q_inf});
                    if (pr <= eps_p && dr <= eps_d) break;
                }
            }
            out_iters = it; out_pr = pr; out_dr = dr;
        };

        int cold_it = 0, ws_it = 0;
        double cold_pr = 0, cold_dr = 0, ws_pr = 0, ws_dr = 0;
        double cold_ms = bench_cuda(1, 3, [&]() { run_admm(d_q, true, cold_it, cold_pr, cold_dr); });
        T *d_x0, *d_z0, *d_y0;
        CHECK_CUDA(cudaMalloc(&d_x0, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_z0, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y0, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_x0, d_x, n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_z0, d_z, n * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_y0, d_y, n * sizeof(T), cudaMemcpyDeviceToDevice));
        double ws_ms = bench_cuda(1, 3, [&]() {
            CHECK_CUDA(cudaMemcpy(d_x, d_x0, n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_z, d_z0, n * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_y, d_y0, n * sizeof(T), cudaMemcpyDeviceToDevice));
            run_admm(d_q2, false, ws_it, ws_pr, ws_dr);
        });
        printf("[%-22s]              cuDSS ADMM setup=%6.1fms cold=%7.2f ms  iters=%d pr=%.2e dr=%.2e\n",
               labels[s_idx], setup_ms, cold_ms, cold_it, cold_pr, cold_dr);
        printf("[%-22s]              cuDSS ADMM warm-start: %8.2f ms  iters=%d pr=%.2e dr=%.2e\n",
               labels[s_idx], ws_ms, ws_it, ws_pr, ws_dr);

        cudaFree(d_x0); cudaFree(d_z0); cudaFree(d_y0);
        cudssMatrixDestroy(cK); cudssMatrixDestroy(cB); cudssMatrixDestroy(cX);
        cudssDataDestroy(cudss, data); cudssConfigDestroy(cfg);
        cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vpx); cusparseDestroySpMat(matP);
        cudaFree(d_k_rp); cudaFree(d_k_ci); cudaFree(d_k_vals); cudaFree(d_p_rp); cudaFree(d_p_ci);
        cudaFree(d_p_vals); cudaFree(d_q); cudaFree(d_q2); cudaFree(d_l); cudaFree(d_u);
        cudaFree(d_x); cudaFree(d_z); cudaFree(d_y); cudaFree(d_rhs); cudaFree(d_sol);
        cudaFree(d_px); cudaFree(d_rprim); cudaFree(d_rdual); cudaFree(d_spmv_buf);
    }
}

int main() {
    CHECK_CUDA(cudaFree(0)); // initialize primary CUDA context
    CUmodule mod = compile_kernels_nvrtc();
    KernelBundle kb_f32 = load_bundle(mod, "f32");
    KernelBundle kb_f64 = load_bundle(mod, "f64");

    cublasHandle_t cublas;
    cusparseHandle_t cusparse;
    cusolverDnHandle_t cusolver;
    cudssHandle_t cudss;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
    CHECK_CUDSS(cudssCreate(&cudss));

    run_suite<float>(kb_f32, cublas, cusparse, cusolver, cudss);
    run_suite<double>(kb_f64, cublas, cusparse, cusolver, cudss);

    CHECK_CUDSS(cudssDestroy(cudss));
    CHECK_CUSOLVER(cusolverDnDestroy(cusolver));
    CHECK_CUSPARSE(cusparseDestroy(cusparse));
    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CU(cuModuleUnload(mod));
    return 0;
}
