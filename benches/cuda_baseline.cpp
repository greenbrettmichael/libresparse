// Native NVIDIA cuBLAS + cuSPARSE Tier 1 reference benchmark for `libresparse`.
//
// Uses standard C++17 + NVRTC for the 5 tiny fused PCG update kernels so it compiles
// cleanly with any host g++/clang++ version (including GCC 15+) without nvcc host-compiler issues.
//
// Compile & run:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
//       benches/cuda_baseline.cpp -lcudart -lcublas -lcusparse -lnvrtc -lcuda \
//       -o target/cuda_baseline
//   ./target/cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <nvrtc.h>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t err = (call);                                                                 \
        if (err != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err));                                                \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CU(call)                                                                            \
    do {                                                                                          \
        CUresult res = (call);                                                                    \
        if (res != CUDA_SUCCESS) {                                                                \
            const char* msg = nullptr;                                                            \
            cuGetErrorString(res, &msg);                                                          \
            std::fprintf(stderr, "CUDA driver error %s:%d: %s\n", __FILE__, __LINE__,             \
                         msg ? msg : "unknown");                                                  \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_NVRTC(call)                                                                         \
    do {                                                                                          \
        nvrtcResult res = (call);                                                                 \
        if (res != NVRTC_SUCCESS) {                                                               \
            std::fprintf(stderr, "NVRTC error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         nvrtcGetErrorString(res));                                               \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CUBLAS(call)                                                                        \
    do {                                                                                          \
        cublasStatus_t st = (call);                                                               \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                        \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st);        \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CUSPARSE(call)                                                                      \
    do {                                                                                          \
        cusparseStatus_t st = (call);                                                             \
        if (st != CUSPARSE_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "cuSPARSE error %s:%d: %d\n", __FILE__, __LINE__, (int)st);      \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// ============================================================================
// NVRTC-compiled fused PCG helper kernels (exact match with libresparse)
// ============================================================================

static const char* kPcgKernelsSrc = R"CUDA(
extern "C" {

__global__ void compute_alpha_f32(const float* rho, const float* pap, float* alpha) {
    float d = pap[0];
    alpha[0] = (d == 0.0f) ? 0.0f : (rho[0] / d);
}
__global__ void compute_beta_f32(const float* rho_new, const float* rho_old, float* beta) {
    float ro = rho_old[0];
    beta[0] = (ro == 0.0f) ? 0.0f : (rho_new[0] / ro);
}
__global__ void pcg_update_x_r_f32(const float* alpha, const float* p, const float* ap, float* x, float* r, int n) {
    float a = alpha[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        x[i] = x[i] + a * p[i];
        r[i] = r[i] - a * ap[i];
    }
}
__global__ void pcg_update_p_f32(const float* beta, const float* z, float* p, int n) {
    float b = beta[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        p[i] = z[i] + b * p[i];
    }
}
__global__ void hadamard_mul_f32(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = a[i] * b[i];
    }
}

__global__ void compute_alpha_f64(const double* rho, const double* pap, double* alpha) {
    double d = pap[0];
    alpha[0] = (d == 0.0) ? 0.0 : (rho[0] / d);
}
__global__ void compute_beta_f64(const double* rho_new, const double* rho_old, double* beta) {
    double ro = rho_old[0];
    beta[0] = (ro == 0.0) ? 0.0 : (rho_new[0] / ro);
}
__global__ void pcg_update_x_r_f64(const double* alpha, const double* p, const double* ap, double* x, double* r, int n) {
    double a = alpha[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        x[i] = x[i] + a * p[i];
        r[i] = r[i] - a * ap[i];
    }
}
__global__ void pcg_update_p_f64(const double* beta, const double* z, double* p, int n) {
    double b = beta[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        p[i] = z[i] + b * p[i];
    }
}
__global__ void hadamard_mul_f64(const double* a, const double* b, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = a[i] * b[i];
    }
}

}
)CUDA";

struct PcgKernels {
    CUmodule mod = nullptr;
    CUfunction compute_alpha_f32 = nullptr;
    CUfunction compute_beta_f32 = nullptr;
    CUfunction pcg_update_x_r_f32 = nullptr;
    CUfunction pcg_update_p_f32 = nullptr;
    CUfunction hadamard_mul_f32 = nullptr;
    CUfunction compute_alpha_f64 = nullptr;
    CUfunction compute_beta_f64 = nullptr;
    CUfunction pcg_update_x_r_f64 = nullptr;
    CUfunction pcg_update_p_f64 = nullptr;
    CUfunction hadamard_mul_f64 = nullptr;

    static PcgKernels compile(int major, int minor) {
        nvrtcProgram prog;
        CHECK_NVRTC(nvrtcCreateProgram(&prog, kPcgKernelsSrc, "pcg_kernels.cu", 0, nullptr, nullptr));
        std::string arch = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);
        const char* opts[] = {arch.c_str()};
        nvrtcResult res = nvrtcCompileProgram(prog, 1, opts);
        if (res != NVRTC_SUCCESS) {
            size_t log_sz = 0;
            nvrtcGetProgramLogSize(prog, &log_sz);
            std::string log(log_sz, '\0');
            nvrtcGetProgramLog(prog, log.data());
            std::fprintf(stderr, "NVRTC compile failed:\n%s\n", log.c_str());
            std::exit(1);
        }
        size_t ptx_sz = 0;
        CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
        std::string ptx(ptx_sz, '\0');
        CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
        CHECK_NVRTC(nvrtcDestroyProgram(&prog));

        PcgKernels k;
        CHECK_CU(cuModuleLoadData(&k.mod, ptx.data()));
        CHECK_CU(cuModuleGetFunction(&k.compute_alpha_f32, k.mod, "compute_alpha_f32"));
        CHECK_CU(cuModuleGetFunction(&k.compute_beta_f32, k.mod, "compute_beta_f32"));
        CHECK_CU(cuModuleGetFunction(&k.pcg_update_x_r_f32, k.mod, "pcg_update_x_r_f32"));
        CHECK_CU(cuModuleGetFunction(&k.pcg_update_p_f32, k.mod, "pcg_update_p_f32"));
        CHECK_CU(cuModuleGetFunction(&k.hadamard_mul_f32, k.mod, "hadamard_mul_f32"));
        CHECK_CU(cuModuleGetFunction(&k.compute_alpha_f64, k.mod, "compute_alpha_f64"));
        CHECK_CU(cuModuleGetFunction(&k.compute_beta_f64, k.mod, "compute_beta_f64"));
        CHECK_CU(cuModuleGetFunction(&k.pcg_update_x_r_f64, k.mod, "pcg_update_x_r_f64"));
        CHECK_CU(cuModuleGetFunction(&k.pcg_update_p_f64, k.mod, "pcg_update_p_f64"));
        CHECK_CU(cuModuleGetFunction(&k.hadamard_mul_f64, k.mod, "hadamard_mul_f64"));
        return k;
    }
};

template <typename T>
struct CudaTraits;

template <>
struct CudaTraits<float> {
    static constexpr const char* name = "f32";
    static constexpr cudaDataType dtype = CUDA_R_32F;
    static constexpr double rtol = 1e-5;

    static void axpy(cublasHandle_t h, int n, const float* alpha, const float* x, float* y) {
        CHECK_CUBLAS(cublasSaxpy(h, n, alpha, x, 1, y, 1));
    }
    static void dot(cublasHandle_t h, int n, const float* x, const float* y, float* out) {
        CHECK_CUBLAS(cublasSdot(h, n, x, 1, y, 1, out));
    }
    static void iamax(cublasHandle_t h, int n, const float* x, int* out) {
        CHECK_CUBLAS(cublasIsamax(h, n, x, 1, out));
    }
    static CUfunction fn_alpha(const PcgKernels& k) { return k.compute_alpha_f32; }
    static CUfunction fn_beta(const PcgKernels& k) { return k.compute_beta_f32; }
    static CUfunction fn_xr(const PcgKernels& k) { return k.pcg_update_x_r_f32; }
    static CUfunction fn_p(const PcgKernels& k) { return k.pcg_update_p_f32; }
    static CUfunction fn_had(const PcgKernels& k) { return k.hadamard_mul_f32; }
};

template <>
struct CudaTraits<double> {
    static constexpr const char* name = "f64";
    static constexpr cudaDataType dtype = CUDA_R_64F;
    static constexpr double rtol = 1e-6;

    static void axpy(cublasHandle_t h, int n, const double* alpha, const double* x, double* y) {
        CHECK_CUBLAS(cublasDaxpy(h, n, alpha, x, 1, y, 1));
    }
    static void dot(cublasHandle_t h, int n, const double* x, const double* y, double* out) {
        CHECK_CUBLAS(cublasDdot(h, n, x, 1, y, 1, out));
    }
    static void iamax(cublasHandle_t h, int n, const double* x, int* out) {
        CHECK_CUBLAS(cublasIdamax(h, n, x, 1, out));
    }
    static CUfunction fn_alpha(const PcgKernels& k) { return k.compute_alpha_f64; }
    static CUfunction fn_beta(const PcgKernels& k) { return k.compute_beta_f64; }
    static CUfunction fn_xr(const PcgKernels& k) { return k.pcg_update_x_r_f64; }
    static CUfunction fn_p(const PcgKernels& k) { return k.pcg_update_p_f64; }
    static CUfunction fn_had(const PcgKernels& k) { return k.hadamard_mul_f64; }
};

template <typename T>
static void build_2d_poisson(int nx, int ny, std::vector<int>& row_ptr, std::vector<int>& col_ind,
                             std::vector<T>& values) {
    int n = nx * ny;
    row_ptr.clear();
    col_ind.clear();
    values.clear();
    row_ptr.reserve(n + 1);
    col_ind.reserve(5 * n);
    values.reserve(5 * n);
    row_ptr.push_back(0);
    for (int gy = 0; gy < ny; ++gy) {
        for (int gx = 0; gx < nx; ++gx) {
            int row = gy * nx + gx;
            if (gy > 0) {
                col_ind.push_back((gy - 1) * nx + gx);
                values.push_back(T(-1));
            }
            if (gx > 0) {
                col_ind.push_back(gy * nx + (gx - 1));
                values.push_back(T(-1));
            }
            col_ind.push_back(row);
            values.push_back(T(4));
            if (gx + 1 < nx) {
                col_ind.push_back(gy * nx + (gx + 1));
                values.push_back(T(-1));
            }
            if (gy + 1 < ny) {
                col_ind.push_back((gy + 1) * nx + gx);
                values.push_back(T(-1));
            }
            row_ptr.push_back((int)col_ind.size());
        }
    }
}

template <typename T>
static void run_suite(cublasHandle_t cublas, cusparseHandle_t cusparse, const PcgKernels& kernels) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t elem_bytes = sizeof(T);

    std::printf("\n=== Native cuBLAS + cuSPARSE (%s) ===\n", CudaTraits<T>::name);
    std::printf("%-26s %10s %12s %12s\n", "Benchmark", "Size", "Latency", "Bandwidth");

    // 1. cuBLAS Level-1
    const int sizes[] = {10000, 100000, 1000000, 10000000};
    for (int n : sizes) {
        std::vector<T> hx(n), hy(n);
        for (int i = 0; i < n; ++i) {
            hx[i] = T((i % 97) * 0.01);
            hy[i] = T((i % 89) * 0.01);
        }
        T *dx = nullptr, *dy = nullptr, *d_scalar = nullptr;
        int* d_idx = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&dy, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_scalar, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_idx, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), (size_t)n * elem_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dy, hy.data(), (size_t)n * elem_bytes, cudaMemcpyHostToDevice));

        T alpha = T(0.5);
        int iters = (n >= 10000000) ? 30 : (n >= 1000000) ? 100 : 200;

        CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST));
        for (int k = 0; k < 5; ++k) CudaTraits<T>::axpy(cublas, n, &alpha, dx, dy);
        CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE));
        for (int k = 0; k < 5; ++k) {
            CudaTraits<T>::dot(cublas, n, dx, dy, d_scalar);
            CudaTraits<T>::iamax(cublas, n, dx, d_idx);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // cublasAxpy
        CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST));
        std::vector<double> samples;
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            for (int k = 0; k < iters; ++k) CudaTraits<T>::axpy(cublas, n, &alpha, dx, dy);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / iters);
        }
        double dt = median(samples);
        std::printf("%-26s %10d %9.2f us %8.1f GB/s\n", "cublasAxpy", n, dt * 1e6,
                    (3.0 * n * elem_bytes) / dt / 1e9);

        // cublasDot (device pointer mode)
        CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE));
        samples.clear();
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            for (int k = 0; k < iters; ++k) CudaTraits<T>::dot(cublas, n, dx, dy, d_scalar);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / iters);
        }
        dt = median(samples);
        std::printf("%-26s %10d %9.2f us %8.1f GB/s\n", "cublasDot", n, dt * 1e6,
                    (2.0 * n * elem_bytes) / dt / 1e9);

        // cublasIamax (device pointer mode)
        samples.clear();
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            for (int k = 0; k < iters; ++k) CudaTraits<T>::iamax(cublas, n, dx, d_idx);
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / iters);
        }
        dt = median(samples);
        std::printf("%-26s %10d %9.2f us %8.1f GB/s\n", "cublasIamax", n, dt * 1e6,
                    (1.0 * n * elem_bytes) / dt / 1e9);

        CHECK_CUDA(cudaFree(dx));
        CHECK_CUDA(cudaFree(dy));
        CHECK_CUDA(cudaFree(d_scalar));
        CHECK_CUDA(cudaFree(d_idx));
    }

    // 2. cuSPARSE SpMV (ALG1 deterministic + ALG2 default)
    const int spmv_grids[] = {50, 200, 500, 1000};
    for (int g : spmv_grids) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_poisson<T>(g, g, rp, ci, vals);
        int nnz = (int)vals.size();

        std::vector<T> hx(n);
        for (int i = 0; i < n; ++i) hx[i] = T(std::sin(i * 0.13));

        int *d_rp = nullptr, *d_ci = nullptr;
        T *d_vals = nullptr, *d_x = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (size_t)(n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, (size_t)nnz * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_y, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), (size_t)nnz * elem_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), (size_t)n * elem_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_y, 0, (size_t)n * elem_bytes));

        cusparseSpMatDescr_t matA;
        cusparseDnVecDescr_t vecX, vecY;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                         CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n, d_y, CudaTraits<T>::dtype));

        T alpha = T(1), beta = T(0);
        int iters = (n >= 1000000) ? 40 : (n >= 250000) ? 100 : 200;

        for (int alg_idx = 0; alg_idx < 2; ++alg_idx) {
            cusparseSpMVAlg_t alg =
                (alg_idx == 0) ? CUSPARSE_SPMV_CSR_ALG1 : CUSPARSE_SPMV_CSR_ALG2;
            const char* alg_name = (alg_idx == 0) ? "alg1" : "alg2";

            size_t buf_size = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                   &alpha, matA, vecX, &beta, vecY,
                                                   CudaTraits<T>::dtype, alg, &buf_size));
            void* d_buf = nullptr;
            if (buf_size > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_size));
            CHECK_CUSPARSE(cusparseSpMV_preprocess(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                   &alpha, matA, vecX, &beta, vecY,
                                                   CudaTraits<T>::dtype, alg, d_buf));

            for (int k = 0; k < 5; ++k) {
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
                                            matA, vecX, &beta, vecY, CudaTraits<T>::dtype, alg,
                                            d_buf));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<double> samples;
            for (int s = 0; s < 5; ++s) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                for (int k = 0; k < iters; ++k) {
                    CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
                                                matA, vecX, &beta, vecY, CudaTraits<T>::dtype, alg,
                                                d_buf));
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                samples.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / iters);
            }
            double dt = median(samples);
            double bytes = double(n + 1) * 4.0 + double(nnz) * (4.0 + elem_bytes) +
                           2.0 * double(n) * elem_bytes;
            char label[64];
            std::snprintf(label, sizeof(label), "cusparse_%s %dx%d", alg_name, g, g);
            std::printf("%-26s %10d %9.2f us %8.1f GB/s\n", label, n, dt * 1e6, bytes / dt / 1e9);
            if (d_buf) CHECK_CUDA(cudaFree(d_buf));
        }

        CHECK_CUSPARSE(cusparseDestroySpMat(matA));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));
        CHECK_CUDA(cudaFree(d_rp));
        CHECK_CUDA(cudaFree(d_ci));
        CHECK_CUDA(cudaFree(d_vals));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_y));
    }

    // 3. End-to-end Jacobi-PCG using cuSPARSE SpMV (ALG1) + cuBLAS Dot (device ptr) + fused CUDA kernels
    std::printf("\n%-26s %10s %10s %12s %12s\n", "PCG Benchmark", "Unknowns", "Iters",
                "Total (ms)", "us / iter");
    const int pcg_grids[] = {50, 100, 250, 500};
    for (int g : pcg_grids) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_poisson<T>(g, g, rp, ci, vals);
        int nnz = (int)vals.size();

        std::vector<T> hb(n), h_inv_diag(n, T(0.25));
        for (int i = 0; i < n; ++i) hb[i] = T(std::cos(i * 0.11) + 0.5);

        int *d_rp = nullptr, *d_ci = nullptr;
        T *d_vals = nullptr, *d_b = nullptr, *d_inv_diag = nullptr;
        T *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr;
        T *d_rho = nullptr, *d_rho_new = nullptr, *d_pap = nullptr, *d_alpha = nullptr,
          *d_beta = nullptr, *d_rr = nullptr, *d_bb = nullptr;

        CHECK_CUDA(cudaMalloc(&d_rp, (size_t)(n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, (size_t)nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, (size_t)nnz * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_b, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_inv_diag, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_x, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_r, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_z, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_p, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_ap, (size_t)n * elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_rho, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_rho_new, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_pap, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_alpha, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_beta, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_rr, elem_bytes));
        CHECK_CUDA(cudaMalloc(&d_bb, elem_bytes));

        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), (size_t)nnz * elem_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, hb.data(), (size_t)n * elem_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(
            cudaMemcpy(d_inv_diag, h_inv_diag.data(), (size_t)n * elem_bytes, cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA;
        cusparseDnVecDescr_t vecP, vecAP;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                         CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecP, n, d_p, CudaTraits<T>::dtype));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecAP, n, d_ap, CudaTraits<T>::dtype));

        T one = T(1), zero = T(0);
        size_t buf_size = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                               matA, vecP, &zero, vecAP, CudaTraits<T>::dtype,
                                               CUSPARSE_SPMV_CSR_ALG1, &buf_size));
        void* d_buf = nullptr;
        if (buf_size > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_size));
        CHECK_CUSPARSE(cusparseSpMV_preprocess(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                               matA, vecP, &zero, vecAP, CudaTraits<T>::dtype,
                                               CUSPARSE_SPMV_CSR_ALG1, d_buf));

        const unsigned block = 256;
        const unsigned grid = (unsigned)std::min((n + 255) / 256, 32768);
        const int check_interval = 10;
        const int max_iters = 3000;
        const double rtol = CudaTraits<T>::rtol;

        CUfunction f_alpha = CudaTraits<T>::fn_alpha(kernels);
        CUfunction f_beta = CudaTraits<T>::fn_beta(kernels);
        CUfunction f_xr = CudaTraits<T>::fn_xr(kernels);
        CUfunction f_p = CudaTraits<T>::fn_p(kernels);
        CUfunction f_had = CudaTraits<T>::fn_had(kernels);

        auto run_pcg_once = [&]() -> int {
            CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE));
            CHECK_CUDA(cudaMemset(d_x, 0, (size_t)n * elem_bytes));
            CudaTraits<T>::dot(cublas, n, d_b, d_b, d_bb);
            T bb_host = 0;
            CHECK_CUDA(cudaMemcpy(&bb_host, d_bb, elem_bytes, cudaMemcpyDeviceToHost));
            double tol = rtol * std::sqrt((double)bb_host);

            CHECK_CUDA(cudaMemcpy(d_r, d_b, (size_t)n * elem_bytes, cudaMemcpyDeviceToDevice));
            void* had_args[] = {&d_inv_diag, &d_r, &d_z, &n};
            CHECK_CU(cuLaunchKernel(f_had, grid, 1, 1, block, 1, 1, 0, nullptr, had_args, nullptr));
            CHECK_CUDA(cudaMemcpy(d_p, d_z, (size_t)n * elem_bytes, cudaMemcpyDeviceToDevice));
            CudaTraits<T>::dot(cublas, n, d_r, d_z, d_rho);

            T* cur_rho = d_rho;
            T* nxt_rho = d_rho_new;

            for (int iter = 1; iter <= max_iters; ++iter) {
                CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA,
                                            vecP, &zero, vecAP, CudaTraits<T>::dtype,
                                            CUSPARSE_SPMV_CSR_ALG1, d_buf));
                CudaTraits<T>::dot(cublas, n, d_p, d_ap, d_pap);
                void* a_args[] = {&cur_rho, &d_pap, &d_alpha};
                CHECK_CU(cuLaunchKernel(f_alpha, 1, 1, 1, 1, 1, 1, 0, nullptr, a_args, nullptr));
                void* xr_args[] = {&d_alpha, &d_p, &d_ap, &d_x, &d_r, &n};
                CHECK_CU(cuLaunchKernel(f_xr, grid, 1, 1, block, 1, 1, 0, nullptr, xr_args, nullptr));

                if (iter % check_interval == 0 || iter == max_iters) {
                    CudaTraits<T>::dot(cublas, n, d_r, d_r, d_rr);
                    T rr_host = 0;
                    CHECK_CUDA(cudaMemcpy(&rr_host, d_rr, elem_bytes, cudaMemcpyDeviceToHost));
                    if (std::sqrt((double)rr_host) <= tol) return iter;
                    if (iter == max_iters) break;
                }

                CHECK_CU(cuLaunchKernel(f_had, grid, 1, 1, block, 1, 1, 0, nullptr, had_args, nullptr));
                CudaTraits<T>::dot(cublas, n, d_r, d_z, nxt_rho);
                void* b_args[] = {&nxt_rho, &cur_rho, &d_beta};
                CHECK_CU(cuLaunchKernel(f_beta, 1, 1, 1, 1, 1, 1, 0, nullptr, b_args, nullptr));
                void* p_args[] = {&d_beta, &d_z, &d_p, &n};
                CHECK_CU(cuLaunchKernel(f_p, grid, 1, 1, block, 1, 1, 0, nullptr, p_args, nullptr));
                std::swap(cur_rho, nxt_rho);
            }
            return max_iters;
        };

        // Warmup
        (void)run_pcg_once();
        CHECK_CUDA(cudaDeviceSynchronize());

        int runs = (n >= 250000) ? 3 : 5;
        std::vector<double> samples;
        int iters_done = 0;
        for (int r = 0; r < runs; ++r) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = Clock::now();
            iters_done = run_pcg_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        }
        double dt = median(samples);
        char label[64];
        std::snprintf(label, sizeof(label), "cu_pcg_jacobi %dx%d", g, g);
        std::printf("%-26s %10d %10d %11.2f %11.2f\n", label, n, iters_done, dt * 1e3,
                    (dt * 1e6) / iters_done);

        if (d_buf) CHECK_CUDA(cudaFree(d_buf));
        CHECK_CUSPARSE(cusparseDestroySpMat(matA));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vecP));
        CHECK_CUSPARSE(cusparseDestroyDnVec(vecAP));
        CHECK_CUDA(cudaFree(d_rp));
        CHECK_CUDA(cudaFree(d_ci));
        CHECK_CUDA(cudaFree(d_vals));
        CHECK_CUDA(cudaFree(d_b));
        CHECK_CUDA(cudaFree(d_inv_diag));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_r));
        CHECK_CUDA(cudaFree(d_z));
        CHECK_CUDA(cudaFree(d_p));
        CHECK_CUDA(cudaFree(d_ap));
        CHECK_CUDA(cudaFree(d_rho));
        CHECK_CUDA(cudaFree(d_rho_new));
        CHECK_CUDA(cudaFree(d_pap));
        CHECK_CUDA(cudaFree(d_alpha));
        CHECK_CUDA(cudaFree(d_beta));
        CHECK_CUDA(cudaFree(d_rr));
        CHECK_CUDA(cudaFree(d_bb));
    }
}

int main() {
    CHECK_CUDA(cudaFree(0)); // initialize primary CUDA context
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);

    PcgKernels kernels = PcgKernels::compile(prop.major, prop.minor);

    cublasHandle_t cublas;
    cusparseHandle_t cusparse;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSPARSE(cusparseCreate(&cusparse));

    run_suite<float>(cublas, cusparse, kernels);
    run_suite<double>(cublas, cusparse, kernels);

    CHECK_CUSPARSE(cusparseDestroy(cusparse));
    CHECK_CUBLAS(cublasDestroy(cublas));
    return 0;
}
