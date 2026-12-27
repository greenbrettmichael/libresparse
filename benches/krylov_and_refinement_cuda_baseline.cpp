// Native NVIDIA cuSPARSE + cuBLAS + cuSOLVER reference benchmark matching
// benches/krylov_and_refinement.rs on identical workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
//     benches/krylov_and_refinement_cuda_baseline.cpp -lcudart -lcublas -lcusparse -lcusolver \
//     -o target/krylov_and_refinement_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/krylov_and_refinement_cuda_baseline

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

template <typename T>
static void build_poisson_2d(int g, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0)); }
            ci.push_back(u); vals.push_back(T(4.0 + shift));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_conv_diff_2d(int g, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear(); ci.clear(); vals.clear();
    rp.reserve(n + 1); ci.reserve(5 * n); vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(T(-1.0 - 0.2)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(T(-1.0 - 0.35)); }
            ci.push_back(u); vals.push_back(T(4.0 + shift));
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(T(-1.0 + 0.35)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(T(-1.0 + 0.2)); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T> constexpr cudaDataType cuda_dtype();
template <> constexpr cudaDataType cuda_dtype<double>() { return CUDA_R_64F; }
template <> constexpr cudaDataType cuda_dtype<float>() { return CUDA_R_32F; }

template <typename T>
static cublasStatus_t gemm_strided_batched_call(
    cublasHandle_t h, int n, const T* a, const T* b, T* c, int batch);
template <>
cublasStatus_t gemm_strided_batched_call<double>(
    cublasHandle_t h, int n, const double* a, const double* b, double* c, int batch) {
    double one = 1.0, zero = 0.0;
    return cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
        a, n, (long long)(n * n), b, n, (long long)(n * n), &zero, c, n, (long long)(n * n), batch);
}
template <>
cublasStatus_t gemm_strided_batched_call<float>(
    cublasHandle_t h, int n, const float* a, const float* b, float* c, int batch) {
    float one = 1.0f, zero = 0.0f;
    return cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
        a, n, (long long)(n * n), b, n, (long long)(n * n), &zero, c, n, (long long)(n * n), batch);
}

template <typename T>
static cusolverStatus_t potrf_batched_call(
    cusolverDnHandle_t h, int n, T** a_ptrs, int* d_info, int batch);
template <>
cusolverStatus_t potrf_batched_call<double>(
    cusolverDnHandle_t h, int n, double** a_ptrs, int* d_info, int batch) {
    return cusolverDnDpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, a_ptrs, n, d_info, batch);
}
template <>
cusolverStatus_t potrf_batched_call<float>(
    cusolverDnHandle_t h, int n, float** a_ptrs, int* d_info, int batch) {
    return cusolverDnSpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, a_ptrs, n, d_info, batch);
}

template <typename T>
static cublasStatus_t trsm_batched_call(
    cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
    const T* const* a_ptrs, T* const* b_ptrs, int batch);
template <>
cublasStatus_t trsm_batched_call<double>(
    cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
    const double* const* a_ptrs, double* const* b_ptrs, int batch) {
    double one = 1.0;
    return cublasDtrsmBatched(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, trans,
        CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a_ptrs, n, b_ptrs, n, batch);
}
template <>
cublasStatus_t trsm_batched_call<float>(
    cublasHandle_t h, cublasOperation_t trans, int n, int nrhs,
    const float* const* a_ptrs, float* const* b_ptrs, int batch) {
    float one = 1.0f;
    return cublasStrsmBatched(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, trans,
        CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, a_ptrs, n, b_ptrs, n, batch);
}

// csric02 & csrilu02 wrappers
template <typename T>
static cusparseStatus_t csric02_bufsize(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, T* val, const int* rp, const int* ci, csric02Info_t info, int* sz);
template <>
cusparseStatus_t csric02_bufsize<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, double* val, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseDcsric02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
template <>
cusparseStatus_t csric02_bufsize<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, float* val, const int* rp, const int* ci, csric02Info_t info, int* sz) {
    return cusparseScsric02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}

template <typename T>
static cusparseStatus_t csric02_analysis(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const T* val, const int* rp, const int* ci, csric02Info_t info, void* buf);
template <>
cusparseStatus_t csric02_analysis<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const double* val, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseDcsric02_analysis(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
template <>
cusparseStatus_t csric02_analysis<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const float* val, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseScsric02_analysis(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

template <typename T>
static cusparseStatus_t csric02_factor(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, T* val, const int* rp, const int* ci, csric02Info_t info, void* buf);
template <>
cusparseStatus_t csric02_factor<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, double* val, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseDcsric02(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
template <>
cusparseStatus_t csric02_factor<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, float* val, const int* rp, const int* ci, csric02Info_t info, void* buf) {
    return cusparseScsric02(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

template <typename T>
static cusparseStatus_t csrilu02_bufsize(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, T* val, const int* rp, const int* ci, csrilu02Info_t info, int* sz);
template <>
cusparseStatus_t csrilu02_bufsize<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, double* val, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseDcsrilu02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}
template <>
cusparseStatus_t csrilu02_bufsize<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, float* val, const int* rp, const int* ci, csrilu02Info_t info, int* sz) {
    return cusparseScsrilu02_bufferSize(h, n, nnz, d, val, rp, ci, info, sz);
}

template <typename T>
static cusparseStatus_t csrilu02_analysis(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const T* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf);
template <>
cusparseStatus_t csrilu02_analysis<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const double* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseDcsrilu02_analysis(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
template <>
cusparseStatus_t csrilu02_analysis<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, const float* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseScsrilu02_analysis(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

template <typename T>
static cusparseStatus_t csrilu02_factor(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, T* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf);
template <>
cusparseStatus_t csrilu02_factor<double>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, double* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseDcsrilu02(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}
template <>
cusparseStatus_t csrilu02_factor<float>(cusparseHandle_t h, int n, int nnz,
    cusparseMatDescr_t d, float* val, const int* rp, const int* ci, csrilu02Info_t info, void* buf) {
    return cusparseScsrilu02(h, n, nnz, d, val, rp, ci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
}

// cuBLAS BLAS-1 helpers for native IC0-PCG & ILU0-BiCGSTAB
template <typename T>
static cublasStatus_t cublas_dot(cublasHandle_t h, int n, const T* x, const T* y, T* res);
template <>
cublasStatus_t cublas_dot<double>(cublasHandle_t h, int n, const double* x, const double* y, double* res) {
    return cublasDdot(h, n, x, 1, y, 1, res);
}
template <>
cublasStatus_t cublas_dot<float>(cublasHandle_t h, int n, const float* x, const float* y, float* res) {
    return cublasSdot(h, n, x, 1, y, 1, res);
}

template <typename T>
static cublasStatus_t cublas_axpy(cublasHandle_t h, int n, T alpha, const T* x, T* y);
template <>
cublasStatus_t cublas_axpy<double>(cublasHandle_t h, int n, double alpha, const double* x, double* y) {
    return cublasDaxpy(h, n, &alpha, x, 1, y, 1);
}
template <>
cublasStatus_t cublas_axpy<float>(cublasHandle_t h, int n, float alpha, const float* x, float* y) {
    return cublasSaxpy(h, n, &alpha, x, 1, y, 1);
}

template <typename T>
static cublasStatus_t cublas_scal(cublasHandle_t h, int n, T alpha, T* x);
template <>
cublasStatus_t cublas_scal<double>(cublasHandle_t h, int n, double alpha, double* x) {
    return cublasDscal(h, n, &alpha, x, 1);
}
template <>
cublasStatus_t cublas_scal<float>(cublasHandle_t h, int n, float alpha, float* x) {
    return cublasSscal(h, n, &alpha, x, 1);
}

template <typename T>
static void run_suite(const char* name, cublasHandle_t blas, cusparseHandle_t sp, cusolverDnHandle_t sol) {
    printf("\n=== Native NVIDIA cuBLAS + cuSPARSE + cuSOLVER (%s) ===\n", name);

    // ---- 1. CSR Transpose (cusparseCsr2cscEx2) ----
    printf("\n--- 1. Native cuSPARSE CSR Transpose (cusparseCsr2cscEx2) ---\n");
    for (int g : {100, 200, 500}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_poisson_2d<T>(g, 0.1, rp, ci, vals);
        int nnz = (int)ci.size();

        int *d_rp, *d_ci, *d_trp, *d_tci;
        T *d_vals, *d_tvals;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_trp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_tvals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        size_t buf_sz = 0;
        CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(
            sp, n, n, nnz, d_vals, d_rp, d_ci, d_tvals, d_trp, d_tci,
            cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
            CUSPARSE_CSR2CSC_ALG1, &buf_sz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, buf_sz ? buf_sz : 16));

        for (int w = 0; w < 2; ++w) {
            CHECK_CUSPARSE(cusparseCsr2cscEx2(
                sp, n, n, nnz, d_vals, d_rp, d_ci, d_tvals, d_trp, d_tci,
                cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
                CUSPARSE_CSR2CSC_ALG1, d_buf));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int inner = (g >= 500) ? 3 : 10;
        std::vector<double> samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUSPARSE(cusparseCsr2cscEx2(
                    sp, n, n, nnz, d_vals, d_rp, d_ci, d_tvals, d_trp, d_tci,
                    cuda_dtype<T>(), CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
                    CUSPARSE_CSR2CSC_ALG1, d_buf));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        printf("  %3dx%-3d (n=%6d, nnz=%7d)  full=%7.3f ms\n", g, g, n, nnz, median(samples) * 1e3);

        cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
        cudaFree(d_trp); cudaFree(d_tci); cudaFree(d_tvals);
    }

    // ---- 2. CSR x Dense SpMM (cusparseSpMM) ----
    printf("\n--- 2. Native cuSPARSE SpMM (2D Poisson, col-major B & C) ---\n");
    for (int g : {100, 200}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_poisson_2d<T>(g, 0.1, rp, ci, vals);
        int nnz = (int)ci.size();

        int *d_rp, *d_ci;
        T *d_vals;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));

        for (int ncols : {8, 32, 64}) {
            std::vector<T> b_h(n * ncols);
            for (int i = 0; i < n * ncols; ++i) b_h[i] = T(det_val(i + 17));
            T *d_b, *d_c;
            CHECK_CUDA(cudaMalloc(&d_b, n * ncols * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_c, n * ncols * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), n * ncols * sizeof(T), cudaMemcpyHostToDevice));

            cusparseDnMatDescr_t matB, matC;
            CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, ncols, n, d_b, cuda_dtype<T>(), CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, ncols, n, d_c, cuda_dtype<T>(), CUSPARSE_ORDER_COL));

            T alpha = T(1.0), beta = T(0.0);
            size_t buf_sz = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(
                sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &buf_sz));
            void* d_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_buf, buf_sz ? buf_sz : 16));

            for (int w = 0; w < 3; ++w) {
                CHECK_CUSPARSE(cusparseSpMM(
                    sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            int inner = (g >= 200 && ncols >= 32) ? 10 : 20;
            std::vector<double> samples;
            for (int s = 0; s < 5; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < inner; ++r) {
                    CHECK_CUSPARSE(cusparseSpMM(
                        sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, matA, matB, &beta, matC, cuda_dtype<T>(), CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
            }
            double med = median(samples);
            double gf = (2.0 * double(nnz) * double(ncols) / med) / 1e9;
            printf("  %3dx%-3d (n=%5d, nnz=%6d) x %-2d  median=%7.3f ms  (%6.1f GFLOP/s)\n",
                g, g, n, nnz, ncols, med * 1e3, gf);

            cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
            cudaFree(d_buf); cudaFree(d_b); cudaFree(d_c);
        }
        cusparseDestroySpMat(matA);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
    }

    // ---- 3. Strided-Batched GEMM (cublasGemmStridedBatched) ----
    printf("\n--- 3. Native cuBLAS Strided-Batched GEMM ---\n");
    std::pair<int, int> gemm_cases[] = {{4096, 6}, {4096, 9}, {4096, 16}, {512, 32}};
    for (auto [batch, n] : gemm_cases) {
        size_t total = (size_t)batch * n * n;
        std::vector<T> a_h(total), b_h(total);
        for (size_t i = 0; i < total; ++i) {
            a_h[i] = T(det_val(101 + i));
            b_h[i] = T(det_val(202 + i));
        }
        T *d_a, *d_b, *d_c;
        CHECK_CUDA(cudaMalloc(&d_a, total * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, total * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_c, total * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_a, a_h.data(), total * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), total * sizeof(T), cudaMemcpyHostToDevice));

        for (int w = 0; w < 3; ++w) {
            CHECK_CUBLAS(gemm_strided_batched_call<T>(blas, n, d_a, d_b, d_c, batch));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int inner = 20;
        std::vector<double> samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUBLAS(gemm_strided_batched_call<T>(blas, n, d_a, d_b, d_c, batch));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        double med = median(samples);
        double gf = (2.0 * double(batch) * double(n) * n * n / med) / 1e9;
        printf("  batch=%-4d %2dx%-2d  median=%7.1f us  (%6.1f GFLOP/s)\n", batch, n, n, med * 1e6, gf);

        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }

    // ---- 4. Batched Cholesky (cusolverDnPotrfBatched + cublasTrsmBatched x2) ----
    printf("\n--- 4. Native cuSOLVER potrfBatched + cuBLAS trsmBatched x2 ---\n");
    for (auto [batch, n] : gemm_cases) {
        size_t stride = (size_t)n * n;
        size_t total = (size_t)batch * stride;
        std::vector<T> a_h(total), b_h(total);
        for (int b = 0; b < batch; ++b) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    double v = (i == j) ? (double(n) + 2.0 + 0.01 * double(b % 17))
                        : 0.08 * det_val((uint64_t)(b * 257 + std::min(i, j) * 31 + std::max(i, j)));
                    a_h[b * stride + i + j * n] = T(v);
                    b_h[b * stride + i + j * n] = T(det_val(303 + b * stride + i + j * n));
                }
            }
        }
        T *d_asrc, *d_a, *d_bsrc, *d_b;
        CHECK_CUDA(cudaMalloc(&d_asrc, total * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_a, total * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_bsrc, total * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, total * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_asrc, a_h.data(), total * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bsrc, b_h.data(), total * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T*> a_ptrs_h(batch), b_ptrs_h(batch);
        for (int b = 0; b < batch; ++b) {
            a_ptrs_h[b] = d_a + b * stride;
            b_ptrs_h[b] = d_b + b * stride;
        }
        T **d_a_ptrs, **d_b_ptrs;
        int *d_info;
        CHECK_CUDA(cudaMalloc(&d_a_ptrs, batch * sizeof(T*)));
        CHECK_CUDA(cudaMalloc(&d_b_ptrs, batch * sizeof(T*)));
        CHECK_CUDA(cudaMalloc(&d_info, batch * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_a_ptrs, a_ptrs_h.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b_ptrs, b_ptrs_h.data(), batch * sizeof(T*), cudaMemcpyHostToDevice));

        for (int w = 0; w < 3; ++w) {
            CHECK_CUDA(cudaMemcpy(d_a, d_asrc, total * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSOLVER(potrf_batched_call<T>(sol, n, d_a_ptrs, d_info, batch));
            CHECK_CUDA(cudaMemcpy(d_b, d_bsrc, total * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUBLAS(trsm_batched_call<T>(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUBLAS(trsm_batched_call<T>(blas, CUBLAS_OP_T, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> fac_samples, slv_samples;
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaMemcpy(d_a, d_asrc, total * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUSOLVER(potrf_batched_call<T>(sol, n, d_a_ptrs, d_info, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            fac_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        for (int s = 0; s < 5; ++s) {
            CHECK_CUDA(cudaMemcpy(d_b, d_bsrc, total * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CUBLAS(trsm_batched_call<T>(blas, CUBLAS_OP_N, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUBLAS(trsm_batched_call<T>(blas, CUBLAS_OP_T, n, n, (const T* const*)d_a_ptrs, d_b_ptrs, batch));
            CHECK_CUDA(cudaDeviceSynchronize());
            slv_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        double fmed = median(fac_samples), smed = median(slv_samples);
        printf("  batch=%-4d %2dx%-2d  potrf=%7.1f us (%5.1f GF/s)  potrs(nrhs=%-2d)=%7.1f us (%5.1f GF/s)\n",
            batch, n, n,
            fmed * 1e6, (double(batch) * n * n * n / 3.0 / fmed) / 1e9,
            n, smed * 1e6, (2.0 * double(batch) * n * n * n / smed) / 1e9);

        cudaFree(d_asrc); cudaFree(d_a); cudaFree(d_bsrc); cudaFree(d_b);
        cudaFree(d_a_ptrs); cudaFree(d_b_ptrs); cudaFree(d_info);
    }

    // ---- 5. Native cuSPARSE IC(0) + SpSV Apply + IC(0)-PCG ----
    printf("\n--- 5. Native cuSPARSE IC(0) + IC(0)-PCG (2D Poisson, shift=0.01) ---\n");
    for (int g : {100, 200}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_poisson_2d<T>(g, 0.01, rp, ci, vals);
        int nnz = (int)ci.size();

        int *d_rp, *d_ci;
        T *d_vals, *d_ic_vals, *d_b, *d_x, *d_r, *d_z, *d_p, *d_ap, *d_tmp;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ic_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_r, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_p, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_ap, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> b_h(n);
        for (int i = 0; i < n; ++i) b_h[i] = T(1.0 + 0.1 * double(i % 7));
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        // Legacy mat descr for csric02
        cusparseMatDescr_t desc_m;
        CHECK_CUSPARSE(cusparseCreateMatDescr(&desc_m));
        CHECK_CUSPARSE(cusparseSetMatType(desc_m, CUSPARSE_MATRIX_TYPE_GENERAL));
        CHECK_CUSPARSE(cusparseSetMatIndexBase(desc_m, CUSPARSE_INDEX_BASE_ZERO));
        csric02Info_t ic_info;
        CHECK_CUSPARSE(cusparseCreateCsric02Info(&ic_info));
        int ic_buf_sz = 0;
        CHECK_CUSPARSE(csric02_bufsize<T>(sp, n, nnz, desc_m, d_ic_vals, d_rp, d_ci, ic_info, &ic_buf_sz));
        void* d_ic_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ic_buf, ic_buf_sz ? ic_buf_sz : 16));
        CHECK_CUDA(cudaMemcpy(d_ic_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(csric02_analysis<T>(sp, n, nnz, desc_m, d_ic_vals, d_rp, d_ci, ic_info, d_ic_buf));

        // Warmup + time IC(0) refactorize (copy + csric02)
        for (int w = 0; w < 3; ++w) {
            CHECK_CUDA(cudaMemcpy(d_ic_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSPARSE(csric02_factor<T>(sp, n, nnz, desc_m, d_ic_vals, d_rp, d_ci, ic_info, d_ic_buf));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        int inner = (g >= 200) ? 5 : 10;
        std::vector<double> fac_samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUDA(cudaMemcpy(d_ic_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUSPARSE(csric02_factor<T>(sp, n, nnz, desc_m, d_ic_vals, d_rp, d_ci, ic_info, d_ic_buf));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            fac_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        double fac_ms = median(fac_samples) * 1e3;

        // SpMV + SpSV(L) + SpSV(L^T) descriptors
        cusparseSpMatDescr_t matA, matL;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_ic_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseFillMode_t lower = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t nonunit = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &lower, sizeof(lower)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &nonunit, sizeof(nonunit)));

        cusparseDnVecDescr_t v_b, v_r, v_z, v_p, v_ap, v_tmp;
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_b, n, d_b, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_r, n, d_r, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_z, n, d_z, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_p, n, d_p, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_ap, n, d_ap, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_tmp, n, d_tmp, cuda_dtype<T>()));

        T one = T(1.0), zero = T(0.0);
        size_t mv_sz = 0, sv1_sz = 0, sv2_sz = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, v_p, &zero, v_ap,
            cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, &mv_sz));
        cusparseSpSVDescr_t svL, svLT;
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svL));
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svLT));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, &sv1_sz));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT, &sv2_sz));
        void *d_mv_buf, *d_sv1_buf, *d_sv2_buf;
        CHECK_CUDA(cudaMalloc(&d_mv_buf, mv_sz ? mv_sz : 16));
        CHECK_CUDA(cudaMalloc(&d_sv1_buf, sv1_sz ? sv1_sz : 16));
        CHECK_CUDA(cudaMalloc(&d_sv2_buf, sv2_sz ? sv2_sz : 16));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, d_sv1_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT, d_sv2_buf));

        // Time IC(0) apply
        CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
        for (int w = 0; w < 3; ++w) {
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> app_samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            app_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        double app_ms = median(app_samples) * 1e3;

        // Native IC(0)-PCG loop
        double rtol = (sizeof(T) == 8) ? 1e-6 : 1e-4;
        auto run_pcg = [&]() -> int {
            CHECK_CUDA(cudaMemset(d_x, 0, n * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_r, d_b, n * sizeof(T), cudaMemcpyDeviceToDevice));
            T bnrm2 = T(0);
            CHECK_CUBLAS(cublas_dot<T>(blas, n, d_b, d_b, &bnrm2));
            double target = rtol * rtol * double(bnrm2);

            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT));
            CHECK_CUDA(cudaMemcpy(d_p, d_z, n * sizeof(T), cudaMemcpyDeviceToDevice));
            T rz = T(0);
            CHECK_CUBLAS(cublas_dot<T>(blas, n, d_r, d_z, &rz));
            int it = 0;
            for (; it < 1000; ++it) {
                CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, v_p, &zero, v_ap,
                    cuda_dtype<T>(), CUSPARSE_SPMV_ALG_DEFAULT, d_mv_buf));
                T pap = T(0);
                CHECK_CUBLAS(cublas_dot<T>(blas, n, d_p, d_ap, &pap));
                T alpha = rz / pap;
                CHECK_CUBLAS(cublas_axpy<T>(blas, n, alpha, d_p, d_x));
                CHECK_CUBLAS(cublas_axpy<T>(blas, n, -alpha, d_ap, d_r));
                T rnrm2 = T(0);
                CHECK_CUBLAS(cublas_dot<T>(blas, n, d_r, d_r, &rnrm2));
                if (double(rnrm2) <= target) { ++it; break; }
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_r, v_tmp,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_TRANSPOSE, &one, matL, v_tmp, v_z,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svLT));
                T rz_new = T(0);
                CHECK_CUBLAS(cublas_dot<T>(blas, n, d_r, d_z, &rz_new));
                T beta = rz_new / rz;
                CHECK_CUBLAS(cublas_scal<T>(blas, n, beta, d_p));
                CHECK_CUBLAS(cublas_axpy<T>(blas, n, one, d_z, d_p));
                rz = rz_new;
            }
            return it;
        };
        int iters = run_pcg();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> pcg_samples;
        for (int s = 0; s < 3; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            iters = run_pcg();
            CHECK_CUDA(cudaDeviceSynchronize());
            pcg_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        double pcg_ms = median(pcg_samples) * 1e3;
        printf("  %3dx%-3d (n=%5d)  ic0_fac=%6.3f ms  ic0_apply=%6.3f ms  IC0-PCG=%7.2f ms (%3d iters, %5.1f us/it)\n",
            g, g, n, fac_ms, app_ms, pcg_ms, iters, (pcg_ms * 1e3) / std::max(iters, 1));

        cusparseSpSV_destroyDescr(svL); cusparseSpSV_destroyDescr(svLT);
        cusparseDestroyDnVec(v_b); cusparseDestroyDnVec(v_r); cusparseDestroyDnVec(v_z);
        cusparseDestroyDnVec(v_p); cusparseDestroyDnVec(v_ap); cusparseDestroyDnVec(v_tmp);
        cusparseDestroySpMat(matA); cusparseDestroySpMat(matL);
        cusparseDestroyCsric02Info(ic_info); cusparseDestroyMatDescr(desc_m);
        cudaFree(d_ic_buf); cudaFree(d_mv_buf); cudaFree(d_sv1_buf); cudaFree(d_sv2_buf);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_ic_vals);
        cudaFree(d_b); cudaFree(d_x); cudaFree(d_r); cudaFree(d_z);
        cudaFree(d_p); cudaFree(d_ap); cudaFree(d_tmp);
    }

    // ---- 6. Native cuSPARSE ILU(0) + SpSV Apply ----
    printf("\n--- 6. Native cuSPARSE ILU(0) + SpSV Apply (2D Convection-Diffusion) ---\n");
    for (int g : {100, 200}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_conv_diff_2d<T>(g, 0.01, rp, ci, vals);
        int nnz = (int)ci.size();

        int *d_rp, *d_ci;
        T *d_vals, *d_lu_vals, *d_b, *d_z, *d_tmp;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_lu_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_tmp, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> b_h(n);
        for (int i = 0; i < n; ++i) b_h[i] = T(1.0 + 0.1 * double(i % 7));
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cusparseMatDescr_t desc_m;
        CHECK_CUSPARSE(cusparseCreateMatDescr(&desc_m));
        CHECK_CUSPARSE(cusparseSetMatType(desc_m, CUSPARSE_MATRIX_TYPE_GENERAL));
        CHECK_CUSPARSE(cusparseSetMatIndexBase(desc_m, CUSPARSE_INDEX_BASE_ZERO));
        csrilu02Info_t ilu_info;
        CHECK_CUSPARSE(cusparseCreateCsrilu02Info(&ilu_info));
        int ilu_buf_sz = 0;
        CHECK_CUSPARSE(csrilu02_bufsize<T>(sp, n, nnz, desc_m, d_lu_vals, d_rp, d_ci, ilu_info, &ilu_buf_sz));
        void* d_ilu_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ilu_buf, ilu_buf_sz ? ilu_buf_sz : 16));
        CHECK_CUDA(cudaMemcpy(d_lu_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
        CHECK_CUSPARSE(csrilu02_analysis<T>(sp, n, nnz, desc_m, d_lu_vals, d_rp, d_ci, ilu_info, d_ilu_buf));

        for (int w = 0; w < 3; ++w) {
            CHECK_CUDA(cudaMemcpy(d_lu_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
            CHECK_CUSPARSE(csrilu02_factor<T>(sp, n, nnz, desc_m, d_lu_vals, d_rp, d_ci, ilu_info, d_ilu_buf));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        int inner = (g >= 200) ? 5 : 10;
        std::vector<double> fac_samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUDA(cudaMemcpy(d_lu_vals, d_vals, nnz * sizeof(T), cudaMemcpyDeviceToDevice));
                CHECK_CUSPARSE(csrilu02_factor<T>(sp, n, nnz, desc_m, d_lu_vals, d_rp, d_ci, ilu_info, d_ilu_buf));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            fac_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        double fac_ms = median(fac_samples) * 1e3;

        cusparseSpMatDescr_t matL, matU;
        CHECK_CUSPARSE(cusparseCreateCsr(&matL, n, n, nnz, d_rp, d_ci, d_lu_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateCsr(&matU, n, n, nnz, d_rp, d_ci, d_lu_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseFillMode_t lower = CUSPARSE_FILL_MODE_LOWER, upper = CUSPARSE_FILL_MODE_UPPER;
        cusparseDiagType_t unit = CUSPARSE_DIAG_TYPE_UNIT, nonunit = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &lower, sizeof(lower)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &unit, sizeof(unit)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_FILL_MODE, &upper, sizeof(upper)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matU, CUSPARSE_SPMAT_DIAG_TYPE, &nonunit, sizeof(nonunit)));

        cusparseDnVecDescr_t v_b, v_tmp, v_z;
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_b, n, d_b, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_tmp, n, d_tmp, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&v_z, n, d_z, cuda_dtype<T>()));
        T one = T(1.0);
        cusparseSpSVDescr_t svL, svU;
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svL));
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&svU));
        size_t sv1_sz = 0, sv2_sz = 0;
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_b, v_tmp,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, &sv1_sz));
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, v_tmp, v_z,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svU, &sv2_sz));
        void *d_sv1_buf, *d_sv2_buf;
        CHECK_CUDA(cudaMalloc(&d_sv1_buf, sv1_sz ? sv1_sz : 16));
        CHECK_CUDA(cudaMalloc(&d_sv2_buf, sv2_sz ? sv2_sz : 16));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_b, v_tmp,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL, d_sv1_buf));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, v_tmp, v_z,
            cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svU, d_sv2_buf));

        for (int w = 0; w < 3; ++w) {
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_b, v_tmp,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, v_tmp, v_z,
                cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svU));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> app_samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL, v_b, v_tmp,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svL));
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matU, v_tmp, v_z,
                    cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, svU));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            app_samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
        }
        double app_ms = median(app_samples) * 1e3;
        printf("  %3dx%-3d (n=%5d)  ilu0_fac=%6.3f ms  ilu0_apply=%6.3f ms\n", g, g, n, fac_ms, app_ms);

        cusparseSpSV_destroyDescr(svL); cusparseSpSV_destroyDescr(svU);
        cusparseDestroyDnVec(v_b); cusparseDestroyDnVec(v_tmp); cusparseDestroyDnVec(v_z);
        cusparseDestroySpMat(matL); cusparseDestroySpMat(matU);
        cusparseDestroyCsrilu02Info(ilu_info); cusparseDestroyMatDescr(desc_m);
        cudaFree(d_ilu_buf); cudaFree(d_sv1_buf); cudaFree(d_sv2_buf);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_lu_vals);
        cudaFree(d_b); cudaFree(d_z); cudaFree(d_tmp);
    }
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cublasHandle_t blas;
    cusparseHandle_t sp;
    cusolverDnHandle_t sol;
    CHECK_CUBLAS(cublasCreate(&blas));
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverDnCreate(&sol));

    run_suite<double>("f64", blas, sp, sol);
    run_suite<float>("f32", blas, sp, sol);

    cusolverDnDestroy(sol);
    cusparseDestroy(sp);
    cublasDestroy(blas);
    return 0;
}
