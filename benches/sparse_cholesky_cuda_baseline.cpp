// Native NVIDIA cuSPARSE (SpSV) + cuSOLVER Sparse (AMD + GPU csrchol) reference benchmark
// matching benches/sparse_cholesky.rs on identical 2D 5-point Poisson workloads.
//
// Build & run:
//   g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
//     benches/sparse_cholesky_cuda_baseline.cpp -lcudart -lcusparse -lcusolver \
//     -o target/sparse_cholesky_cuda_baseline
//   LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
//     ./target/sparse_cholesky_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverSp.h>
#include <cusolverSp_LOWLEVEL_PREVIEW.h>
#include <cusparse.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CHECK_CUSPARSE(x) do { cusparseStatus_t e = (x); if (e != CUSPARSE_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSPARSE err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)
#define CHECK_CUSOLVER(x) do { cusolverStatus_t e = (x); if (e != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %d\n", (int)e, __LINE__); exit(1); } } while (0)

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

template <typename T>
static void build_poisson_2d_csr(int g, double shift, std::vector<int>& rp, std::vector<int>& ci, std::vector<T>& vals) {
    int n = g * g;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(n + 1);
    ci.reserve(5 * n);
    vals.reserve(5 * n);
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

template <typename T> constexpr cudaDataType cuda_dtype();
template <> constexpr cudaDataType cuda_dtype<double>() { return CUDA_R_64F; }
template <> constexpr cudaDataType cuda_dtype<float>() { return CUDA_R_32F; }

template <typename T>
static cusolverStatus_t csrchol_buffer_info(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const T* val, const int* rp, const int* ci, csrcholInfo_t info,
    size_t* internal_bytes, size_t* work_bytes);

template <>
cusolverStatus_t csrchol_buffer_info<double>(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const double* val, const int* rp, const int* ci, csrcholInfo_t info,
    size_t* internal_bytes, size_t* work_bytes) {
    return cusolverSpDcsrcholBufferInfo(h, n, nnz, d, val, rp, ci, info, internal_bytes, work_bytes);
}

template <>
cusolverStatus_t csrchol_buffer_info<float>(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const float* val, const int* rp, const int* ci, csrcholInfo_t info,
    size_t* internal_bytes, size_t* work_bytes) {
    return cusolverSpScsrcholBufferInfo(h, n, nnz, d, val, rp, ci, info, internal_bytes, work_bytes);
}

template <typename T>
static cusolverStatus_t csrchol_factor(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const T* val, const int* rp, const int* ci, csrcholInfo_t info, void* buf);

template <>
cusolverStatus_t csrchol_factor<double>(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const double* val, const int* rp, const int* ci, csrcholInfo_t info, void* buf) {
    return cusolverSpDcsrcholFactor(h, n, nnz, d, val, rp, ci, info, buf);
}

template <>
cusolverStatus_t csrchol_factor<float>(
    cusolverSpHandle_t h, int n, int nnz, cusparseMatDescr_t d,
    const float* val, const int* rp, const int* ci, csrcholInfo_t info, void* buf) {
    return cusolverSpScsrcholFactor(h, n, nnz, d, val, rp, ci, info, buf);
}

template <typename T>
static cusolverStatus_t csrchol_solve(
    cusolverSpHandle_t h, int n, const T* b, T* x, csrcholInfo_t info, void* buf);

template <>
cusolverStatus_t csrchol_solve<double>(
    cusolverSpHandle_t h, int n, const double* b, double* x, csrcholInfo_t info, void* buf) {
    return cusolverSpDcsrcholSolve(h, n, b, x, info, buf);
}

template <>
cusolverStatus_t csrchol_solve<float>(
    cusolverSpHandle_t h, int n, const float* b, float* x, csrcholInfo_t info, void* buf) {
    return cusolverSpScsrcholSolve(h, n, b, x, info, buf);
}

template <typename T>
static void run_suite(const char* name, cusparseHandle_t sp, cusolverSpHandle_t sol) {
    printf("\n=== Native NVIDIA cuSPARSE + cuSOLVER Sparse (%s) ===\n", name);

    // ---- 1. cuSPARSE SpSV (Lower, NonUnit, 2D Poisson) ----
    printf("\n--- cuSPARSE SpSV (Lower, NonUnit, 2D Poisson) ---\n");
    for (int g : {50, 100, 200}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_poisson_2d_csr<T>(g, 0.5, rp, ci, vals);
        int nnz = (int)ci.size();

        std::vector<T> b_h(n);
        for (int i = 0; i < n; ++i) b_h[i] = T((i % 13) + 1);

        int *d_rp, *d_ci;
        T *d_vals, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA;
        cusparseDnVecDescr_t vecB, vecX;
        cusparseSpSVDescr_t spsv;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cuda_dtype<T>()));
        cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecB, n, d_b, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, n, d_x, cuda_dtype<T>()));
        CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsv));

        T alpha = T(1.0);
        size_t buf_sz = 0;
        CHECK_CUSPARSE(cusparseSpSV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, vecB, vecX, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsv, &buf_sz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, buf_sz ? buf_sz : 1));
        CHECK_CUSPARSE(cusparseSpSV_analysis(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, vecB, vecX, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsv, d_buf));

        for (int w = 0; w < 5; ++w) {
            CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, vecB, vecX, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsv));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int inner = (g >= 200) ? 5 : 15;
        std::vector<double> samples;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner; ++r) {
                CHECK_CUSPARSE(cusparseSpSV_solve(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, vecB, vecX, cuda_dtype<T>(), CUSPARSE_SPSV_ALG_DEFAULT, spsv));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            samples.push_back(dt / inner);
        }
        double med = median(samples);
        printf("cusparseSpSV %3dx%-3d (n=%6d)  median=%8.3f ms\n", g, g, n, med * 1e3);

        cusparseSpSV_destroyDescr(spsv);
        cusparseDestroyDnVec(vecB);
        cusparseDestroyDnVec(vecX);
        cusparseDestroySpMat(matA);
        cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_b); cudaFree(d_x);
    }

    // ---- 2. cuSOLVER Sparse GPU Cholesky (AMD + csrcholFactor + csrcholSolve) ----
    printf("\n--- cuSOLVER Sparse GPU Cholesky (AMD + csrcholFactor/Solve, 2D Poisson) ---\n");
    cusparseMatDescr_t descr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descr));
    CHECK_CUSPARSE(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));

    for (int g : {32, 64, 100, 150}) {
        int n = g * g;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_poisson_2d_csr<T>(g, 0.1, rp, ci, vals);
        int nnz = (int)ci.size();

        // AMD reordering on host + permute A -> B = P A P^T
        auto t_sym0 = std::chrono::steady_clock::now();
        std::vector<int> perm(n);
        CHECK_CUSOLVER(cusolverSpXcsrsymamdHost(sol, n, nnz, descr, rp.data(), ci.data(), perm.data()));
        size_t perm_buf_sz = 0;
        CHECK_CUSOLVER(cusolverSpXcsrperm_bufferSizeHost(sol, n, n, nnz, descr, rp.data(), ci.data(),
            perm.data(), perm.data(), &perm_buf_sz));
        std::vector<char> perm_buf(perm_buf_sz ? perm_buf_sz : 1);
        std::vector<int> rp_b = rp, ci_b = ci, map_b(nnz);
        for (int i = 0; i < nnz; ++i) map_b[i] = i;
        CHECK_CUSOLVER(cusolverSpXcsrpermHost(sol, n, n, nnz, descr, rp_b.data(), ci_b.data(),
            perm.data(), perm.data(), map_b.data(), perm_buf.data()));
        std::vector<T> vals_b(nnz);
        for (int i = 0; i < nnz; ++i) vals_b[i] = vals[map_b[i]];

        int *d_rp, *d_ci;
        T *d_vals, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp_b.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci_b.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals_b.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<T> b_h(n);
        for (int i = 0; i < n; ++i) b_h[i] = T((i % 17) * 0.1 + 1.0);
        CHECK_CUDA(cudaMemcpy(d_b, b_h.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        csrcholInfo_t info;
        CHECK_CUSOLVER(cusolverSpCreateCsrcholInfo(&info));
        CHECK_CUSOLVER(cusolverSpXcsrcholAnalysis(sol, n, nnz, descr, d_rp, d_ci, info));
        CHECK_CUDA(cudaDeviceSynchronize());
        double sym_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sym0).count() * 1e3;

        size_t internal_bytes = 0, work_bytes = 0;
        CHECK_CUSOLVER(csrchol_buffer_info<T>(sol, n, nnz, descr, d_vals, d_rp, d_ci, info, &internal_bytes, &work_bytes));
        void* d_work = nullptr;
        CHECK_CUDA(cudaMalloc(&d_work, work_bytes ? work_bytes : 1));

        for (int w = 0; w < 2; ++w) {
            CHECK_CUSOLVER(csrchol_factor<T>(sol, n, nnz, descr, d_vals, d_rp, d_ci, info, d_work));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int inner_fac = (g >= 150) ? 3 : (g >= 100 ? 5 : 10);
        std::vector<double> fac_s;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner_fac; ++r) {
                CHECK_CUSOLVER(csrchol_factor<T>(sol, n, nnz, descr, d_vals, d_rp, d_ci, info, d_work));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            fac_s.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner_fac);
        }

        for (int w = 0; w < 3; ++w) {
            CHECK_CUSOLVER(csrchol_solve<T>(sol, n, d_b, d_x, info, d_work));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int inner_slv = (g >= 150) ? 5 : 15;
        std::vector<double> slv_s;
        for (int s = 0; s < 5; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < inner_slv; ++r) {
                CHECK_CUSOLVER(csrchol_solve<T>(sol, n, d_b, d_x, info, d_work));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            slv_s.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner_slv);
        }

        printf("%3dx%-3d (n=%5d)  sym=%6.2fms  fac=%7.3fms  solve1=%6.3fms\n",
               g, g, n, sym_ms, median(fac_s) * 1e3, median(slv_s) * 1e3);

        cusolverSpDestroyCsrcholInfo(info);
        cudaFree(d_work); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_b); cudaFree(d_x);
    }
    cusparseDestroyMatDescr(descr);
}

int main() {
    cusparseHandle_t sp;
    cusolverSpHandle_t sol;
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUSOLVER(cusolverSpCreate(&sol));
    run_suite<double>("f64", sp, sol);
    run_suite<float>("f32", sp, sol);
    cusolverSpDestroy(sol);
    cusparseDestroy(sp);
    return 0;
}
