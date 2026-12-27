// Native NVIDIA CUDA 12.8 (cuSPARSE 12.8 + cuDSS 0.7.0) Extended Sparse Direct & cuSPARSE Ops Benchmark Baseline.
// Matches `benches/sparse_direct_extended.rs` workload-for-workload on identical matrices and precisions.
//
// Build:
//   g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -I/usr/local/include \
//     -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//     benches/sparse_direct_extended_cuda_baseline.cpp -lcudart -lcusparse -lcudss \
//     -o target/sparse_direct_extended_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusparse.h>

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err__,      \
                    cudaGetErrorString(err__), __FILE__, __LINE__);           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

#define CHECK_CUSPARSE(call)                                                  \
    do {                                                                      \
        cusparseStatus_t st__ = (call);                                       \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                                \
            fprintf(stderr, "cuSPARSE error %d at %s:%d\n", (int)st__,        \
                    __FILE__, __LINE__);                                      \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

#define CHECK_CUDSS(call)                                                     \
    do {                                                                      \
        cudssStatus_t st__ = (call);                                          \
        if (st__ != CUDSS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuDSS error %d at %s:%d\n", (int)st__,           \
                    __FILE__, __LINE__);                                      \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static double time_op(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median_ms(times);
}

template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<double> {
    static constexpr const char* NAME = "f64";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_64F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_64F;
    using ComplexT = cuDoubleComplex;
    static ComplexT make_cplx(double r, double i) { return make_cuDoubleComplex(r, i); }
};

template <>
struct TypeTraits<float> {
    static constexpr const char* NAME = "f32";
    static constexpr cudaDataType REAL_TYPE = CUDA_R_32F;
    static constexpr cudaDataType CPLX_TYPE = CUDA_C_32F;
    using ComplexT = cuFloatComplex;
    static ComplexT make_cplx(float r, float i) { return make_cuFloatComplex(r, i); }
};

template <typename T>
static void build_2d_laplacian(int nx, int ny, std::vector<int>& rp, std::vector<int>& ci,
                               std::vector<T>& vals) {
    int n = nx * ny;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(n + 1);
    ci.reserve(5 * n);
    vals.reserve(5 * n);
    rp.push_back(0);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int i = y * nx + x;
            if (y > 0) { ci.push_back(i - nx); vals.push_back((T)-1.0); }
            if (x > 0) { ci.push_back(i - 1); vals.push_back((T)-1.0); }
            ci.push_back(i); vals.push_back((T)4.01);
            if (x + 1 < nx) { ci.push_back(i + 1); vals.push_back((T)-1.0); }
            if (y + 1 < ny) { ci.push_back(i + nx); vals.push_back((T)-1.0); }
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_2d_lower_tri(int nx, int ny, std::vector<int>& rp, std::vector<int>& ci,
                               std::vector<T>& vals) {
    int n = nx * ny;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(n + 1);
    rp.push_back(0);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int i = y * nx + x;
            if (y > 0) { ci.push_back(i - nx); vals.push_back((T)-0.5); }
            if (x > 0) { ci.push_back(i - 1); vals.push_back((T)-0.5); }
            ci.push_back(i); vals.push_back((T)4.0);
            rp.push_back((int)ci.size());
        }
    }
}

template <typename T>
static void build_3d_laplacian(int nx, int ny, int nz, std::vector<int>& rp, std::vector<int>& ci,
                               std::vector<T>& vals) {
    int n = nx * ny * nz;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(n + 1);
    rp.push_back(0);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int i = (z * ny + y) * nx + x;
                if (z > 0) { ci.push_back(i - nx * ny); vals.push_back((T)-1.0); }
                if (y > 0) { ci.push_back(i - nx); vals.push_back((T)-1.0); }
                if (x > 0) { ci.push_back(i - 1); vals.push_back((T)-1.0); }
                ci.push_back(i); vals.push_back((T)6.01);
                if (x + 1 < nx) { ci.push_back(i + 1); vals.push_back((T)-1.0); }
                if (y + 1 < ny) { ci.push_back(i + nx); vals.push_back((T)-1.0); }
                if (z + 1 < nz) { ci.push_back(i + nx * ny); vals.push_back((T)-1.0); }
                rp.push_back((int)ci.size());
            }
        }
    }
}

template <typename T>
static void build_sddmm_pattern(int n, int deg, std::vector<int>& rp, std::vector<int>& ci,
                                std::vector<T>& vals) {
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(n + 1);
    rp.push_back(0);
    std::vector<int> cols;
    cols.reserve(deg);
    for (int r = 0; r < n; ++r) {
        cols.clear();
        for (int t = 0; t < deg; ++t) {
            uint64_t c = ((uint64_t)r * 1315423911ULL ^ ((uint64_t)t * 2654435761ULL)) % (uint64_t)n;
            cols.push_back((int)c);
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) {
            ci.push_back(c);
            vals.push_back((T)0.0);
        }
        rp.push_back((int)ci.size());
    }
}

// Banded wrappers for float/double dispatch
static void call_gtsv2_nopivot(cusparseHandle_t h, int m, const double* dl, const double* d,
                               const double* du, double* x, void* buf, size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseDgtsv2_nopivot_bufferSizeExt(h, m, 1, dl, d, du, x, m, bsz));
    else CHECK_CUSPARSE(cusparseDgtsv2_nopivot(h, m, 1, dl, d, du, x, m, buf));
}
static void call_gtsv2_nopivot(cusparseHandle_t h, int m, const float* dl, const float* d,
                               const float* du, float* x, void* buf, size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseSgtsv2_nopivot_bufferSizeExt(h, m, 1, dl, d, du, x, m, bsz));
    else CHECK_CUSPARSE(cusparseSgtsv2_nopivot(h, m, 1, dl, d, du, x, m, buf));
}
static void call_gtsv2(cusparseHandle_t h, int m, const double* dl, const double* d,
                       const double* du, double* x, void* buf, size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseDgtsv2_bufferSizeExt(h, m, 1, dl, d, du, x, m, bsz));
    else CHECK_CUSPARSE(cusparseDgtsv2(h, m, 1, dl, d, du, x, m, buf));
}
static void call_gtsv2(cusparseHandle_t h, int m, const float* dl, const float* d,
                       const float* du, float* x, void* buf, size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseSgtsv2_bufferSizeExt(h, m, 1, dl, d, du, x, m, bsz));
    else CHECK_CUSPARSE(cusparseSgtsv2(h, m, 1, dl, d, du, x, m, buf));
}
static void call_gtsv2_batch(cusparseHandle_t h, int m, const double* dl, const double* d,
                             const double* du, double* x, int bc, int stride, void* buf,
                             size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseDgtsv2StridedBatch_bufferSizeExt(h, m, dl, d, du, x, bc, stride, bsz));
    else CHECK_CUSPARSE(cusparseDgtsv2StridedBatch(h, m, dl, d, du, x, bc, stride, buf));
}
static void call_gtsv2_batch(cusparseHandle_t h, int m, const float* dl, const float* d,
                             const float* du, float* x, int bc, int stride, void* buf,
                             size_t* bsz, bool query) {
    if (query) CHECK_CUSPARSE(cusparseSgtsv2StridedBatch_bufferSizeExt(h, m, dl, d, du, x, bc, stride, bsz));
    else CHECK_CUSPARSE(cusparseSgtsv2StridedBatch(h, m, dl, d, du, x, bc, stride, buf));
}
static void call_gpsv_batch(cusparseHandle_t h, int m, double* ds, double* dl, double* d,
                            double* du, double* dw, double* x, int bc, void* buf, size_t* bsz,
                            bool query) {
    if (query) CHECK_CUSPARSE(cusparseDgpsvInterleavedBatch_bufferSizeExt(h, 0, m, ds, dl, d, du, dw, x, bc, bsz));
    else CHECK_CUSPARSE(cusparseDgpsvInterleavedBatch(h, 0, m, ds, dl, d, du, dw, x, bc, buf));
}
static void call_gpsv_batch(cusparseHandle_t h, int m, float* ds, float* dl, float* d,
                            float* du, float* dw, float* x, int bc, void* buf, size_t* bsz,
                            bool query) {
    if (query) CHECK_CUSPARSE(cusparseSgpsvInterleavedBatch_bufferSizeExt(h, 0, m, ds, dl, d, du, dw, x, bc, bsz));
    else CHECK_CUSPARSE(cusparseSgpsvInterleavedBatch(h, 0, m, ds, dl, d, du, dw, x, bc, buf));
}

template <typename T>
static void run_suite(cusparseHandle_t sp_h, cudssHandle_t dss_h) {
    using TT = TypeTraits<T>;
    printf("\n========================================================================\n");
    printf("Native CUDA 12.8 (cuSPARSE + cuDSS 0.7.0) Extended Sparse Direct & cuSPARSE Ops Baseline (%s)\n", TT::NAME);
    printf("========================================================================\n");

    // ------------------------------------------------------------------------
    // Pillar 1: SpVV, SpSM, SDDMM
    // ------------------------------------------------------------------------
    printf("\n--- Pillar 1: SpVV, Multi-RHS SpSM & SDDMM (%s) ---\n", TT::NAME);
    {
        const int n_vec = 2097152, nnz_sv = 262144;
        std::vector<int> h_idx(nnz_sv);
        std::vector<T> h_sv(nnz_sv), h_y(n_vec);
        for (int i = 0; i < nnz_sv; ++i) { h_idx[i] = i * 8; h_sv[i] = (T)(1.0 + (i % 7) * 0.1); }
        for (int i = 0; i < n_vec; ++i) h_y[i] = (T)(0.5 + (i % 13) * 0.05);
        int* d_idx = nullptr;
        T *d_sv = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_idx, nnz_sv * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_sv, nnz_sv * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, n_vec * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), nnz_sv * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), nnz_sv * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y.data(), n_vec * sizeof(T), cudaMemcpyHostToDevice));
        cusparseSpVecDescr_t vecX;
        cusparseDnVecDescr_t vecY;
        CHECK_CUSPARSE(cusparseCreateSpVec(&vecX, n_vec, nnz_sv, d_idx, d_sv,
                                           CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, TT::REAL_TYPE));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, n_vec, d_y, TT::REAL_TYPE));
        T result = 0;
        size_t bsz = 0;
        CHECK_CUSPARSE(cusparseSpVV_bufferSize(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, vecX, vecY,
                                               &result, TT::REAL_TYPE, &bsz));
        void* d_buf = nullptr;
        if (bsz > 0) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t = time_op(3, 15, [&]() {
            CHECK_CUSPARSE(cusparseSpVV(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, vecX, vecY,
                                        &result, TT::REAL_TYPE, d_buf));
        });
        printf("  SpVV (nnz=262K, n=2.1M):             %.3f ms\n", t);
        if (d_buf) cudaFree(d_buf);
        cusparseDestroySpVec(vecX);
        cusparseDestroyDnVec(vecY);
        cudaFree(d_idx); cudaFree(d_sv); cudaFree(d_y);
    }

    // SpSM: 2D 256x256 lower triangular, nrhs = 8, 32
    {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_lower_tri<T>(256, 256, rp, ci, vals);
        int n = 256 * 256;
        int nnz = (int)ci.size();
        int *d_rp = nullptr, *d_ci = nullptr;
        T* d_vals = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_vals,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, TT::REAL_TYPE));
        cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
        CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));

        for (int nrhs : {8, 32}) {
            std::vector<T> h_b((size_t)n * nrhs);
            for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = (T)(1.0 + (i % 11) * 0.1);
            T *d_b = nullptr, *d_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_x, h_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(T), cudaMemcpyHostToDevice));
            cusparseDnMatDescr_t matB, matC;
            CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, nrhs, n, d_b, TT::REAL_TYPE, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matC, n, nrhs, n, d_x, TT::REAL_TYPE, CUSPARSE_ORDER_COL));
            cusparseSpSMDescr_t descr;
            CHECK_CUSPARSE(cusparseSpSM_createDescr(&descr));
            T alpha = (T)1.0;
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSpSM_bufferSize(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, matC, TT::REAL_TYPE, CUSPARSE_SPSM_ALG_DEFAULT, descr, &bsz));
            void* d_buf = nullptr;
            CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSpSM_analysis(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, matC, TT::REAL_TYPE, CUSPARSE_SPSM_ALG_DEFAULT, descr, d_buf));
            double t = time_op(2, 10, [&]() {
                CHECK_CUSPARSE(cusparseSpSM_solve(
                    sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &alpha, matA, matB, matC, TT::REAL_TYPE, CUSPARSE_SPSM_ALG_DEFAULT, descr));
            });
            double gf = (2.0 * nnz * nrhs) / (t * 1e6);
            printf("  SpSM 2D-256^2 L (nrhs=%2d):          %.3f ms  (%.1f GF/s)\n", nrhs, t, gf);
            cusparseSpSM_destroyDescr(descr);
            cusparseDestroyDnMat(matB);
            cusparseDestroyDnMat(matC);
            cudaFree(d_buf); cudaFree(d_b); cudaFree(d_x);
        }
        cusparseDestroySpMat(matA);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
    }

    // SDDMM: 65,536 x 65,536 (16 nnz/row ~ 1.05M nnz), k = 32, 64
    {
        int n = 65536;
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_sddmm_pattern<T>(n, 16, rp, ci, vals);
        int nnz = (int)ci.size();
        int *d_rp = nullptr, *d_ci = nullptr;
        T* d_vals = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matC;
        CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, nnz, d_rp, d_ci, d_vals,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, TT::REAL_TYPE));
        for (int k : {32, 64}) {
            std::vector<T> h_a((size_t)n * k), h_b((size_t)n * k);
            for (size_t i = 0; i < h_a.size(); ++i) {
                h_a[i] = (T)(((int)(i % 19) - 9) * 0.05);
                h_b[i] = (T)(((int)(i % 23) - 11) * 0.04);
            }
            T *d_a = nullptr, *d_b = nullptr;
            CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(T)));
            CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(T), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(T), cudaMemcpyHostToDevice));
            cusparseDnMatDescr_t matA, matB;
            CHECK_CUSPARSE(cusparseCreateDnMat(&matA, n, k, n, d_a, TT::REAL_TYPE, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&matB, n, k, n, d_b, TT::REAL_TYPE, CUSPARSE_ORDER_COL));
            T alpha = (T)1.0, beta = (T)0.0;
            size_t bsz = 0;
            CHECK_CUSPARSE(cusparseSDDMM_bufferSize(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, TT::REAL_TYPE, CUSPARSE_SDDMM_ALG_DEFAULT, &bsz));
            void* d_buf = nullptr;
            if (bsz > 0) CHECK_CUDA(cudaMalloc(&d_buf, bsz));
            CHECK_CUSPARSE(cusparseSDDMM_preprocess(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, TT::REAL_TYPE, CUSPARSE_SDDMM_ALG_DEFAULT, d_buf));
            double t = time_op(2, 10, [&]() {
                CHECK_CUSPARSE(cusparseSDDMM(
                    sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
                    &alpha, matA, matB, &beta, matC, TT::REAL_TYPE, CUSPARSE_SDDMM_ALG_DEFAULT, d_buf));
            });
            double gf = (2.0 * nnz * k) / (t * 1e6);
            printf("  SDDMM 65Kx65K (1.05M nnz, k=%2d):     %.3f ms  (%.1f GF/s)\n", k, t, gf);
            if (d_buf) cudaFree(d_buf);
            cusparseDestroyDnMat(matA);
            cusparseDestroyDnMat(matB);
            cudaFree(d_a); cudaFree(d_b);
        }
        cusparseDestroySpMat(matC);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
    }

    // ------------------------------------------------------------------------
    // Pillar 2: csr_to_csc & Complex zcsr_spgemm
    // ------------------------------------------------------------------------
    printf("\n--- Pillar 2: Format Conversions & Complex Sparse (%s) ---\n", TT::NAME);
    {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_laplacian<T>(512, 512, rp, ci, vals);
        int n = 512 * 512, nnz = (int)ci.size();
        int *d_rp = nullptr, *d_ci = nullptr, *d_cp = nullptr, *d_ri = nullptr;
        T *d_v = nullptr, *d_cv = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_cp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ri, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_cv, nnz * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        size_t bsz = 0;
        CHECK_CUSPARSE(cusparseCsr2cscEx2_bufferSize(
            sp_h, n, n, nnz, d_v, d_rp, d_ci, d_cv, d_cp, d_ri, TT::REAL_TYPE,
            CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &bsz));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t = time_op(2, 10, [&]() {
            CHECK_CUSPARSE(cusparseCsr2cscEx2(
                sp_h, n, n, nnz, d_v, d_rp, d_ci, d_cv, d_cp, d_ri, TT::REAL_TYPE,
                CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, d_buf));
        });
        printf("  csr_to_csc 2D-512^2 (1.31M nnz):     %.3f ms\n", t);
        cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
        cudaFree(d_cp); cudaFree(d_ri); cudaFree(d_cv);
    }

    // Complex SpGEMM A*A on 2D 256x256
    {
        std::vector<int> rp, ci;
        std::vector<T> rv;
        build_2d_laplacian<T>(256, 256, rp, ci, rv);
        int n = 256 * 256, nnz = (int)ci.size();
        using Cplx = typename TT::ComplexT;
        std::vector<Cplx> zv(nnz);
        for (int i = 0; i < nnz; ++i) zv[i] = TT::make_cplx(rv[i], (T)(0.25 * ((i % 5) - 2)));
        int *d_rp = nullptr, *d_ci = nullptr;
        Cplx* d_zv = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_zv, nnz * sizeof(Cplx)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_zv, zv.data(), nnz * sizeof(Cplx), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t matA, matC;
        CHECK_CUSPARSE(cusparseCreateCsr(&matA, n, n, nnz, d_rp, d_ci, d_zv,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, TT::CPLX_TYPE));
        Cplx alpha = TT::make_cplx(1.0, 0.0), beta = TT::make_cplx(0.0, 0.0);

        double t_zspg = time_op(2, 8, [&]() {
            cusparseSpGEMMDescr_t spgemm;
            CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemm));
            CHECK_CUSPARSE(cusparseCreateCsr(&matC, n, n, 0, nullptr, nullptr, nullptr,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, TT::CPLX_TYPE));
            size_t b1 = 0, b2 = 0;
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, TT::CPLX_TYPE, CUSPARSE_SPGEMM_DEFAULT, spgemm, &b1, nullptr));
            void* d_b1 = nullptr;
            if (b1 > 0) CHECK_CUDA(cudaMalloc(&d_b1, b1));
            CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, TT::CPLX_TYPE, CUSPARSE_SPGEMM_DEFAULT, spgemm, &b1, d_b1));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, TT::CPLX_TYPE, CUSPARSE_SPGEMM_DEFAULT, spgemm, &b2, nullptr));
            void* d_b2 = nullptr;
            if (b2 > 0) CHECK_CUDA(cudaMalloc(&d_b2, b2));
            CHECK_CUSPARSE(cusparseSpGEMM_compute(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, TT::CPLX_TYPE, CUSPARSE_SPGEMM_DEFAULT, spgemm, &b2, d_b2));
            int64_t cr, cc, cnnz;
            CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &cr, &cc, &cnnz));
            int *d_crp = nullptr, *d_cci = nullptr;
            Cplx* d_cv = nullptr;
            CHECK_CUDA(cudaMalloc(&d_crp, (n + 1) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_cci, cnnz * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_cv, cnnz * sizeof(Cplx)));
            CHECK_CUSPARSE(cusparseCsrSetPointers(matC, d_crp, d_cci, d_cv));
            CHECK_CUSPARSE(cusparseSpGEMM_copy(
                sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matA, &beta, matC, TT::CPLX_TYPE, CUSPARSE_SPGEMM_DEFAULT, spgemm));
            cusparseSpGEMM_destroyDescr(spgemm);
            cusparseDestroySpMat(matC);
            if (d_b1) cudaFree(d_b1);
            if (d_b2) cudaFree(d_b2);
            cudaFree(d_crp); cudaFree(d_cci); cudaFree(d_cv);
        });
        printf("  zcsr_spgemm A*A 2D-256^2 (850K C):   %.3f ms\n", t_zspg);
        cusparseDestroySpMat(matA);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_zv);
    }

    // ------------------------------------------------------------------------
    // Pillar 3: Banded Solvers (gtsv2_nopivot, gtsv2, gtsv2StridedBatch, gpsvInterleavedBatch)
    // ------------------------------------------------------------------------
    printf("\n--- Pillar 3: GPU Banded Direct Solvers (%s) ---\n", TT::NAME);
    {
        const int m_big = 262144;
        std::vector<T> h_dl(m_big, (T)-1.0), h_d(m_big, (T)4.0), h_du(m_big, (T)-1.0), h_x(m_big);
        h_dl[0] = 0; h_du[m_big - 1] = 0;
        for (int i = 0; i < m_big; ++i) h_x[i] = (T)(1.0 + (i % 17) * 0.1);
        T *d_dl = nullptr, *d_d = nullptr, *d_du = nullptr, *d_x = nullptr;
        CHECK_CUDA(cudaMalloc(&d_dl, m_big * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_d, m_big * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_du, m_big * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, m_big * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_dl, h_dl.data(), m_big * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_d, h_d.data(), m_big * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_du, h_du.data(), m_big * sizeof(T), cudaMemcpyHostToDevice));
        size_t bsz = 0;
        call_gtsv2_nopivot(sp_h, m_big, d_dl, d_d, d_du, d_x, nullptr, &bsz, true);
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t_np = time_op(2, 10, [&]() {
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), m_big * sizeof(T), cudaMemcpyHostToDevice));
            call_gtsv2_nopivot(sp_h, m_big, d_dl, d_d, d_du, d_x, d_buf, &bsz, false);
        });
        printf("  gtsv2_nopivot (m=262,144):           %.3f ms\n", t_np);
        cudaFree(d_buf);

        const int m_piv = 65536;
        call_gtsv2(sp_h, m_piv, d_dl, d_d, d_du, d_x, nullptr, &bsz, true);
        CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t_p = time_op(2, 8, [&]() {
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), m_piv * sizeof(T), cudaMemcpyHostToDevice));
            call_gtsv2(sp_h, m_piv, d_dl, d_d, d_du, d_x, d_buf, &bsz, false);
        });
        printf("  gtsv2 pivoted (m=65,536):            %.3f ms\n", t_p);
        cudaFree(d_buf);
        cudaFree(d_dl); cudaFree(d_d); cudaFree(d_du); cudaFree(d_x);
    }

    // gtsv2StridedBatch (1024 x 1024)
    {
        const int bc = 1024, m = 1024, tot = bc * m;
        std::vector<T> h_dl(tot, (T)-1.0), h_d(tot, (T)4.0), h_du(tot, (T)-1.0), h_x(tot);
        for (int b = 0; b < bc; ++b) { h_dl[b * m] = 0; h_du[b * m + m - 1] = 0; }
        for (int i = 0; i < tot; ++i) h_x[i] = (T)(1.0 + (i % 13) * 0.1);
        T *d_dl = nullptr, *d_d = nullptr, *d_du = nullptr, *d_x = nullptr;
        CHECK_CUDA(cudaMalloc(&d_dl, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_d, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_du, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, tot * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_dl, h_dl.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_d, h_d.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_du, h_du.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        size_t bsz = 0;
        call_gtsv2_batch(sp_h, m, d_dl, d_d, d_du, d_x, bc, m, nullptr, &bsz, true);
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t = time_op(2, 10, [&]() {
            call_gtsv2_batch(sp_h, m, d_dl, d_d, d_du, d_x, bc, m, d_buf, &bsz, false);
        });
        printf("  gtsv2_nopivot_batch (1024x1024):     %.3f ms  (%.1f Meq/s)\n", t, tot / (t * 1e3));
        cudaFree(d_buf); cudaFree(d_dl); cudaFree(d_d); cudaFree(d_du); cudaFree(d_x);
    }

    // gpsvInterleavedBatch (512 x 1024)
    {
        const int bc = 512, m = 1024, tot = bc * m;
        std::vector<T> h_ds(tot, (T)0.2), h_dl(tot, (T)-1.0), h_d(tot, (T)6.0),
                       h_du(tot, (T)-1.0), h_dw(tot, (T)0.2), h_x(tot, (T)1.0);
        T *d_ds, *d_dl, *d_d, *d_du, *d_dw, *d_x;
        CHECK_CUDA(cudaMalloc(&d_ds, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_dl, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_d, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_du, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_dw, tot * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, tot * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_ds, h_ds.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dl, h_dl.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_d, h_d.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_du, h_du.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dw, h_dw.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), tot * sizeof(T), cudaMemcpyHostToDevice));
        size_t bsz = 0;
        call_gpsv_batch(sp_h, m, d_ds, d_dl, d_d, d_du, d_dw, d_x, bc, nullptr, &bsz, true);
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, bsz));
        double t = time_op(2, 10, [&]() {
            call_gpsv_batch(sp_h, m, d_ds, d_dl, d_d, d_du, d_dw, d_x, bc, d_buf, &bsz, false);
        });
        printf("  gpsvInterleavedBatch (512x1024):     %.3f ms  (%.1f Meq/s)\n", t, tot / (t * 1e3));
        cudaFree(d_buf);
        cudaFree(d_ds); cudaFree(d_dl); cudaFree(d_d); cudaFree(d_du); cudaFree(d_dw); cudaFree(d_x);
    }

    // ------------------------------------------------------------------------
    // Pillar 4: cuDSS Solve vs IR(2) + Refactorization
    // ------------------------------------------------------------------------
    printf("\n--- Pillar 4: cuDSS 0.7.0 Solve, IR(2) & Refactor (%s) ---\n", TT::NAME);
    struct GridSpec { const char* label; int nx, ny, nz; };
    GridSpec grids[2] = { {"2D-256^2 (65.5K)", 256, 256, 1}, {"3D-24^3 (13.8K)", 24, 24, 24} };
    for (auto& g : grids) {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        if (g.nz == 1) build_2d_laplacian<T>(g.nx, g.ny, rp, ci, vals);
        else build_3d_laplacian<T>(g.nx, g.ny, g.nz, rp, ci, vals);
        int n = g.nx * g.ny * g.nz, nnz = (int)ci.size();
        int *d_rp, *d_ci;
        T *d_v, *d_b, *d_x;
        std::vector<T> h_b(n);
        for (int i = 0; i < n; ++i) h_b[i] = (T)(1.0 + (i % 19) * 0.05);
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t A, B, X;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(dss_h, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                         CUDA_R_32I, TT::REAL_TYPE, CUDSS_MTYPE_SPD,
                                         CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&B, n, 1, n, d_b, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&X, n, 1, n, d_x, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_ANALYSIS, cfg, data, A, X, B));
        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_FACTORIZATION, cfg, data, A, X, B));

        int ir0 = 0;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_IR_N_STEPS, &ir0, sizeof(ir0)));
        double t_slv = time_op(2, 8, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
        });
        int ir2 = 2;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_IR_N_STEPS, &ir2, sizeof(ir2)));
        double t_ir = time_op(2, 8, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
        });
        double t_refac = time_op(1, 5, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_REFACTORIZATION, cfg, data, A, X, B));
        });
        int64_t l_nnz = 0;
        size_t sz_out = 0;
        CHECK_CUDSS(cudssDataGet(dss_h, data, CUDSS_DATA_LU_NNZ, &l_nnz, sizeof(l_nnz), &sz_out));
        printf("  %s | slv=%.3f ms  IR(2)=%.3f ms  refac=%.3f ms  (L_nnz=%lld)\n",
               g.label, t_slv, t_ir, t_refac, (long long)l_nnz);

        cudssMatrixDestroy(A); cudssMatrixDestroy(B); cudssMatrixDestroy(X);
        cudssDataDestroy(dss_h, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }

    // ------------------------------------------------------------------------
    // Pillar 5: cuDSS Uniform Batch, Schur Mode & Hybrid Mode
    // ------------------------------------------------------------------------
    printf("\n--- Pillar 5: cuDSS 0.7.0 Uniform Batch, Schur & Hybrid (%s) ---\n", TT::NAME);
    // 1. Uniform Batch: (64 x 32^2) and (32 x 64^2)
    struct BatchSpec { int batch, nx; };
    BatchSpec bspecs[2] = { {64, 32}, {32, 64} };
    for (auto& bs : bspecs) {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_laplacian<T>(bs.nx, bs.nx, rp, ci, vals);
        int n = bs.nx * bs.nx, nnz = (int)ci.size();
        std::vector<T> pvals((size_t)bs.batch * nnz), pb((size_t)bs.batch * n);
        for (int b = 0; b < bs.batch; ++b) {
            double sc = 1.0 + 0.01 * b;
            for (int k = 0; k < nnz; ++k) pvals[(size_t)b * nnz + k] = (T)(vals[k] * sc);
        }
        for (size_t i = 0; i < pb.size(); ++i) pb[i] = (T)(1.0 + (i % 13) * 0.05);

        int *d_rp, *d_ci;
        T *d_v, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, pvals.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, pb.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, pb.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, pvals.data(), pvals.size() * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, pb.data(), pb.size() * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t A, B, X;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        int ubatch = bs.batch;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_UBATCH_SIZE, &ubatch, sizeof(ubatch)));
        CHECK_CUDSS(cudssDataCreate(dss_h, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                         CUDA_R_32I, TT::REAL_TYPE, CUDSS_MTYPE_SPD,
                                         CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&B, n, 1, n, d_b, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&X, n, 1, n, d_x, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_ANALYSIS, cfg, data, A, X, B));
        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_FACTORIZATION, cfg, data, A, X, B));
        double t_bfac = time_op(2, 8, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_REFACTORIZATION, cfg, data, A, X, B));
        });
        double t_bslv = time_op(2, 8, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
        });
        printf("  BatchedChol (%2dx%d^2, ubatch):      fac=%.3f ms  slv=%.3f ms  tot=%.3f ms\n",
               bs.batch, bs.nx, t_bfac, t_bslv, t_bfac + t_bslv);

        cudssMatrixDestroy(A); cudssMatrixDestroy(B); cudssMatrixDestroy(X);
        cudssDataDestroy(dss_h, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }

    // 2. Schur Complement: 2D 128x128 with m_s = 256
    {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_2d_laplacian<T>(128, 128, rp, ci, vals);
        int n = 128 * 128, nnz = (int)ci.size();
        int *d_rp, *d_ci;
        T *d_v, *d_b, *d_x, *d_s;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_s, 256 * 256 * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));

        std::vector<int> schur_mask(n, 0);
        for (int i = n - 256; i < n; ++i) schur_mask[i] = 1;

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t A, B, X, S;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        int schur_mode = 1;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_SCHUR_MODE, &schur_mode, sizeof(schur_mode)));
        CHECK_CUDSS(cudssDataCreate(dss_h, &data));
        CHECK_CUDSS(cudssDataSet(dss_h, data, CUDSS_DATA_USER_SCHUR_INDICES,
                                 schur_mask.data(), n * sizeof(int)));
        CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                         CUDA_R_32I, TT::REAL_TYPE, CUDSS_MTYPE_SPD,
                                         CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&B, n, 1, n, d_b, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&X, n, 1, n, d_x, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&S, 256, 256, 256, d_s, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));

        cudssStatus_t st = cudssExecute(dss_h, CUDSS_PHASE_ANALYSIS, cfg, data, A, X, B);
        if (st == CUDSS_STATUS_SUCCESS) {
            st = cudssExecute(dss_h, CUDSS_PHASE_FACTORIZATION, cfg, data, A, X, B);
        }
        if (st == CUDSS_STATUS_SUCCESS) {
            size_t sz_out = 0;
            cudssStatus_t st_get = cudssDataGet(dss_h, data, CUDSS_DATA_SCHUR_MATRIX, &S, sizeof(S), &sz_out);
            double t_schur = time_op(1, 5, [&]() {
                CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_REFACTORIZATION, cfg, data, A, X, B));
                if (st_get == CUDSS_STATUS_SUCCESS) {
                    CHECK_CUDSS(cudssDataGet(dss_h, data, CUDSS_DATA_SCHUR_MATRIX, &S, sizeof(S), &sz_out));
                }
            });
            printf("  SparseSchur 2D-128^2 (m_s=256):      fac+S=%.3f ms\n", t_schur);
        } else {
            printf("  SparseSchur 2D-128^2 (m_s=256):      [cuDSS returned status %d]\n", (int)st);
        }
        cudssMatrixDestroy(A); cudssMatrixDestroy(B); cudssMatrixDestroy(X); cudssMatrixDestroy(S);
        cudssDataDestroy(dss_h, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x); cudaFree(d_s);
    }

    // 3. Hybrid Out-of-Core Mode on 3D 24^3
    {
        std::vector<int> rp, ci;
        std::vector<T> vals;
        build_3d_laplacian<T>(24, 24, 24, rp, ci, vals);
        int n = 24 * 24 * 24, nnz = (int)ci.size();
        int *d_rp, *d_ci;
        T *d_v, *d_b, *d_x;
        std::vector<T> h_b(n, (T)1.0);
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_v, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, rp.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, ci.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg;
        cudssData_t data;
        cudssMatrix_t A, B, X;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        int hyb = 1;
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_HYBRID_MODE, &hyb, sizeof(hyb)));
        CHECK_CUDSS(cudssDataCreate(dss_h, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_v,
                                         CUDA_R_32I, TT::REAL_TYPE, CUDSS_MTYPE_SPD,
                                         CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&B, n, 1, n, d_b, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&X, n, 1, n, d_x, TT::REAL_TYPE, CUDSS_LAYOUT_COL_MAJOR));

        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_ANALYSIS, cfg, data, A, X, B));
        int64_t min_mem = 0;
        size_t sz_out = 0;
        CHECK_CUDSS(cudssDataGet(dss_h, data, CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN,
                                 &min_mem, sizeof(min_mem), &sz_out));
        CHECK_CUDSS(cudssConfigSet(cfg, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT,
                                   &min_mem, sizeof(min_mem)));
        CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_FACTORIZATION, cfg, data, A, X, B));
        double t_hfac = time_op(1, 5, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_REFACTORIZATION, cfg, data, A, X, B));
        });
        double t_hslv = time_op(1, 5, [&]() {
            CHECK_CUDSS(cudssExecute(dss_h, CUDSS_PHASE_SOLVE, cfg, data, A, X, B));
        });
        printf("  HybridChol 3D-24^3 OOC (min=%.1f MB): fac=%.3f ms  slv=%.3f ms\n",
               min_mem / (1024.0 * 1024.0), t_hfac, t_hslv);

        cudssMatrixDestroy(A); cudssMatrixDestroy(B); cudssMatrixDestroy(X);
        cudssDataDestroy(dss_h, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v); cudaFree(d_b); cudaFree(d_x);
    }
}

int main() {
    cusparseHandle_t sp_h;
    cudssHandle_t dss_h;
    CHECK_CUSPARSE(cusparseCreate(&sp_h));
    CHECK_CUDSS(cudssCreate(&dss_h));
    run_suite<double>(sp_h, dss_h);
    run_suite<float>(sp_h, dss_h);
    cudssDestroy(dss_h);
    cusparseDestroy(sp_h);
    return 0;
}
