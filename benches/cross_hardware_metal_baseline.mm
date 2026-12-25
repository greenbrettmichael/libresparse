/*
 * Native Apple Silicon cross-hardware baseline matching benches/cross_hardware.rs:
 *   --mode mps        : Apple Metal Performance Shaders (MPSMatrix, GPU f32 only)
 *   --mode accelerate : Apple Accelerate (AMX/CPU BLAS + LAPACK + Sparse, f32 & f64)
 *
 * Build on macOS (Apple Silicon):
 *   clang++ -O3 -std=c++17 -Wall -Wextra -fobjc-arc \
 *     -framework Metal -framework MetalPerformanceShaders \
 *     -framework Foundation -framework Accelerate \
 *     benches/cross_hardware_metal_baseline.mm -o target/cross_hardware_metal_baseline
 *
 * Run:
 *   ./target/cross_hardware_metal_baseline --mode mps --json out_mps.json
 *   ./target/cross_hardware_metal_baseline --mode accelerate --json out_accel.json
 */

#define ACCELERATE_NEW_LAPACK 1

#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "cross_hardware_common.hpp"

#include <stdexcept>

using cross_hw::CellResult;
using cross_hw::CliArgs;
using cross_hw::ResultTable;

template <typename Fn>
static CellResult guarded(Fn&& fn) {
    try {
        return fn();
    } catch (const std::exception& ex) {
        return CellResult::error(ex.what());
    }
}

// ============================================================================
// Mode 1: Native Apple Metal Performance Shaders (MPSMatrix — GPU, f32 only)
// ============================================================================
static void run_mps_gpu(const CliArgs& cli, ResultTable& table) {
    using Clock = std::chrono::steady_clock;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            for (const auto& wid : cross_hw::all_workload_ids()) {
                if (!cli.should_run(wid)) continue;
                cross_hw::record_and_print(table, wid, "f32",
                                           CellResult::unavailable("No Metal GPU device available"));
                cross_hw::record_and_print(table, wid, "f64",
                                           CellResult::unsupported("Apple Metal / MPSMatrix does not support f64"));
            }
            return;
        }
        std::printf("=== Native Apple MPSMatrix baseline (Metal GPU) on %s ===\n",
                    device.name.UTF8String);
        id<MTLCommandQueue> queue = [device newCommandQueue];

        const int warmup_heavy = 5;
        const int iters_heavy = 5;
        const int iters_fast = 7;

        // Helper: column-major -> row-major transpose for MPSMatrix (MPS uses row-major)
        auto col_to_row = [](const std::vector<float>& col, size_t m, size_t n) {
            std::vector<float> row(m * n);
            for (size_t j = 0; j < n; ++j)
                for (size_t i = 0; i < m; ++i)
                    row[i * n + j] = col[j * m + i];
            return row;
        };

        auto make_buf = [&](const void* data, size_t bytes) -> id<MTLBuffer> {
            if (data) {
                return [device newBufferWithBytes:data
                                           length:bytes
                                          options:MTLResourceStorageModeShared];
            }
            return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };

        // 1. dense_gemm_2048
        if (cli.should_run("dense_gemm_2048")) {
            auto cell = guarded([&]() {
                const NSUInteger n = 2048;
                auto a_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 11), n, n);
                auto b_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 22), n, n);
                id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                id<MTLBuffer> bufC = make_buf(nullptr, n * n * sizeof(float));

                MPSMatrixDescriptor* desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:n
                                                         rowBytes:n * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
                MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc];
                MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:desc];

                MPSMatrixMultiplication* gemm =
                    [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                      transposeLeft:NO
                                                     transposeRight:NO
                                                         resultRows:n
                                                      resultColumns:n
                                                    interiorColumns:n
                                                              alpha:1.0
                                                               beta:0.0];

                auto run_once = [&]() {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [gemm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                    [cb commit];
                    [cb waitUntilCompleted];
                };
                for (int w = 0; w < warmup_heavy; ++w) run_once();
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    run_once();
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                double s = cross_hw::median_secs(times);
                return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
            });
            cross_hw::record_and_print(table, "dense_gemm_2048", "f32", cell);
        }

        // 2. dense_syrk_2048 (MPSMatrix has no dedicated SYRK; compute full A * A^T via MPSMatrixMultiplication)
        if (cli.should_run("dense_syrk_2048")) {
            auto cell = guarded([&]() {
                const NSUInteger n = 2048;
                auto a_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 11), n, n);
                id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                id<MTLBuffer> bufC = make_buf(nullptr, n * n * sizeof(float));

                MPSMatrixDescriptor* desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:n
                                                         rowBytes:n * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
                MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:desc];

                MPSMatrixMultiplication* mul =
                    [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                      transposeLeft:NO
                                                     transposeRight:YES
                                                         resultRows:n
                                                      resultColumns:n
                                                    interiorColumns:n
                                                              alpha:1.0
                                                               beta:0.0];

                auto run_once = [&]() {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [mul encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matA resultMatrix:matC];
                    [cb commit];
                    [cb waitUntilCompleted];
                };
                for (int w = 0; w < warmup_heavy; ++w) run_once();
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    run_once();
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                double s = cross_hw::median_secs(times);
                return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9,
                                      std::nullopt, std::nullopt,
                                      "via MPSMatrixMultiplication A*A^T (no dedicated SYRK)");
            });
            cross_hw::record_and_print(table, "dense_syrk_2048", "f32", cell);
        }

        // 3. dense_cholesky_2048 (MPSMatrixDecompositionCholesky + MPSMatrixSolveCholesky)
        if (cli.should_run("dense_cholesky_2048")) {
            auto cell = guarded([&]() {
                const NSUInteger n = 2048;
                const NSUInteger nrhs = 32;
                auto a_h = cross_hw::make_spd_dense<float>(n); // symmetric: row-major == col-major
                auto b_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, nrhs, 33), n, nrhs);
                id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                id<MTLBuffer> bufL = make_buf(nullptr, n * n * sizeof(float));
                id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                id<MTLBuffer> bufX = make_buf(nullptr, n * nrhs * sizeof(float));
                id<MTLBuffer> bufStatus = make_buf(nullptr, sizeof(int32_t));

                MPSMatrixDescriptor* descA =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:n
                                                         rowBytes:n * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor* descB =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:nrhs
                                                         rowBytes:nrhs * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:descA];
                MPSMatrix* matL = [[MPSMatrix alloc] initWithBuffer:bufL descriptor:descA];
                MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:descB];
                MPSMatrix* matX = [[MPSMatrix alloc] initWithBuffer:bufX descriptor:descB];

                MPSMatrixDecompositionCholesky* chol =
                    [[MPSMatrixDecompositionCholesky alloc] initWithDevice:device lower:YES order:n];
                MPSMatrixSolveCholesky* solve =
                    [[MPSMatrixSolveCholesky alloc] initWithDevice:device
                                                             upper:NO
                                                             order:n
                                            numberOfRightHandSides:nrhs];

                auto run_once = [&]() {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [chol encodeToCommandBuffer:cb sourceMatrix:matA resultMatrix:matL status:bufStatus];
                    [solve encodeToCommandBuffer:cb
                                    sourceMatrix:matL
                             rightHandSideMatrix:matB
                                  solutionMatrix:matX];
                    [cb commit];
                    [cb waitUntilCompleted];
                };
                for (int w = 0; w < warmup_heavy; ++w) run_once();
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    run_once();
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                double s = cross_hw::median_secs(times);
                double flops = double(n) * double(n) * double(n) / 3.0 +
                               2.0 * double(n) * double(n) * double(nrhs);
                return CellResult::ok(s * 1e3, flops / s / 1e9);
            });
            cross_hw::record_and_print(table, "dense_cholesky_2048", "f32", cell);
        }

        // 4. dense_lu_2048 (MPSMatrixDecompositionLU + MPSMatrixSolveLU)
        if (cli.should_run("dense_lu_2048")) {
            auto cell = guarded([&]() {
                const NSUInteger n = 2048;
                const NSUInteger nrhs = 32;
                auto a_h = col_to_row(cross_hw::make_diag_dom_dense<float>(n, 44), n, n);
                auto b_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, nrhs, 55), n, nrhs);
                id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                id<MTLBuffer> bufLU = make_buf(nullptr, n * n * sizeof(float));
                id<MTLBuffer> bufPiv = make_buf(nullptr, n * sizeof(uint32_t));
                id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                id<MTLBuffer> bufX = make_buf(nullptr, n * nrhs * sizeof(float));
                id<MTLBuffer> bufStatus = make_buf(nullptr, sizeof(int32_t));

                MPSMatrixDescriptor* descA =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:n
                                                         rowBytes:n * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor* descPiv =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:1
                                                          columns:n
                                                         rowBytes:n * sizeof(uint32_t)
                                                         dataType:MPSDataTypeUInt32];
                MPSMatrixDescriptor* descB =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:nrhs
                                                         rowBytes:nrhs * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:descA];
                MPSMatrix* matLU = [[MPSMatrix alloc] initWithBuffer:bufLU descriptor:descA];
                MPSMatrix* matPiv = [[MPSMatrix alloc] initWithBuffer:bufPiv descriptor:descPiv];
                MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:descB];
                MPSMatrix* matX = [[MPSMatrix alloc] initWithBuffer:bufX descriptor:descB];

                MPSMatrixDecompositionLU* lu =
                    [[MPSMatrixDecompositionLU alloc] initWithDevice:device rows:n columns:n];
                MPSMatrixSolveLU* solve =
                    [[MPSMatrixSolveLU alloc] initWithDevice:device
                                                   transpose:NO
                                                       order:n
                                      numberOfRightHandSides:nrhs];

                auto run_once = [&]() {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [lu encodeToCommandBuffer:cb
                                 sourceMatrix:matA
                                 resultMatrix:matLU
                                 pivotIndices:matPiv
                                       status:bufStatus];
                    [solve encodeToCommandBuffer:cb
                                    sourceMatrix:matLU
                             rightHandSideMatrix:matB
                                    pivotIndices:matPiv
                                  solutionMatrix:matX];
                    [cb commit];
                    [cb waitUntilCompleted];
                };
                for (int w = 0; w < warmup_heavy; ++w) run_once();
                std::vector<double> times;
                for (int it = 0; it < iters_heavy; ++it) {
                    auto t0 = Clock::now();
                    run_once();
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                double s = cross_hw::median_secs(times);
                double flops = 2.0 * double(n) * double(n) * double(n) / 3.0 +
                               2.0 * double(n) * double(n) * double(nrhs);
                return CellResult::ok(s * 1e3, flops / s / 1e9);
            });
            cross_hw::record_and_print(table, "dense_lu_2048", "f32", cell);
        }

        // 5-11: Explicitly unsupported in Apple MPSMatrix
        const std::pair<const char*, const char*> unsupported_mps[] = {
            {"dense_qr_2048",
             "Apple MPSMatrix provides Cholesky and LU decompositions, but has no QR factorization API"},
            {"blas1_dot_16m",
             "Apple MPSMatrix has no standalone BLAS-1 vector dot product kernel"},
            {"csr_spmv_3d_80",
             "Apple Metal / MPSMatrix has no GPU sparse matrix (CSR/BSR) SpMV API"},
            {"csr_spmm_2d_256_k32",
             "Apple Metal / MPSMatrix has no GPU sparse×dense SpMM API"},
            {"csr_spgemm_2d_128",
             "Apple Metal / MPSMatrix has no GPU sparse×sparse SpGEMM API"},
            {"sparse_cholesky_2d_128",
             "Apple Metal / MPSMatrix has no GPU sparse direct solver (Accelerate Sparse is CPU-only)"},
            {"pcg_jacobi_2d_256",
             "Apple Metal / MPSMatrix has no GPU sparse iterative Krylov solver API"},
        };
        for (const auto& [wid, reason] : unsupported_mps) {
            if (cli.should_run(wid)) {
                cross_hw::record_and_print(table, wid, "f32", CellResult::unsupported(reason));
            }
        }

        // 12. batched_gemm_4096x16
        if (cli.should_run("batched_gemm_4096x16")) {
            auto cell = guarded([&]() {
                const NSUInteger batch = 4096;
                const NSUInteger n = 16;
                auto a_h = cross_hw::make_batched_rect<float>(batch, n, n, 201);
                auto b_h = cross_hw::make_batched_rect<float>(batch, n, n, 307);
                id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                id<MTLBuffer> bufC = make_buf(nullptr, batch * n * n * sizeof(float));

                MPSMatrixDescriptor* desc =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                          columns:n
                                                         matrices:batch
                                                         rowBytes:n * sizeof(float)
                                                      matrixBytes:n * n * sizeof(float)
                                                         dataType:MPSDataTypeFloat32];
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
                MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc];
                MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:desc];

                MPSMatrixMultiplication* mul =
                    [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                      transposeLeft:NO
                                                     transposeRight:NO
                                                         resultRows:n
                                                      resultColumns:n
                                                    interiorColumns:n
                                                              alpha:1.0
                                                               beta:0.0];
                mul.batchSize = batch;

                auto run_once = [&]() {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [mul encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                    [cb commit];
                    [cb waitUntilCompleted];
                };
                run_once();
                std::vector<double> times;
                for (int it = 0; it < iters_fast; ++it) {
                    auto t0 = Clock::now();
                    run_once();
                    times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                double s = cross_hw::median_secs(times);
                return CellResult::ok(s * 1e3, (double(batch) * 2.0 * double(n) * double(n) *
                                                double(n)) /
                                                   s / 1e9);
            });
            cross_hw::record_and_print(table, "batched_gemm_4096x16", "f32", cell);
        }

        // All f64 workloads are unsupported on Metal / MPSMatrix
        for (const auto& wid : cross_hw::all_workload_ids()) {
            if (cli.should_run(wid)) {
                cross_hw::record_and_print(
                    table, wid, "f64",
                    CellResult::unsupported(
                        "Apple Metal GPU hardware and MPSMatrix do not support 64-bit floating-point (f64)"));
            }
        }
    }
}

// ============================================================================
// Mode 2: Native Apple Accelerate (CPU + AMX BLAS / LAPACK / Sparse, f32 & f64)
// ============================================================================
template <typename T>
struct AccelTraits;

template <>
struct AccelTraits<float> {
    static constexpr const char* prec = "f32";
    static constexpr double pcg_rtol = 1e-5;
    using SpMat = SparseMatrix_Float;
    using DnVec = DenseVector_Float;
    using DnMat = DenseMatrix_Float;

    static void gemm(int m, int n, int k, const float* a, const float* b, float* c) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, a, m, b, k, 0.0f, c,
                    m);
    }
    static void syrk(int n, int k, const float* a, float* c) {
        cblas_ssyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, 1.0f, a, n, 0.0f, c, n);
    }
    static float dot(int n, const float* x, const float* y) {
        return cblas_sdot(n, x, 1, y, 1);
    }
    static void potrf_potrs(int n, int nrhs, float* a, float* b) {
        char uplo = 'L';
        __LAPACK_int nn = n, nh = nrhs, info = 0;
        spotrf_(&uplo, &nn, a, &nn, &info);
        if (info != 0) throw std::runtime_error("spotrf_ failed");
        spotrs_(&uplo, &nn, &nh, a, &nn, b, &nn, &info);
        if (info != 0) throw std::runtime_error("spotrs_ failed");
    }
    static void getrf_getrs(int n, int nrhs, float* a, float* b, std::vector<__LAPACK_int>& piv) {
        char trans = 'N';
        __LAPACK_int nn = n, nh = nrhs, info = 0;
        sgetrf_(&nn, &nn, a, &nn, piv.data(), &info);
        if (info != 0) throw std::runtime_error("sgetrf_ failed");
        sgetrs_(&trans, &nn, &nh, a, &nn, piv.data(), b, &nn, &info);
        if (info != 0) throw std::runtime_error("sgetrs_ failed");
    }
    static void geqrf(int n, float* a, float* tau, std::vector<float>& work) {
        __LAPACK_int nn = n, lwork = -1, info = 0;
        float opt = 0.0f;
        sgeqrf_(&nn, &nn, a, &nn, tau, &opt, &lwork, &info);
        lwork = static_cast<__LAPACK_int>(opt);
        work.resize(static_cast<size_t>(lwork));
        sgeqrf_(&nn, &nn, a, &nn, tau, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("sgeqrf_ failed");
    }
    static void spmv(SpMat A, DnVec x, DnVec y) { SparseMultiply(A, x, y); }
    static void spmm(SpMat A, DnMat B, DnMat C) { SparseMultiply(A, B, C); }
    static void sp_cholesky(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Float L = SparseFactor(SparseFactorizationCholesky, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static int sp_pcg(SpMat A, DnVec b, DnVec x) {
        SparseCGOptions opts{};
        opts.rtol = pcg_rtol;
        opts.maxIterations = 500;
        SparseOpaquePreconditioner_Float P =
            SparseCreatePreconditioner(SparsePreconditionerDiagonal, A);
        SparseIterativeMethod method = SparseConjugateGradient(opts);
        SparseIterativeStatus_t st = SparseSolve(method, A, b, x, P);
        SparseCleanup(P);
        (void)st;
        return 0;
    }
};

template <>
struct AccelTraits<double> {
    static constexpr const char* prec = "f64";
    static constexpr double pcg_rtol = 1e-6;
    using SpMat = SparseMatrix_Double;
    using DnVec = DenseVector_Double;
    using DnMat = DenseMatrix_Double;

    static void gemm(int m, int n, int k, const double* a, const double* b, double* c) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, m, b, k, 0.0, c, m);
    }
    static void syrk(int n, int k, const double* a, double* c) {
        cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, 1.0, a, n, 0.0, c, n);
    }
    static double dot(int n, const double* x, const double* y) {
        return cblas_ddot(n, x, 1, y, 1);
    }
    static void potrf_potrs(int n, int nrhs, double* a, double* b) {
        char uplo = 'L';
        __LAPACK_int nn = n, nh = nrhs, info = 0;
        dpotrf_(&uplo, &nn, a, &nn, &info);
        if (info != 0) throw std::runtime_error("dpotrf_ failed");
        dpotrs_(&uplo, &nn, &nh, a, &nn, b, &nn, &info);
        if (info != 0) throw std::runtime_error("dpotrs_ failed");
    }
    static void getrf_getrs(int n, int nrhs, double* a, double* b, std::vector<__LAPACK_int>& piv) {
        char trans = 'N';
        __LAPACK_int nn = n, nh = nrhs, info = 0;
        dgetrf_(&nn, &nn, a, &nn, piv.data(), &info);
        if (info != 0) throw std::runtime_error("dgetrf_ failed");
        dgetrs_(&trans, &nn, &nh, a, &nn, piv.data(), b, &nn, &info);
        if (info != 0) throw std::runtime_error("dgetrs_ failed");
    }
    static void geqrf(int n, double* a, double* tau, std::vector<double>& work) {
        __LAPACK_int nn = n, lwork = -1, info = 0;
        double opt = 0.0;
        dgeqrf_(&nn, &nn, a, &nn, tau, &opt, &lwork, &info);
        lwork = static_cast<__LAPACK_int>(opt);
        work.resize(static_cast<size_t>(lwork));
        dgeqrf_(&nn, &nn, a, &nn, tau, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("dgeqrf_ failed");
    }
    static void spmv(SpMat A, DnVec x, DnVec y) { SparseMultiply(A, x, y); }
    static void spmm(SpMat A, DnMat B, DnMat C) { SparseMultiply(A, B, C); }
    static void sp_cholesky(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Double L = SparseFactor(SparseFactorizationCholesky, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static int sp_pcg(SpMat A, DnVec b, DnVec x) {
        SparseCGOptions opts{};
        opts.rtol = pcg_rtol;
        opts.maxIterations = 500;
        SparseOpaquePreconditioner_Double P =
            SparseCreatePreconditioner(SparsePreconditionerDiagonal, A);
        SparseIterativeMethod method = SparseConjugateGradient(opts);
        SparseIterativeStatus_t st = SparseSolve(method, A, b, x, P);
        SparseCleanup(P);
        (void)st;
        return 0;
    }
};

template <typename T>
static void run_accelerate_precision(const CliArgs& cli, ResultTable& table) {
    using Tr = AccelTraits<T>;
    using Clock = std::chrono::steady_clock;
    const std::string prec = Tr::prec;
    const int iters_heavy = 5;
    const int iters_fast = 7;

    // 1. dense_gemm_2048
    if (cli.should_run("dense_gemm_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a = cross_hw::make_nonsym_dense<T>(n, n, 11);
            auto b = cross_hw::make_nonsym_dense<T>(n, n, 22);
            std::vector<T> c(static_cast<size_t>(n) * n, static_cast<T>(0));
            Tr::gemm(n, n, n, a.data(), b.data(), c.data());
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::gemm(n, n, n, a.data(), b.data(), c.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_gemm_2048", prec, cell);
    }

    // 2. dense_syrk_2048
    if (cli.should_run("dense_syrk_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a = cross_hw::make_nonsym_dense<T>(n, n, 11);
            std::vector<T> c(static_cast<size_t>(n) * n, static_cast<T>(0));
            Tr::syrk(n, n, a.data(), c.data());
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::syrk(n, n, a.data(), c.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_syrk_2048", prec, cell);
    }

    // 3. dense_cholesky_2048
    if (cli.should_run("dense_cholesky_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048, nrhs = 32;
            auto a_src = cross_hw::make_spd_dense<T>(n);
            auto b_src = cross_hw::make_nonsym_dense<T>(n, nrhs, 33);
            auto a = a_src, b = b_src;
            Tr::potrf_potrs(n, nrhs, a.data(), b.data());
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                Tr::potrf_potrs(n, nrhs, a.data(), b.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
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
            const int n = 2048, nrhs = 32;
            auto a_src = cross_hw::make_diag_dom_dense<T>(n, 44);
            auto b_src = cross_hw::make_nonsym_dense<T>(n, nrhs, 55);
            auto a = a_src, b = b_src;
            std::vector<__LAPACK_int> piv(static_cast<size_t>(n));
            Tr::getrf_getrs(n, nrhs, a.data(), b.data(), piv);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                Tr::getrf_getrs(n, nrhs, a.data(), b.data(), piv);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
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
            auto a_src = cross_hw::make_nonsym_dense<T>(n, n, 66);
            auto a = a_src;
            std::vector<T> tau(static_cast<size_t>(n)), work;
            Tr::geqrf(n, a.data(), tau.data(), work);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                auto t0 = Clock::now();
                Tr::geqrf(n, a.data(), tau.data(), work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (4.0 * double(n) * double(n) * double(n) / 3.0) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_qr_2048", prec, cell);
    }

    // 6. blas1_dot_16m
    if (cli.should_run("blas1_dot_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x(n), y(n);
            for (int i = 0; i < n; ++i) {
                x[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 17));
                y[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 101));
            }
            volatile T sink = Tr::dot(n, x.data(), y.data());
            (void)sink;
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                sink = Tr::dot(n, x.data(), y.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (2.0 * double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_dot_16m", prec, cell);
    }

    // 7. csr_spmv_3d_80 (symmetric Poisson: CSR == CSC)
    if (cli.should_run("csr_spmv_3d_80")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_3d<T>(80, 80, 80, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<long> col_starts(rp.begin(), rp.end());
            std::vector<T> x(n), y(n, static_cast<T>(0));
            for (int i = 0; i < n; ++i)
                x[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 7));

            SparseMatrixStructure st{};
            st.rowCount = n;
            st.columnCount = n;
            st.columnStarts = col_starts.data();
            st.rowIndices = ci.data();
            st.attributes = SparseAttributes_t{};
            st.attributes.kind = SparseOrdinary;
            st.attributes.triangle = SparseLowerTriangle;
            st.blockSize = 1;
            typename Tr::SpMat A{st, vals.data()};
            typename Tr::DnVec vx{n, x.data()};
            typename Tr::DnVec vy{n, y.data()};

            Tr::spmv(A, vx, vy);
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                Tr::spmv(A, vx, vy);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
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
            std::vector<long> col_starts(rp.begin(), rp.end());
            auto b = cross_hw::make_nonsym_dense<T>(n, ncols, 88);
            std::vector<T> c(static_cast<size_t>(n) * ncols, static_cast<T>(0));

            SparseMatrixStructure st{};
            st.rowCount = n;
            st.columnCount = n;
            st.columnStarts = col_starts.data();
            st.rowIndices = ci.data();
            st.attributes = SparseAttributes_t{};
            st.attributes.kind = SparseOrdinary;
            st.attributes.triangle = SparseLowerTriangle;
            st.blockSize = 1;
            typename Tr::SpMat A{st, vals.data()};
            typename Tr::DnMat mB{n, ncols, n, SparseAttributes_t{}, b.data()};
            typename Tr::DnMat mC{n, ncols, n, SparseAttributes_t{}, c.data()};

            Tr::spmm(A, mB, mC);
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                Tr::spmm(A, mB, mC);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(nnz) * double(ncols)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "csr_spmm_2d_256_k32", prec, cell);
    }

    // 9. csr_spgemm_2d_128 -> Unsupported in Apple Accelerate Sparse
    if (cli.should_run("csr_spgemm_2d_128")) {
        cross_hw::record_and_print(
            table, "csr_spgemm_2d_128", prec,
            CellResult::unsupported(
                "Apple Accelerate Sparse Solvers framework does not provide a sparse×sparse SpGEMM API"));
    }

    // 10. sparse_cholesky_2d_128 (SparseFactor Cholesky + SparseSolve on lower triangle)
    if (cli.should_run("sparse_cholesky_2d_128")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(128, 0.1, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            std::vector<long> col_starts(n + 1, 0);
            std::vector<int> row_idx;
            std::vector<T> tri_vals;
            for (int col = 0; col < n; ++col) {
                col_starts[col] = static_cast<long>(row_idx.size());
                for (int k = rp[col]; k < rp[col + 1]; ++k) {
                    if (ci[k] >= col) {
                        row_idx.push_back(ci[k]);
                        tri_vals.push_back(vals[k]);
                    }
                }
            }
            col_starts[n] = static_cast<long>(row_idx.size());

            std::vector<T> b(n), x(n, static_cast<T>(0));
            for (int i = 0; i < n; ++i)
                b[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 99));

            SparseMatrixStructure st{};
            st.rowCount = n;
            st.columnCount = n;
            st.columnStarts = col_starts.data();
            st.rowIndices = row_idx.data();
            st.attributes = SparseAttributes_t{};
            st.attributes.kind = SparseSymmetric;
            st.attributes.triangle = SparseLowerTriangle;
            st.blockSize = 1;
            typename Tr::SpMat A{st, tri_vals.data()};
            typename Tr::DnVec vb{n, b.data()};
            typename Tr::DnVec vx{n, x.data()};

            Tr::sp_cholesky(A, vb, vx);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::sp_cholesky(A, vb, vx);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "sparse_cholesky_2d_128", prec, cell);
    }

    // 11. pcg_jacobi_2d_256
    if (cli.should_run("pcg_jacobi_2d_256")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(256, 1e-2, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            std::vector<long> col_starts(n + 1, 0);
            std::vector<int> row_idx;
            std::vector<T> tri_vals;
            for (int col = 0; col < n; ++col) {
                col_starts[col] = static_cast<long>(row_idx.size());
                for (int k = rp[col]; k < rp[col + 1]; ++k) {
                    if (ci[k] >= col) {
                        row_idx.push_back(ci[k]);
                        tri_vals.push_back(vals[k]);
                    }
                }
            }
            col_starts[n] = static_cast<long>(row_idx.size());

            std::vector<T> b(n), x(n, static_cast<T>(0));
            for (int i = 0; i < n; ++i)
                b[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 123));

            SparseMatrixStructure st{};
            st.rowCount = n;
            st.columnCount = n;
            st.columnStarts = col_starts.data();
            st.rowIndices = row_idx.data();
            st.attributes = SparseAttributes_t{};
            st.attributes.kind = SparseSymmetric;
            st.attributes.triangle = SparseLowerTriangle;
            st.blockSize = 1;
            typename Tr::SpMat A{st, tri_vals.data()};
            typename Tr::DnVec vb{n, b.data()};
            typename Tr::DnVec vx{n, x.data()};

            Tr::sp_pcg(A, vb, vx);
            std::vector<double> times;
            for (int it = 0; it < 3; ++it) {
                std::fill(x.begin(), x.end(), static_cast<T>(0));
                auto t0 = Clock::now();
                Tr::sp_pcg(A, vb, vx);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "pcg_jacobi_2d_256", prec, cell);
    }

    // 12. batched_gemm_4096x16 (loop of cblas_sgemm/dgemm; Accelerate has no batched GEMM API)
    if (cli.should_run("batched_gemm_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096;
            const int n = 16;
            const size_t stride = static_cast<size_t>(n) * n;
            auto a = cross_hw::make_batched_rect<T>(batch, n, n, 201);
            auto b = cross_hw::make_batched_rect<T>(batch, n, n, 307);
            std::vector<T> c(static_cast<size_t>(batch) * stride, static_cast<T>(0));

            auto run_once = [&]() {
                for (int k = 0; k < batch; ++k) {
                    Tr::gemm(n, n, n, a.data() + k * stride, b.data() + k * stride,
                             c.data() + k * stride);
                }
            };
            run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                run_once();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(batch) * 2.0 * double(n) * double(n) *
                                            double(n)) /
                                               s / 1e9,
                                  std::nullopt, std::nullopt, "looped cblas_gemm (AMX/CPU)");
        });
        cross_hw::record_and_print(table, "batched_gemm_4096x16", prec, cell);
    }
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);
    if (cli.mode.empty()) cli.mode = "mps";

    ResultTable table;
    if (cli.mode == "accelerate") {
        std::printf("=== Native Apple Accelerate baseline (CPU + AMX BLAS/LAPACK/Sparse) ===\n");
        run_accelerate_precision<float>(cli, table);
        run_accelerate_precision<double>(cli, table);
        cross_hw::write_json_result(cli.json_path, "native_accelerate",
                                    "Native Apple Accelerate (AMX/CPU BLAS/LAPACK/Sparse)",
                                    "native", "cpu", "accelerate", table);
    } else {
        run_mps_gpu(cli, table);
        cross_hw::write_json_result(cli.json_path, "native_mps",
                                    "Native Apple MPSMatrix (Metal GPU)", "native", "gpu", "mps",
                                    table);
    }
    return 0;
}
