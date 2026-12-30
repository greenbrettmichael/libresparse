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

static inline uint16_t f32_to_f16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// ============================================================================
// Mode 1: Native Apple Metal Performance Shaders (MPSMatrix — GPU, f32 only)
// ============================================================================
static void run_mps_gpu(const CliArgs& cli, ResultTable& table) {
    using Clock = std::chrono::steady_clock;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            for (const auto& wid : cross_hw::suite_workload_ids(cli.suite)) {
                if (!cli.should_run(wid)) continue;
                cross_hw::record_and_print(table, wid, "f32",
                                           CellResult::unavailable("No Metal GPU device available"));
                cross_hw::record_and_print(table, wid, "f64",
                                           CellResult::unsupported("Apple Metal / MPSMatrix does not support f64"));
            }
            return;
        }
        std::printf("=== Native Apple MPSMatrix baseline (Metal GPU, suite=%s) on %s ===\n",
                    cli.suite.c_str(), device.name.UTF8String);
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

        if (cli.run_core()) {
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
        }

        if (cli.run_deep()) {
            // blas2_gemv_4096
            if (cli.should_run("blas2_gemv_4096")) {
                auto cell = guarded([&]() {
                    const NSUInteger n = 4096;
                    auto a_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 7), n, n);
                    auto x_h = cross_hw::make_nonsym_dense<float>(n, 1, 8);
                    id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                    id<MTLBuffer> bufX = make_buf(x_h.data(), x_h.size() * sizeof(float));
                    id<MTLBuffer> bufY = make_buf(nullptr, n * sizeof(float));

                    MPSMatrixDescriptor* descA =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                              columns:n
                                                             rowBytes:n * sizeof(float)
                                                             dataType:MPSDataTypeFloat32];
                    MPSVectorDescriptor* descV =
                        [MPSVectorDescriptor vectorDescriptorWithLength:n
                                                              dataType:MPSDataTypeFloat32];
                    MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:descA];
                    MPSVector* vecX = [[MPSVector alloc] initWithBuffer:bufX descriptor:descV];
                    MPSVector* vecY = [[MPSVector alloc] initWithBuffer:bufY descriptor:descV];
                    MPSMatrixVectorMultiplication* gemv =
                        [[MPSMatrixVectorMultiplication alloc] initWithDevice:device
                                                                    transpose:NO
                                                                         rows:n
                                                                      columns:n
                                                                        alpha:1.0
                                                                         beta:0.0];
                    auto run_once = [&]() {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        [gemv encodeToCommandBuffer:cb
                                        inputMatrix:matA
                                        inputVector:vecX
                                       resultVector:vecY];
                        [cb commit];
                        [cb waitUntilCompleted];
                    };
                    for (int w = 0; w < warmup_heavy; ++w) run_once();
                    std::vector<double> times;
                    for (int it = 0; it < iters_fast; ++it) {
                        auto t0 = Clock::now();
                        run_once();
                        times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                    }
                    double s = cross_hw::median_secs(times);
                    return CellResult::ok(s * 1e3, std::nullopt,
                                          (double(size_t(n) * n + 2 * n) * sizeof(float)) / s / 1e9);
                });
                cross_hw::record_and_print(table, "blas2_gemv_4096", "f32", cell);
            }

            // blas3_trsm_2048
            if (cli.should_run("blas3_trsm_2048")) {
                auto cell = guarded([&]() {
                    const NSUInteger n = 2048;
                    auto a_h = col_to_row(cross_hw::make_diag_dom_dense<float>(n, 11), n, n);
                    auto b_h = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 12), n, n);
                    id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                    id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                    id<MTLBuffer> bufX = make_buf(nullptr, n * n * sizeof(float));
                    MPSMatrixDescriptor* desc =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                              columns:n
                                                             rowBytes:n * sizeof(float)
                                                             dataType:MPSDataTypeFloat32];
                    MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
                    MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc];
                    MPSMatrix* matX = [[MPSMatrix alloc] initWithBuffer:bufX descriptor:desc];
                    MPSMatrixSolveTriangular* trsm =
                        [[MPSMatrixSolveTriangular alloc] initWithDevice:device
                                                                   right:NO
                                                                   upper:NO
                                                               transpose:NO
                                                                    unit:NO
                                                                   order:n
                                                  numberOfRightHandSides:n
                                                                   alpha:1.0];
                    auto run_once = [&]() {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        [trsm encodeToCommandBuffer:cb
                                       sourceMatrix:matA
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
                    return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
                });
                cross_hw::record_and_print(table, "blas3_trsm_2048", "f32", cell);
            }

            // blas3_gemm_view_1024 (strided submatrix via left/right/resultMatrixOrigin)
            if (cli.should_run("blas3_gemm_view_1024")) {
                auto cell = guarded([&]() {
                    const NSUInteger big = 1536, n = 1024;
                    auto a_h = col_to_row(cross_hw::make_nonsym_dense<float>(big, big, 15), big, big);
                    auto b_h = col_to_row(cross_hw::make_nonsym_dense<float>(big, big, 16), big, big);
                    id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(float));
                    id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(float));
                    id<MTLBuffer> bufC = make_buf(nullptr, big * big * sizeof(float));
                    MPSMatrixDescriptor* desc =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:big
                                                              columns:big
                                                             rowBytes:big * sizeof(float)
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
                    gemm.leftMatrixOrigin = MTLOriginMake(128, 128, 0);
                    gemm.rightMatrixOrigin = MTLOriginMake(128, 128, 0);
                    gemm.resultMatrixOrigin = MTLOriginMake(128, 128, 0);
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
                cross_hw::record_and_print(table, "blas3_gemm_view_1024", "f32", cell);
            }

            // tc_gemm_f16_2048 (FP16 inputs -> FP32 output via MPSMatrixMultiplication)
            if (cli.should_run("tc_gemm_f16_2048")) {
                auto cell = guarded([&]() {
                    const NSUInteger n = 2048;
                    auto a_f = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 81), n, n);
                    auto b_f = col_to_row(cross_hw::make_nonsym_dense<float>(n, n, 82), n, n);
                    std::vector<uint16_t> a_h(a_f.size()), b_h(b_f.size());
                    for (size_t i = 0; i < a_f.size(); ++i) {
                        a_h[i] = f32_to_f16_bits(a_f[i]);
                        b_h[i] = f32_to_f16_bits(b_f[i]);
                    }
                    id<MTLBuffer> bufA = make_buf(a_h.data(), a_h.size() * sizeof(uint16_t));
                    id<MTLBuffer> bufB = make_buf(b_h.data(), b_h.size() * sizeof(uint16_t));
                    id<MTLBuffer> bufC = make_buf(nullptr, n * n * sizeof(float));
                    MPSMatrixDescriptor* desc16 =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                              columns:n
                                                             rowBytes:n * sizeof(uint16_t)
                                                             dataType:MPSDataTypeFloat16];
                    MPSMatrixDescriptor* desc32 =
                        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                              columns:n
                                                             rowBytes:n * sizeof(float)
                                                             dataType:MPSDataTypeFloat32];
                    MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc16];
                    MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc16];
                    MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:desc32];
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
                cross_hw::record_and_print(table, "tc_gemm_f16_2048", "f32", cell);
            }

            cross_hw::fill_unrecorded_deep_unsupported(
                cli, table, "f32",
                "Apple Metal / MPSMatrix has no equivalent GPU kernel for this deep workload");
        }

        // All f64 workloads are unsupported on Metal / MPSMatrix
        for (const auto& wid : cross_hw::suite_workload_ids(cli.suite)) {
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
    static void gemm_lda(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                         float* c, int ldc) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, a, lda, b, ldb, 0.0f,
                    c, ldc);
    }
    static void gemv(int m, int n, const float* a, const float* x, float* y) {
        cblas_sgemv(CblasColMajor, CblasNoTrans, m, n, 1.0f, a, m, x, 1, 0.0f, y, 1);
    }
    static void trsm(int m, int n, const float* a, float* b) {
        cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, m, n, 1.0f, a,
                    m, b, m);
    }
    static void syrk(int n, int k, const float* a, float* c) {
        cblas_ssyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, 1.0f, a, n, 0.0f, c, n);
    }
    static float dot(int n, const float* x, const float* y) {
        return cblas_sdot(n, x, 1, y, 1);
    }
    static void axpy(int n, float alpha, const float* x, float* y) {
        cblas_saxpy(n, alpha, x, 1, y, 1);
    }
    static float nrm2(int n, const float* x) { return cblas_snrm2(n, x, 1); }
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
    static void sytrf_sytrs(int n, int nrhs, float* a, float* b, std::vector<__LAPACK_int>& piv,
                            std::vector<float>& work) {
        char uplo = 'L';
        __LAPACK_int nn = n, nh = nrhs, lwork = -1, info = 0;
        float opt = 0.0f;
        ssytrf_(&uplo, &nn, a, &nn, piv.data(), &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        ssytrf_(&uplo, &nn, a, &nn, piv.data(), work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("ssytrf_ failed");
        ssytrs_(&uplo, &nn, &nh, a, &nn, piv.data(), b, &nn, &info);
        if (info != 0) throw std::runtime_error("ssytrs_ failed");
    }
    static void geqp3(int m, int n, float* a, std::vector<__LAPACK_int>& jpvt, float* tau,
                      std::vector<float>& work) {
        __LAPACK_int mm = m, nn = n, lwork = -1, info = 0;
        float opt = 0.0f;
        sgeqp3_(&mm, &nn, a, &mm, jpvt.data(), tau, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        sgeqp3_(&mm, &nn, a, &mm, jpvt.data(), tau, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("sgeqp3_ failed");
    }
    static void gelsd(int m, int n, int nrhs, float* a, float* b, float* s,
                      std::vector<float>& work, std::vector<__LAPACK_int>& iwork) {
        __LAPACK_int mm = m, nn = n, nh = nrhs, rank = 0, lwork = -1, info = 0;
        float rcond = -1.0f, opt = 0.0f;
        __LAPACK_int iopt = 0;
        sgelsd_(&mm, &nn, &nh, a, &mm, b, &mm, s, &rcond, &rank, &opt, &lwork, &iopt, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(std::max<__LAPACK_int>(1, iopt)));
        sgelsd_(&mm, &nn, &nh, a, &mm, b, &mm, s, &rcond, &rank, work.data(), &lwork, iwork.data(),
                &info);
        if (info != 0) throw std::runtime_error("sgelsd_ failed");
    }
    static void syevd(int n, float* a, float* w, std::vector<float>& work,
                      std::vector<__LAPACK_int>& iwork) {
        char jobz = 'V', uplo = 'L';
        __LAPACK_int nn = n, lwork = -1, liwork = -1, info = 0;
        float opt = 0.0f;
        __LAPACK_int iopt = 0;
        ssyevd_(&jobz, &uplo, &nn, a, &nn, w, &opt, &lwork, &iopt, &liwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        liwork = std::max<__LAPACK_int>(1, iopt);
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(liwork));
        ssyevd_(&jobz, &uplo, &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) throw std::runtime_error("ssyevd_ failed");
    }
    static void sygvd(int n, float* a, float* b, float* w, std::vector<float>& work,
                      std::vector<__LAPACK_int>& iwork) {
        char jobz = 'V', uplo = 'L';
        __LAPACK_int itype = 1, nn = n, lwork = -1, liwork = -1, info = 0;
        float opt = 0.0f;
        __LAPACK_int iopt = 0;
        ssygvd_(&itype, &jobz, &uplo, &nn, a, &nn, b, &nn, w, &opt, &lwork, &iopt, &liwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        liwork = std::max<__LAPACK_int>(1, iopt);
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(liwork));
        ssygvd_(&itype, &jobz, &uplo, &nn, a, &nn, b, &nn, w, work.data(), &lwork, iwork.data(),
                &liwork, &info);
        if (info != 0) throw std::runtime_error("ssygvd_ failed");
    }
    static void gesvd(int n, float* a, float* s, float* u, float* vt, std::vector<float>& work) {
        char job = 'S';
        __LAPACK_int nn = n, lwork = -1, info = 0;
        float opt = 0.0f;
        sgesvd_(&job, &job, &nn, &nn, a, &nn, s, u, &nn, vt, &nn, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        sgesvd_(&job, &job, &nn, &nn, a, &nn, s, u, &nn, vt, &nn, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("sgesvd_ failed");
    }
    static void gees(int n, float* a, float* wr, float* wi, float* vs, std::vector<float>& work) {
        char jobvs = 'V', sort = 'N';
        __LAPACK_int nn = n, sdim = 0, lwork = -1, info = 0;
        float opt = 0.0f;
        sgees_(&jobvs, &sort, nullptr, &nn, a, &nn, &sdim, wr, wi, vs, &nn, &opt, &lwork, nullptr,
               &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        sgees_(&jobvs, &sort, nullptr, &nn, a, &nn, &sdim, wr, wi, vs, &nn, work.data(), &lwork,
               nullptr, &info);
        if (info != 0) throw std::runtime_error("sgees_ failed");
    }
    static void geev(int n, float* a, float* wr, float* wi, float* vr, std::vector<float>& work) {
        char jobvl = 'N', jobvr = 'V';
        __LAPACK_int nn = n, ldvl = 1, lwork = -1, info = 0;
        float opt = 0.0f, vl_dummy = 0.0f;
        sgeev_(&jobvl, &jobvr, &nn, a, &nn, wr, wi, &vl_dummy, &ldvl, vr, &nn, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        sgeev_(&jobvl, &jobvr, &nn, a, &nn, wr, wi, &vl_dummy, &ldvl, vr, &nn, work.data(), &lwork,
               &info);
        if (info != 0) throw std::runtime_error("sgeev_ failed");
    }
    static void spmv(SpMat A, DnVec x, DnVec y) { SparseMultiply(A, x, y); }
    static void spmm(SpMat A, DnMat B, DnMat C) { SparseMultiply(A, B, C); }
    static void sp_cholesky(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Float L = SparseFactor(SparseFactorizationCholesky, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static void sp_ldlt(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Float L = SparseFactor(SparseFactorizationLDLT, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static void sp_qr(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Float F = SparseFactor(SparseFactorizationQR, A);
        SparseSolve(F, b, x);
        SparseCleanup(F);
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
    static void gemm_lda(int m, int n, int k, const double* a, int lda, const double* b, int ldb,
                         double* c, int ldc) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, lda, b, ldb, 0.0, c,
                    ldc);
    }
    static void gemv(int m, int n, const double* a, const double* x, double* y) {
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, n, 1.0, a, m, x, 1, 0.0, y, 1);
    }
    static void trsm(int m, int n, const double* a, double* b) {
        cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, m, n, 1.0, a,
                    m, b, m);
    }
    static void syrk(int n, int k, const double* a, double* c) {
        cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, 1.0, a, n, 0.0, c, n);
    }
    static double dot(int n, const double* x, const double* y) {
        return cblas_ddot(n, x, 1, y, 1);
    }
    static void axpy(int n, double alpha, const double* x, double* y) {
        cblas_daxpy(n, alpha, x, 1, y, 1);
    }
    static double nrm2(int n, const double* x) { return cblas_dnrm2(n, x, 1); }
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
    static void sytrf_sytrs(int n, int nrhs, double* a, double* b, std::vector<__LAPACK_int>& piv,
                            std::vector<double>& work) {
        char uplo = 'L';
        __LAPACK_int nn = n, nh = nrhs, lwork = -1, info = 0;
        double opt = 0.0;
        dsytrf_(&uplo, &nn, a, &nn, piv.data(), &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        dsytrf_(&uplo, &nn, a, &nn, piv.data(), work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("dsytrf_ failed");
        dsytrs_(&uplo, &nn, &nh, a, &nn, piv.data(), b, &nn, &info);
        if (info != 0) throw std::runtime_error("dsytrs_ failed");
    }
    static void geqp3(int m, int n, double* a, std::vector<__LAPACK_int>& jpvt, double* tau,
                      std::vector<double>& work) {
        __LAPACK_int mm = m, nn = n, lwork = -1, info = 0;
        double opt = 0.0;
        dgeqp3_(&mm, &nn, a, &mm, jpvt.data(), tau, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        dgeqp3_(&mm, &nn, a, &mm, jpvt.data(), tau, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("dgeqp3_ failed");
    }
    static void gelsd(int m, int n, int nrhs, double* a, double* b, double* s,
                      std::vector<double>& work, std::vector<__LAPACK_int>& iwork) {
        __LAPACK_int mm = m, nn = n, nh = nrhs, rank = 0, lwork = -1, info = 0;
        double rcond = -1.0, opt = 0.0;
        __LAPACK_int iopt = 0;
        dgelsd_(&mm, &nn, &nh, a, &mm, b, &mm, s, &rcond, &rank, &opt, &lwork, &iopt, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(std::max<__LAPACK_int>(1, iopt)));
        dgelsd_(&mm, &nn, &nh, a, &mm, b, &mm, s, &rcond, &rank, work.data(), &lwork, iwork.data(),
                &info);
        if (info != 0) throw std::runtime_error("dgelsd_ failed");
    }
    static void syevd(int n, double* a, double* w, std::vector<double>& work,
                      std::vector<__LAPACK_int>& iwork) {
        char jobz = 'V', uplo = 'L';
        __LAPACK_int nn = n, lwork = -1, liwork = -1, info = 0;
        double opt = 0.0;
        __LAPACK_int iopt = 0;
        dsyevd_(&jobz, &uplo, &nn, a, &nn, w, &opt, &lwork, &iopt, &liwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        liwork = std::max<__LAPACK_int>(1, iopt);
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(liwork));
        dsyevd_(&jobz, &uplo, &nn, a, &nn, w, work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) throw std::runtime_error("dsyevd_ failed");
    }
    static void sygvd(int n, double* a, double* b, double* w, std::vector<double>& work,
                      std::vector<__LAPACK_int>& iwork) {
        char jobz = 'V', uplo = 'L';
        __LAPACK_int itype = 1, nn = n, lwork = -1, liwork = -1, info = 0;
        double opt = 0.0;
        __LAPACK_int iopt = 0;
        dsygvd_(&itype, &jobz, &uplo, &nn, a, &nn, b, &nn, w, &opt, &lwork, &iopt, &liwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        liwork = std::max<__LAPACK_int>(1, iopt);
        work.resize(static_cast<size_t>(lwork));
        iwork.resize(static_cast<size_t>(liwork));
        dsygvd_(&itype, &jobz, &uplo, &nn, a, &nn, b, &nn, w, work.data(), &lwork, iwork.data(),
                &liwork, &info);
        if (info != 0) throw std::runtime_error("dsygvd_ failed");
    }
    static void gesvd(int n, double* a, double* s, double* u, double* vt,
                      std::vector<double>& work) {
        char job = 'S';
        __LAPACK_int nn = n, lwork = -1, info = 0;
        double opt = 0.0;
        dgesvd_(&job, &job, &nn, &nn, a, &nn, s, u, &nn, vt, &nn, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        dgesvd_(&job, &job, &nn, &nn, a, &nn, s, u, &nn, vt, &nn, work.data(), &lwork, &info);
        if (info != 0) throw std::runtime_error("dgesvd_ failed");
    }
    static void gees(int n, double* a, double* wr, double* wi, double* vs,
                     std::vector<double>& work) {
        char jobvs = 'V', sort = 'N';
        __LAPACK_int nn = n, sdim = 0, lwork = -1, info = 0;
        double opt = 0.0;
        dgees_(&jobvs, &sort, nullptr, &nn, a, &nn, &sdim, wr, wi, vs, &nn, &opt, &lwork, nullptr,
               &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        dgees_(&jobvs, &sort, nullptr, &nn, a, &nn, &sdim, wr, wi, vs, &nn, work.data(), &lwork,
               nullptr, &info);
        if (info != 0) throw std::runtime_error("dgees_ failed");
    }
    static void geev(int n, double* a, double* wr, double* wi, double* vr,
                     std::vector<double>& work) {
        char jobvl = 'N', jobvr = 'V';
        __LAPACK_int nn = n, ldvl = 1, lwork = -1, info = 0;
        double opt = 0.0, vl_dummy = 0.0;
        dgeev_(&jobvl, &jobvr, &nn, a, &nn, wr, wi, &vl_dummy, &ldvl, vr, &nn, &opt, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(opt));
        work.resize(static_cast<size_t>(lwork));
        dgeev_(&jobvl, &jobvr, &nn, a, &nn, wr, wi, &vl_dummy, &ldvl, vr, &nn, work.data(), &lwork,
               &info);
        if (info != 0) throw std::runtime_error("dgeev_ failed");
    }
    static void spmv(SpMat A, DnVec x, DnVec y) { SparseMultiply(A, x, y); }
    static void spmm(SpMat A, DnMat B, DnMat C) { SparseMultiply(A, B, C); }
    static void sp_cholesky(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Double L = SparseFactor(SparseFactorizationCholesky, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static void sp_ldlt(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Double L = SparseFactor(SparseFactorizationLDLT, A);
        SparseSolve(L, b, x);
        SparseCleanup(L);
    }
    static void sp_qr(SpMat A, DnVec b, DnVec x) {
        SparseOpaqueFactorization_Double F = SparseFactor(SparseFactorizationQR, A);
        SparseSolve(F, b, x);
        SparseCleanup(F);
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
    if (!cli.run_core()) return;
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

template <typename T>
static void run_accelerate_deep_precision(const CliArgs& cli, ResultTable& table) {
    if (!cli.run_deep()) return;
    using Tr = AccelTraits<T>;
    using Clock = std::chrono::steady_clock;
    const std::string prec = Tr::prec;
    const int iters_fast = 7;
    const int iters_heavy = 5;
    const int iters_slow = 3;

    // 1. blas1_axpy_16m
    if (cli.should_run("blas1_axpy_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x(n), y(n);
            for (int i = 0; i < n; ++i) {
                x[i] = static_cast<T>((i % 97) * 0.01);
                y[i] = static_cast<T>((i % 89) * 0.01);
            }
            const T alpha = static_cast<T>(1.25);
            Tr::axpy(n, alpha, x.data(), y.data());
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                Tr::axpy(n, alpha, x.data(), y.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (3.0 * double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_axpy_16m", prec, cell);
    }

    // 2. blas1_nrm2_16m
    if (cli.should_run("blas1_nrm2_16m")) {
        auto cell = guarded([&]() {
            const int n = 16777216;
            std::vector<T> x(n);
            for (int i = 0; i < n; ++i) x[i] = static_cast<T>((i % 97) * 0.01);
            volatile T sink = Tr::nrm2(n, x.data());
            (void)sink;
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                sink = Tr::nrm2(n, x.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_nrm2_16m", prec, cell);
    }

    // 3. blas2_gemv_4096
    if (cli.should_run("blas2_gemv_4096")) {
        auto cell = guarded([&]() {
            const int n = 4096;
            auto a = cross_hw::make_nonsym_dense<T>(n, n, 7);
            auto x = cross_hw::make_nonsym_dense<T>(n, 1, 8);
            std::vector<T> y(n, static_cast<T>(0));
            Tr::gemv(n, n, a.data(), x.data(), y.data());
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                Tr::gemv(n, n, a.data(), x.data(), y.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt,
                                  (double(size_t(n) * n + 2 * n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas2_gemv_4096", prec, cell);
    }

    // 4. blas3_trsm_2048
    if (cli.should_run("blas3_trsm_2048")) {
        auto cell = guarded([&]() {
            const int n = 2048;
            auto a = cross_hw::make_diag_dom_dense<T>(n, 11);
            auto b_src = cross_hw::make_nonsym_dense<T>(n, n, 12);
            auto b = b_src;
            Tr::trsm(n, n, a.data(), b.data());
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                b = b_src;
                auto t0 = Clock::now();
                Tr::trsm(n, n, a.data(), b.data());
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas3_trsm_2048", prec, cell);
    }

    // 5. blas3_gemm_view_1024
    if (cli.should_run("blas3_gemm_view_1024")) {
        auto cell = guarded([&]() {
            const int big = 1536, n = 1024;
            const size_t off = 128 + static_cast<size_t>(128) * big;
            auto a = cross_hw::make_nonsym_dense<T>(big, big, 15);
            auto b = cross_hw::make_nonsym_dense<T>(big, big, 16);
            std::vector<T> c(static_cast<size_t>(big) * big, static_cast<T>(0));
            Tr::gemm_lda(n, n, n, a.data() + off, big, b.data() + off, big, c.data() + off, big);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::gemm_lda(n, n, n, a.data() + off, big, b.data() + off, big, c.data() + off, big);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas3_gemm_view_1024", prec, cell);
    }

    // 9. dense_ldlt_1024
    if (cli.should_run("dense_ldlt_1024")) {
        auto cell = guarded([&]() {
            const int n = 1024, nrhs = 16;
            auto a_src = cross_hw::make_sym_indef_dense<T>(n, 31);
            auto b_src = cross_hw::make_nonsym_dense<T>(n, nrhs, 32);
            auto a = a_src, b = b_src;
            std::vector<__LAPACK_int> piv(static_cast<size_t>(n));
            std::vector<T> work;
            Tr::sytrf_sytrs(n, nrhs, a.data(), b.data(), piv, work);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                Tr::sytrf_sytrs(n, nrhs, a.data(), b.data(), piv, work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_ldlt_1024", prec, cell);
    }

    // 10. dense_geqp3_512
    if (cli.should_run("dense_geqp3_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_src = cross_hw::make_nonsym_dense<T>(n, n, 35);
            auto a = a_src;
            std::vector<__LAPACK_int> jpvt(static_cast<size_t>(n), 0);
            std::vector<T> tau(static_cast<size_t>(n)), work;
            Tr::geqp3(n, n, a.data(), jpvt, tau.data(), work);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                std::fill(jpvt.begin(), jpvt.end(), 0);
                auto t0 = Clock::now();
                Tr::geqp3(n, n, a.data(), jpvt, tau.data(), work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_geqp3_512", prec, cell);
    }

    // 12. dense_gelsd_512
    if (cli.should_run("dense_gelsd_512")) {
        auto cell = guarded([&]() {
            const int m = 512, n = 256, nrhs = 16;
            auto a_src = cross_hw::make_nonsym_dense<T>(m, n, 37);
            auto b_src = cross_hw::make_nonsym_dense<T>(m, nrhs, 38);
            auto a = a_src, b = b_src;
            std::vector<T> s(static_cast<size_t>(n)), work;
            std::vector<__LAPACK_int> iwork;
            Tr::gelsd(m, n, nrhs, a.data(), b.data(), s.data(), work, iwork);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                Tr::gelsd(m, n, nrhs, a.data(), b.data(), s.data(), work, iwork);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_gelsd_512", prec, cell);
    }

    // 13. dense_syevd_512
    if (cli.should_run("dense_syevd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_src = cross_hw::make_spd_dense<T>(n);
            auto a = a_src;
            std::vector<T> w(static_cast<size_t>(n)), work;
            std::vector<__LAPACK_int> iwork;
            Tr::syevd(n, a.data(), w.data(), work, iwork);
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) {
                a = a_src;
                auto t0 = Clock::now();
                Tr::syevd(n, a.data(), w.data(), work, iwork);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_syevd_512", prec, cell);
    }

    // 14. dense_sygvd_512
    if (cli.should_run("dense_sygvd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_src = cross_hw::make_spd_dense<T>(n);
            auto a = a_src, b = a_src;
            std::vector<T> w(static_cast<size_t>(n)), work;
            std::vector<__LAPACK_int> iwork;
            Tr::sygvd(n, a.data(), b.data(), w.data(), work, iwork);
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) {
                a = a_src;
                b = a_src;
                auto t0 = Clock::now();
                Tr::sygvd(n, a.data(), b.data(), w.data(), work, iwork);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_sygvd_512", prec, cell);
    }

    // 15. dense_gesvd_512
    if (cli.should_run("dense_gesvd_512")) {
        auto cell = guarded([&]() {
            const int n = 512;
            auto a_src = cross_hw::make_nonsym_dense<T>(n, n, 41);
            auto a = a_src;
            std::vector<T> s(static_cast<size_t>(n)), u(static_cast<size_t>(n) * n),
                vt(static_cast<size_t>(n) * n), work;
            Tr::gesvd(n, a.data(), s.data(), u.data(), vt.data(), work);
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) {
                a = a_src;
                auto t0 = Clock::now();
                Tr::gesvd(n, a.data(), s.data(), u.data(), vt.data(), work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_gesvd_512", prec, cell);
    }

    // 16. dense_gees_256
    if (cli.should_run("dense_gees_256")) {
        auto cell = guarded([&]() {
            const int n = 256;
            auto a_src = cross_hw::make_nonsym_dense<T>(n, n, 43);
            auto a = a_src;
            std::vector<T> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n)),
                vs(static_cast<size_t>(n) * n), work;
            Tr::gees(n, a.data(), wr.data(), wi.data(), vs.data(), work);
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) {
                a = a_src;
                auto t0 = Clock::now();
                Tr::gees(n, a.data(), wr.data(), wi.data(), vs.data(), work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_gees_256", prec, cell);
    }

    // 17. dense_geev_256
    if (cli.should_run("dense_geev_256")) {
        auto cell = guarded([&]() {
            const int n = 256;
            auto a_src = cross_hw::make_nonsym_dense<T>(n, n, 44);
            auto a = a_src;
            std::vector<T> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n)),
                vr(static_cast<size_t>(n) * n), work;
            Tr::geev(n, a.data(), wr.data(), wi.data(), vr.data(), work);
            std::vector<double> times;
            for (int it = 0; it < iters_slow; ++it) {
                a = a_src;
                auto t0 = Clock::now();
                Tr::geev(n, a.data(), wr.data(), wi.data(), vr.data(), work);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "dense_geev_256", prec, cell);
    }

    // 18. batched_cholesky_4096x16 (looped LAPACK potrf+potrs)
    if (cli.should_run("batched_cholesky_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096, n = 16, nrhs = 4;
            const size_t sa = static_cast<size_t>(n) * n;
            const size_t sb = static_cast<size_t>(n) * nrhs;
            auto one_spd = cross_hw::make_spd_dense<T>(n);
            std::vector<T> a_src;
            a_src.reserve(static_cast<size_t>(batch) * sa);
            for (int b = 0; b < batch; ++b)
                a_src.insert(a_src.end(), one_spd.begin(), one_spd.end());
            std::vector<T> b_src(static_cast<size_t>(batch) * sb);
            for (size_t i = 0; i < b_src.size(); ++i)
                b_src[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 51));
            auto a = a_src, b = b_src;
            auto run_once = [&]() {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                for (int k = 0; k < batch; ++k) {
                    Tr::potrf_potrs(n, nrhs, a.data() + k * sa, b.data() + k * sb);
                }
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            return CellResult::ok(cross_hw::median_secs(times) * 1e3, std::nullopt, std::nullopt,
                                  std::nullopt, "looped LAPACK potrf+potrs (AMX/CPU)");
        });
        cross_hw::record_and_print(table, "batched_cholesky_4096x16", prec, cell);
    }

    // 19. batched_lu_4096x16 (looped LAPACK getrf+getrs)
    if (cli.should_run("batched_lu_4096x16")) {
        auto cell = guarded([&]() {
            const int batch = 4096, n = 16, nrhs = 4;
            const size_t sa = static_cast<size_t>(n) * n;
            const size_t sb = static_cast<size_t>(n) * nrhs;
            auto one_dd = cross_hw::make_diag_dom_dense<T>(n, 52);
            std::vector<T> a_src;
            a_src.reserve(static_cast<size_t>(batch) * sa);
            for (int b = 0; b < batch; ++b)
                a_src.insert(a_src.end(), one_dd.begin(), one_dd.end());
            std::vector<T> b_src(static_cast<size_t>(batch) * sb);
            for (size_t i = 0; i < b_src.size(); ++i)
                b_src[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 53));
            auto a = a_src, b = b_src;
            std::vector<__LAPACK_int> piv(static_cast<size_t>(n));
            auto run_once = [&]() {
                a = a_src;
                b = b_src;
                auto t0 = Clock::now();
                for (int k = 0; k < batch; ++k) {
                    Tr::getrf_getrs(n, nrhs, a.data() + k * sa, b.data() + k * sb, piv);
                }
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            return CellResult::ok(cross_hw::median_secs(times) * 1e3, std::nullopt, std::nullopt,
                                  std::nullopt, "looped LAPACK getrf+getrs (AMX/CPU)");
        });
        cross_hw::record_and_print(table, "batched_lu_4096x16", prec, cell);
    }

    // 45. sparse_ldlt_2d_96 (Accelerate SparseFactorizationLDLT on lower triangle)
    if (cli.should_run("sparse_ldlt_2d_96")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_2d<T>(96, -0.5, rp, ci, vals);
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

            std::vector<T> b(n, static_cast<T>(1.0)), x(n, static_cast<T>(0));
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

            Tr::sp_ldlt(A, vb, vx);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::sp_ldlt(A, vb, vx);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "sparse_ldlt_2d_96", prec, cell);
    }

    // 47. sparse_qr_2d_64 (Accelerate SparseFactorizationQR on CSC-transposed unsymmetric 2D grid)
    if (cli.should_run("sparse_qr_2d_64")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_unsym_2d<T>(64, rp, ci, vals);
            int n = static_cast<int>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            // Convert CSR -> CSC for Accelerate SparseMatrixStructure
            std::vector<long> col_starts(n + 1, 0);
            for (int k = 0; k < nnz; ++k) col_starts[ci[k] + 1]++;
            for (int j = 0; j < n; ++j) col_starts[j + 1] += col_starts[j];
            std::vector<long> next = col_starts;
            std::vector<int> row_idx(nnz);
            std::vector<T> csc_vals(nnz);
            for (int i = 0; i < n; ++i) {
                for (int k = rp[i]; k < rp[i + 1]; ++k) {
                    long dst = next[ci[k]]++;
                    row_idx[dst] = i;
                    csc_vals[dst] = vals[k];
                }
            }

            std::vector<T> b(n, static_cast<T>(1.0)), x(n, static_cast<T>(0));
            SparseMatrixStructure st{};
            st.rowCount = n;
            st.columnCount = n;
            st.columnStarts = col_starts.data();
            st.rowIndices = row_idx.data();
            st.attributes = SparseAttributes_t{};
            st.attributes.kind = SparseOrdinary;
            st.blockSize = 1;
            typename Tr::SpMat A{st, csc_vals.data()};
            typename Tr::DnVec vb{n, b.data()};
            typename Tr::DnVec vx{n, x.data()};

            Tr::sp_qr(A, vb, vx);
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                Tr::sp_qr(A, vb, vx);
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            return CellResult::ok(cross_hw::median_secs(times) * 1e3);
        });
        cross_hw::record_and_print(table, "sparse_qr_2d_64", prec, cell);
    }

    cross_hw::fill_unrecorded_deep_unsupported(
        cli, table, prec,
        "No direct single-call native Apple Accelerate equivalent in deep baseline");
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);
    if (cli.mode.empty()) cli.mode = "mps";

    ResultTable table;
    if (cli.mode == "accelerate") {
        std::printf(
            "=== Native Apple Accelerate baseline (CPU + AMX BLAS/LAPACK/Sparse, suite=%s) ===\n",
            cli.suite.c_str());
        if (cli.run_core()) {
            run_accelerate_precision<float>(cli, table);
            run_accelerate_precision<double>(cli, table);
        }
        if (cli.run_deep()) {
            run_accelerate_deep_precision<float>(cli, table);
            run_accelerate_deep_precision<double>(cli, table);
        }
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
