/*
 * Native Intel oneAPI oneMKL (SYCL / Level-Zero GPU) cross-hardware baseline
 * matching benches/cross_hardware.rs on identical workloads.
 *
 * Build on Intel GPU host with Intel oneAPI Base Toolkit:
 *   icpx -fsycl -O3 -std=c++17 -Wall -Wextra -qmkl \
 *     benches/cross_hardware_intel_baseline.cpp -o target/cross_hardware_intel_baseline
 *
 * Run:
 *   ./target/cross_hardware_intel_baseline --json out_onemkl.json
 */

#include "cross_hardware_common.hpp"

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>

using cross_hw::CellResult;
using cross_hw::CliArgs;
using cross_hw::ResultTable;

template <typename T>
static T* sycl_alloc_copy(sycl::queue& q, const std::vector<T>& h) {
    T* d = sycl::malloc_device<T>(h.size(), q);
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
    return d;
}

template <typename Fn>
static CellResult guarded(Fn&& fn) {
    try {
        return fn();
    } catch (const std::exception& ex) {
        return CellResult::error(ex.what());
    }
}

template <typename T>
static void run_onemkl_precision(sycl::queue& q, const std::string& prec, const CliArgs& cli,
                                 ResultTable& table) {
    using Clock = std::chrono::steady_clock;
    const int iters_heavy = 5;
    const int iters_fast = 7;

    // 1. dense_gemm_2048
    if (cli.should_run("dense_gemm_2048")) {
        auto cell = guarded([&]() {
            const std::int64_t n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 11);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, n, 22);
            T* d_a = sycl_alloc_copy(q, a_h);
            T* d_b = sycl_alloc_copy(q, b_h);
            T* d_c = sycl::malloc_device<T>(static_cast<size_t>(n) * n, q);

            oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::nontrans,
                                                  oneapi::mkl::transpose::nontrans, n, n, n, T(1),
                                                  d_a, n, d_b, n, T(0), d_c, n)
                .wait();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::nontrans,
                                                      oneapi::mkl::transpose::nontrans, n, n, n,
                                                      T(1), d_a, n, d_b, n, T(0), d_c, n)
                    .wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            sycl::free(d_a, q);
            sycl::free(d_b, q);
            sycl::free(d_c, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_gemm_2048", prec, cell);
    }

    // 2. dense_syrk_2048
    if (cli.should_run("dense_syrk_2048")) {
        auto cell = guarded([&]() {
            const std::int64_t n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 11);
            T* d_a = sycl_alloc_copy(q, a_h);
            T* d_c = sycl::malloc_device<T>(static_cast<size_t>(n) * n, q);
            oneapi::mkl::blas::column_major::syrk(q, oneapi::mkl::uplo::lower,
                                                  oneapi::mkl::transpose::nontrans, n, n, T(1),
                                                  d_a, n, T(0), d_c, n)
                .wait();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::blas::column_major::syrk(q, oneapi::mkl::uplo::lower,
                                                      oneapi::mkl::transpose::nontrans, n, n, T(1),
                                                      d_a, n, T(0), d_c, n)
                    .wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            sycl::free(d_a, q);
            sycl::free(d_c, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_syrk_2048", prec, cell);
    }

    // 3. dense_cholesky_2048
    if (cli.should_run("dense_cholesky_2048")) {
        auto cell = guarded([&]() {
            const std::int64_t n = 2048, nrhs = 32;
            auto a_h = cross_hw::make_spd_dense<T>(n);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 33);
            T* d_a_src = sycl_alloc_copy(q, a_h);
            T* d_b_src = sycl_alloc_copy(q, b_h);
            T* d_a = sycl::malloc_device<T>(static_cast<size_t>(n) * n, q);
            T* d_b = sycl::malloc_device<T>(static_cast<size_t>(n) * nrhs, q);
            std::int64_t s1 = oneapi::mkl::lapack::potrf_scratchpad_size<T>(
                q, oneapi::mkl::uplo::lower, n, n);
            std::int64_t s2 = oneapi::mkl::lapack::potrs_scratchpad_size<T>(
                q, oneapi::mkl::uplo::lower, n, nrhs, n, n);
            std::int64_t sc = std::max(s1, s2);
            T* d_sc = sycl::malloc_device<T>(static_cast<size_t>(sc), q);

            auto run_once = [&]() {
                q.memcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T));
                q.memcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T)).wait();
                auto t0 = Clock::now();
                oneapi::mkl::lapack::potrf(q, oneapi::mkl::uplo::lower, n, d_a, n, d_sc, sc).wait();
                oneapi::mkl::lapack::potrs(q, oneapi::mkl::uplo::lower, n, nrhs, d_a, n, d_b, n,
                                           d_sc, sc)
                    .wait();
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            sycl::free(d_a_src, q);
            sycl::free(d_b_src, q);
            sycl::free(d_a, q);
            sycl::free(d_b, q);
            sycl::free(d_sc, q);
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
            const std::int64_t n = 2048, nrhs = 32;
            auto a_h = cross_hw::make_diag_dom_dense<T>(n, 44);
            auto b_h = cross_hw::make_nonsym_dense<T>(n, nrhs, 55);
            T* d_a_src = sycl_alloc_copy(q, a_h);
            T* d_b_src = sycl_alloc_copy(q, b_h);
            T* d_a = sycl::malloc_device<T>(static_cast<size_t>(n) * n, q);
            T* d_b = sycl::malloc_device<T>(static_cast<size_t>(n) * nrhs, q);
            std::int64_t* d_piv = sycl::malloc_device<std::int64_t>(static_cast<size_t>(n), q);
            std::int64_t s1 = oneapi::mkl::lapack::getrf_scratchpad_size<T>(q, n, n, n);
            std::int64_t s2 = oneapi::mkl::lapack::getrs_scratchpad_size<T>(
                q, oneapi::mkl::transpose::nontrans, n, nrhs, n, n);
            std::int64_t sc = std::max(s1, s2);
            T* d_sc = sycl::malloc_device<T>(static_cast<size_t>(sc), q);

            auto run_once = [&]() {
                q.memcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T));
                q.memcpy(d_b, d_b_src, static_cast<size_t>(n) * nrhs * sizeof(T)).wait();
                auto t0 = Clock::now();
                oneapi::mkl::lapack::getrf(q, n, n, d_a, n, d_piv, d_sc, sc).wait();
                oneapi::mkl::lapack::getrs(q, oneapi::mkl::transpose::nontrans, n, nrhs, d_a, n,
                                           d_piv, d_b, n, d_sc, sc)
                    .wait();
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            sycl::free(d_a_src, q);
            sycl::free(d_b_src, q);
            sycl::free(d_a, q);
            sycl::free(d_b, q);
            sycl::free(d_piv, q);
            sycl::free(d_sc, q);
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
            const std::int64_t n = 2048;
            auto a_h = cross_hw::make_nonsym_dense<T>(n, n, 66);
            T* d_a_src = sycl_alloc_copy(q, a_h);
            T* d_a = sycl::malloc_device<T>(static_cast<size_t>(n) * n, q);
            T* d_tau = sycl::malloc_device<T>(static_cast<size_t>(n), q);
            std::int64_t sc = oneapi::mkl::lapack::geqrf_scratchpad_size<T>(q, n, n, n);
            T* d_sc = sycl::malloc_device<T>(static_cast<size_t>(sc), q);
            auto run_once = [&]() {
                q.memcpy(d_a, d_a_src, static_cast<size_t>(n) * n * sizeof(T)).wait();
                auto t0 = Clock::now();
                oneapi::mkl::lapack::geqrf(q, n, n, d_a, n, d_tau, d_sc, sc).wait();
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            (void)run_once();
            std::vector<double> times;
            for (int it = 0; it < iters_heavy; ++it) times.push_back(run_once());
            sycl::free(d_a_src, q);
            sycl::free(d_a, q);
            sycl::free(d_tau, q);
            sycl::free(d_sc, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (4.0 * double(n) * double(n) * double(n) / 3.0) / s / 1e9);
        });
        cross_hw::record_and_print(table, "dense_qr_2048", prec, cell);
    }

    // 6. blas1_dot_16m
    if (cli.should_run("blas1_dot_16m")) {
        auto cell = guarded([&]() {
            const std::int64_t n = 16777216;
            std::vector<T> x_h(n), y_h(n);
            for (std::int64_t i = 0; i < n; ++i) {
                x_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 17));
                y_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 101));
            }
            T* d_x = sycl_alloc_copy(q, x_h);
            T* d_y = sycl_alloc_copy(q, y_h);
            T* d_res = sycl::malloc_device<T>(1, q);
            oneapi::mkl::blas::column_major::dot(q, n, d_x, 1, d_y, 1, d_res).wait();
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::blas::column_major::dot(q, n, d_x, 1, d_y, 1, d_res).wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            sycl::free(d_x, q);
            sycl::free(d_y, q);
            sycl::free(d_res, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, std::nullopt, (2.0 * double(n) * sizeof(T)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "blas1_dot_16m", prec, cell);
    }

    // 7. csr_spmv_3d_80
    if (cli.should_run("csr_spmv_3d_80")) {
        auto cell = guarded([&]() {
            std::vector<int> rp, ci;
            std::vector<T> vals;
            cross_hw::build_poisson_3d<T>(80, 80, 80, 0.1, rp, ci, vals);
            std::int32_t n = static_cast<std::int32_t>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            std::vector<T> x_h(n);
            for (int i = 0; i < n; ++i)
                x_h[i] = static_cast<T>(cross_hw::det_val(static_cast<uint64_t>(i) + 7));
            int* d_rp = sycl_alloc_copy(q, rp);
            int* d_ci = sycl_alloc_copy(q, ci);
            T* d_vals = sycl_alloc_copy(q, vals);
            T* d_x = sycl_alloc_copy(q, x_h);
            T* d_y = sycl::malloc_device<T>(static_cast<size_t>(n), q);

            oneapi::mkl::sparse::matrix_handle_t h = nullptr;
            oneapi::mkl::sparse::init_matrix_handle(&h);
            oneapi::mkl::sparse::set_csr_data(q, h, n, n, oneapi::mkl::index_base::zero, d_rp, d_ci,
                                              d_vals)
                .wait();
            oneapi::mkl::sparse::optimize_gemv(q, oneapi::mkl::transpose::nontrans, h).wait();
            oneapi::mkl::sparse::gemv(q, oneapi::mkl::transpose::nontrans, T(1), h, d_x, T(0), d_y)
                .wait();
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::sparse::gemv(q, oneapi::mkl::transpose::nontrans, T(1), h, d_x, T(0),
                                          d_y)
                    .wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            oneapi::mkl::sparse::release_matrix_handle(q, &h).wait();
            sycl::free(d_rp, q);
            sycl::free(d_ci, q);
            sycl::free(d_vals, q);
            sycl::free(d_x, q);
            sycl::free(d_y, q);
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
            std::int32_t n = static_cast<std::int32_t>(rp.size()) - 1;
            int nnz = static_cast<int>(vals.size());
            const std::int32_t ncols = 32;
            auto b_h = cross_hw::make_nonsym_dense<T>(n, ncols, 88);
            int* d_rp = sycl_alloc_copy(q, rp);
            int* d_ci = sycl_alloc_copy(q, ci);
            T* d_vals = sycl_alloc_copy(q, vals);
            T* d_b = sycl_alloc_copy(q, b_h);
            T* d_c = sycl::malloc_device<T>(static_cast<size_t>(n) * ncols, q);

            oneapi::mkl::sparse::matrix_handle_t h = nullptr;
            oneapi::mkl::sparse::init_matrix_handle(&h);
            oneapi::mkl::sparse::set_csr_data(q, h, n, n, oneapi::mkl::index_base::zero, d_rp, d_ci,
                                              d_vals)
                .wait();
            oneapi::mkl::sparse::gemm(q, oneapi::mkl::layout::col_major,
                                      oneapi::mkl::transpose::nontrans,
                                      oneapi::mkl::transpose::nontrans, T(1), h, d_b, ncols, n,
                                      T(0), d_c, n)
                .wait();
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::sparse::gemm(q, oneapi::mkl::layout::col_major,
                                          oneapi::mkl::transpose::nontrans,
                                          oneapi::mkl::transpose::nontrans, T(1), h, d_b, ncols, n,
                                          T(0), d_c, n)
                    .wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            oneapi::mkl::sparse::release_matrix_handle(q, &h).wait();
            sycl::free(d_rp, q);
            sycl::free(d_ci, q);
            sycl::free(d_vals, q);
            sycl::free(d_b, q);
            sycl::free(d_c, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(s * 1e3, (2.0 * double(nnz) * double(ncols)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "csr_spmm_2d_256_k32", prec, cell);
    }

    // 9. csr_spgemm_2d_128 & 10. sparse_cholesky_2d_128 & 11. pcg_jacobi_2d_256
    if (cli.should_run("csr_spgemm_2d_128")) {
        cross_hw::record_and_print(
            table, "csr_spgemm_2d_128", prec,
            CellResult::unsupported(
                "oneMKL SYCL GPU matmat (SpGEMM) requires separate matmat_descr staging; not enabled on this runner"));
    }
    if (cli.should_run("sparse_cholesky_2d_128")) {
        cross_hw::record_and_print(
            table, "sparse_cholesky_2d_128", prec,
            CellResult::unsupported(
                "Intel oneMKL GPU (SYCL/Level-Zero) has no GPU sparse direct Cholesky/LDLT solver (PARDISO is CPU-only)"));
    }
    if (cli.should_run("pcg_jacobi_2d_256")) {
        cross_hw::record_and_print(
            table, "pcg_jacobi_2d_256", prec,
            CellResult::unsupported(
                "Intel oneMKL SYCL GPU has no built-in GPU Krylov PCG solver API (RCI ISS is CPU-only)"));
    }

    // 12. batched_gemm_4096x16
    if (cli.should_run("batched_gemm_4096x16")) {
        auto cell = guarded([&]() {
            const std::int64_t batch = 4096, n = 16;
            const std::int64_t stride = n * n;
            auto a_h = cross_hw::make_batched_rect<T>(batch, n, n, 201);
            auto b_h = cross_hw::make_batched_rect<T>(batch, n, n, 307);
            T* d_a = sycl_alloc_copy(q, a_h);
            T* d_b = sycl_alloc_copy(q, b_h);
            T* d_c = sycl::malloc_device<T>(static_cast<size_t>(batch) * stride, q);

            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans, n, n, n,
                T(1), d_a, n, stride, d_b, n, stride, T(0), d_c, n, stride, batch)
                .wait();
            std::vector<double> times;
            for (int it = 0; it < iters_fast; ++it) {
                auto t0 = Clock::now();
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans, n, n, n,
                    T(1), d_a, n, stride, d_b, n, stride, T(0), d_c, n, stride, batch)
                    .wait();
                times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            sycl::free(d_a, q);
            sycl::free(d_b, q);
            sycl::free(d_c, q);
            double s = cross_hw::median_secs(times);
            return CellResult::ok(
                s * 1e3, (double(batch) * 2.0 * double(n) * double(n) * double(n)) / s / 1e9);
        });
        cross_hw::record_and_print(table, "batched_gemm_4096x16", prec, cell);
    }
}

int main(int argc, char** argv) {
    CliArgs cli = cross_hw::parse_args(argc, argv);
    sycl::queue q(sycl::gpu_selector_v);
    auto dev = q.get_device();
    std::printf("=== Native Intel oneMKL SYCL baseline on %s ===\n",
                dev.get_info<sycl::info::device::name>().c_str());

    ResultTable table;
    run_onemkl_precision<float>(q, "f32", cli, table);
    if (dev.has(sycl::aspect::fp64)) {
        run_onemkl_precision<double>(q, "f64", cli, table);
    } else {
        for (const auto& wid : cross_hw::all_workload_ids()) {
            if (cli.should_run(wid)) {
                cross_hw::record_and_print(
                    table, wid, "f64",
                    CellResult::unsupported(
                        "Intel GPU device does not expose hardware sycl::aspect::fp64"));
            }
        }
    }

    cross_hw::write_json_result(cli.json_path, "native_onemkl_gpu",
                                "Native Intel oneMKL (SYCL / Level-Zero GPU)", "native", "gpu",
                                "onemkl", table);
    return 0;
}
