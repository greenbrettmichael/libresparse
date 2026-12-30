// Shared deterministic matrix builders, timing helpers, and JSON output
// for all native cross-hardware benchmark baselines (CUDA, ROCm, Metal/Accelerate, Intel oneMKL).
//
// Matches benches/cross_hardware.rs bit-for-bit on problem generators and JSON schema.

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace cross_hw {

inline const std::vector<std::string>& all_workload_ids() {
    static const std::vector<std::string> ids = {
        "dense_gemm_2048",
        "dense_syrk_2048",
        "dense_cholesky_2048",
        "dense_lu_2048",
        "dense_qr_2048",
        "blas1_dot_16m",
        "csr_spmv_3d_80",
        "csr_spmm_2d_256_k32",
        "csr_spgemm_2d_128",
        "sparse_cholesky_2d_128",
        "pcg_jacobi_2d_256",
        "batched_gemm_4096x16",
    };
    return ids;
}

inline const std::vector<std::string>& deep_workload_ids() {
    static const std::vector<std::string> ids = {
        // Dense BLAS, Direct, Rank Updates, Spectral, Batched, Mixed-Precision IR & Tensor Cores (27)
        "blas1_axpy_16m",
        "blas1_nrm2_16m",
        "blas2_gemv_4096",
        "blas3_trsm_2048",
        "blas3_gemm_view_1024",
        "dense_ldlt_1024",
        "dense_geqp3_512",
        "dense_gelsd_512",
        "rank_cholupdate_1024",
        "rank_qrupdate_512",
        "rank_qr_insert_delete_col_512",
        "rank_qr_append_delete_row_512",
        "dense_syevd_512",
        "dense_sygvd_512",
        "dense_gesvd_512",
        "dense_gees_256",
        "dense_geev_256",
        "batched_cholesky_4096x16",
        "batched_lu_4096x16",
        "batched_qr_1024x16",
        "batched_syevd_256x32",
        "vbatched_gemm_256",
        "mixed_ir_dense_cholesky_1024",
        "mixed_ir_dense_lu_1024",
        "tc_gemm_f16_2048",
        "tc_gemm_bf16_2048",
        "tc_spmm_sddmm_f16_2048",
        // Sparse Ops, Formats, 64-Bit CSR64, Sparse Direct & Banded (24)
        "csr_geam_2d_256",
        "csr_transpose_2d_256",
        "csr_sptrsv_2d_128",
        "csr_spsm_2d_128_k16",
        "csr_sddmm_2d_128_k64",
        "coo_to_csr_sort_2d_256",
        "coo_csc_spmv_2d_256",
        "csr_prune_sort_2d_256",
        "bsr_spmv_spmm_b4",
        "bsr_spgemm_sptrsv_b4",
        "vbsr_block_schur_256",
        "sellcs_spmv_spmm_2d_256",
        "blocked_ell_spmv_spmm_b4",
        "csr64_spmv_spmm_2d_256",
        "csr64_spgemm_geam_2d_128",
        "csr64_sptrsv_spsm_2d_128",
        "csr64_sparse_direct_2d_64",
        "sparse_ldlt_2d_96",
        "sparse_lu_2d_96",
        "sparse_qr_2d_64",
        "batched_sparse_direct_32x32",
        "sparse_schur_hybrid_2d_64",
        "mixed_ir_sparse_cholesky_2d_128",
        "banded_gtsv2_gpsv_64k",
        // Iterative Krylov, Preconditioners, AMG, Schwarz, Smoothers, Ordering & Equilibration (18)
        "krylov_gmres_2d_128",
        "krylov_fgmres_2d_128",
        "krylov_bicgstab_2d_128",
        "krylov_minres_2d_128",
        "krylov_fcg_2d_128",
        "krylov_lsqr_lsmr_2d_64",
        "krylov_idrs_2d_128",
        "precond_amg_pcg_2d_256",
        "precond_schwarz_ras_2d_128",
        "precond_ic0_pcg_2d_128",
        "precond_ilu0_gmres_2d_128",
        "precond_par_ic0_ilu0_2d_128",
        "precond_ick_iluk_ilut_2d_64",
        "precond_spai_ainv_2d_64",
        "precond_block_jacobi_bsr_2d_64",
        "smoothers_cheb_l1_mcgs_2d_128",
        "ordering_rcm_mc_kway_2d_128",
        "equilibration_ruiz_mc64_2d_64",
        // Sparse Spectral, Randomized, Tensors, Trace, Matrix Functions, Control & Optimization (19)
        "sparse_lobpcg_2d_64",
        "sparse_lanczos_2d_64",
        "sparse_arnoldi_2d_64",
        "sparse_shift_invert_2d_48",
        "rand_rsvd_dense_csr_1024",
        "rand_nystrom_dense_csr_512",
        "rand_nystrom_pcg_512",
        "rand_id_cur_512",
        "tensor_hosvd_hooi_64",
        "tensor_cp_als_tt_64",
        "trace_hutchpp_slq_2d_64",
        "trace_xtrace_xdiag_2d_64",
        "matfun_expm_expmv_256",
        "matfun_sqrtm_polar_logm_powm_128",
        "control_sylv_lyap_riccati_128",
        "control_sparse_lyap_2d_32",
        "opt_lm_dogleg_nlls_256",
        "opt_jfnk_anderson_2d_32",
        "opt_admm_qp_256",
        // Complex Arithmetic & Single-Rank Distributed (11)
        "complex_blas12_gemm_1024",
        "complex_dense_direct_1024",
        "complex_dense_spectral_256",
        "complex_csr_spmv_spmm_2d_128",
        "complex_formats_bsr_csc_i64",
        "complex_sparse_direct_2d_48",
        "complex_sparse_direct_64_2d_32",
        "complex_krylov_2d_64",
        "complex_banded_zgtsv2_zgpsv",
        "complex_matfun_128",
        "distributed_single_rank_2d_128",
    };
    return ids;
}

inline std::vector<std::string> suite_workload_ids(const std::string& suite) {
    if (suite == "deep") return deep_workload_ids();
    if (suite == "all") {
        std::vector<std::string> out = all_workload_ids();
        const auto& deep = deep_workload_ids();
        out.insert(out.end(), deep.begin(), deep.end());
        return out;
    }
    return all_workload_ids();
}

inline double median_secs(std::vector<double> samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    size_t mid = samples.size() / 2;
    return (samples.size() % 2 == 1)
               ? samples[mid]
               : 0.5 * (samples[mid - 1] + samples[mid]);
}

inline uint64_t splitmix64(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double det_val(uint64_t seed) {
    double u = static_cast<double>(splitmix64(seed) >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
}

template <typename T>
inline std::vector<T> make_nonsym_dense(size_t m, size_t n, uint64_t seed_offset) {
    std::vector<T> out(m * n);
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) {
            size_t idx = j * m + i;
            out[idx] = static_cast<T>(det_val(static_cast<uint64_t>(idx) + seed_offset * 1000003ULL));
        }
    }
    return out;
}

template <typename T>
inline std::vector<T> make_diag_dom_dense(size_t n, uint64_t seed_offset) {
    auto out = make_nonsym_dense<T>(n, n, seed_offset);
    double shift = static_cast<double>(n) + 1.0;
    for (size_t i = 0; i < n; ++i) {
        out[i * n + i] = static_cast<T>(shift + 0.1 * det_val(static_cast<uint64_t>(i) + seed_offset));
    }
    return out;
}

template <typename T>
inline std::vector<T> make_spd_dense(size_t n) {
    std::vector<T> out(n * n, static_cast<T>(0.0));
    double diag = static_cast<double>(n) + 1.0;
    for (size_t j = 0; j < n; ++j) {
        out[j * n + j] = static_cast<T>(diag);
        for (size_t i = j + 1; i < n; ++i) {
            T v = static_cast<T>(0.01 * det_val((static_cast<uint64_t>(i) << 20) ^
                                                static_cast<uint64_t>(j) ^ 0x5A5AULL));
            out[j * n + i] = v;
            out[i * n + j] = v;
        }
    }
    return out;
}

template <typename T>
inline std::vector<T> make_sym_indef_dense(size_t n) {
    auto out = make_spd_dense<T>(n);
    for (size_t i = 0; i < n; ++i) {
        double sign = (i % 2 == 0) ? 1.0 : -1.0;
        out[i * n + i] = static_cast<T>(sign * (static_cast<double>(n) + 2.0));
    }
    return out;
}

template <typename T>
inline std::vector<T> make_batched_rect(size_t batch, size_t m, size_t n, uint64_t seed_offset) {
    size_t total = batch * m * n;
    std::vector<T> out(total);
    for (size_t idx = 0; idx < total; ++idx) {
        out[idx] = static_cast<T>(det_val(static_cast<uint64_t>(idx) + seed_offset * 1000003ULL));
    }
    return out;
}

template <typename T>
inline void build_poisson_2d(int g, double shift,
                             std::vector<int>& rp,
                             std::vector<int>& ci,
                             std::vector<T>& vals) {
    int n = g * g;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(static_cast<size_t>(n) + 1);
    ci.reserve(static_cast<size_t>(5) * static_cast<size_t>(n));
    vals.reserve(static_cast<size_t>(5) * static_cast<size_t>(n));
    rp.push_back(0);
    T neg_one = static_cast<T>(-1.0);
    T diag = static_cast<T>(4.0 + shift);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(neg_one); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(neg_one); }
            ci.push_back(u); vals.push_back(diag);
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(neg_one); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(neg_one); }
            rp.push_back(static_cast<int>(ci.size()));
        }
    }
}

template <typename T>
inline void build_unsym_2d(int g, double shift, double conv,
                           std::vector<int>& rp,
                           std::vector<int>& ci,
                           std::vector<T>& vals) {
    int n = g * g;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(static_cast<size_t>(n) + 1);
    ci.reserve(static_cast<size_t>(5) * static_cast<size_t>(n));
    vals.reserve(static_cast<size_t>(5) * static_cast<size_t>(n));
    rp.push_back(0);
    T diag = static_cast<T>(4.0 + shift);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(static_cast<T>(-1.0 - conv)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(static_cast<T>(-1.0 - conv)); }
            ci.push_back(u); vals.push_back(diag);
            if (x + 1 < g) { ci.push_back(u + 1); vals.push_back(static_cast<T>(-1.0 + conv)); }
            if (y + 1 < g) { ci.push_back(u + g); vals.push_back(static_cast<T>(-1.0 + conv)); }
            rp.push_back(static_cast<int>(ci.size()));
        }
    }
}

template <typename T>
inline void build_lower_tri_2d(int g,
                               std::vector<int>& rp,
                               std::vector<int>& ci,
                               std::vector<T>& vals) {
    int n = g * g;
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(static_cast<size_t>(n) + 1);
    ci.reserve(static_cast<size_t>(3) * static_cast<size_t>(n));
    vals.reserve(static_cast<size_t>(3) * static_cast<size_t>(n));
    rp.push_back(0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            int u = y * g + x;
            if (y > 0) { ci.push_back(u - g); vals.push_back(static_cast<T>(-0.25)); }
            if (x > 0) { ci.push_back(u - 1); vals.push_back(static_cast<T>(-0.25)); }
            ci.push_back(u); vals.push_back(static_cast<T>(2.0));
            rp.push_back(static_cast<int>(ci.size()));
        }
    }
}

template <typename T>
inline void build_poisson_3d(int nx, int ny, int nz, double shift,
                             std::vector<int>& rp,
                             std::vector<int>& ci,
                             std::vector<T>& vals) {
    int n = nx * ny * nz;
    auto idx = [&](int x, int y, int z) { return x + nx * (y + ny * z); };
    rp.clear();
    ci.clear();
    vals.clear();
    rp.reserve(static_cast<size_t>(n) + 1);
    ci.reserve(static_cast<size_t>(7) * static_cast<size_t>(n));
    vals.reserve(static_cast<size_t>(7) * static_cast<size_t>(n));
    rp.push_back(0);
    T neg_one = static_cast<T>(-1.0);
    T diag = static_cast<T>(6.0 + shift);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int u = idx(x, y, z);
                if (z > 0) { ci.push_back(idx(x, y, z - 1)); vals.push_back(neg_one); }
                if (y > 0) { ci.push_back(idx(x, y - 1, z)); vals.push_back(neg_one); }
                if (x > 0) { ci.push_back(idx(x - 1, y, z)); vals.push_back(neg_one); }
                ci.push_back(u); vals.push_back(diag);
                if (x + 1 < nx) { ci.push_back(idx(x + 1, y, z)); vals.push_back(neg_one); }
                if (y + 1 < ny) { ci.push_back(idx(x, y + 1, z)); vals.push_back(neg_one); }
                if (z + 1 < nz) { ci.push_back(idx(x, y, z + 1)); vals.push_back(neg_one); }
                rp.push_back(static_cast<int>(ci.size()));
            }
        }
    }
}

struct CellResult {
    std::string status; // "ok", "unsupported", "unavailable", "error"
    double time_ms = 0.0;
    std::optional<double> gflops;
    std::optional<double> gb_s;
    std::optional<int> iterations;
    std::string reason;
    std::string notes;

    static CellResult ok(double ms,
                         std::optional<double> gf = std::nullopt,
                         std::optional<double> bw = std::nullopt,
                         std::optional<int> iters = std::nullopt,
                         std::string note = "") {
        CellResult r;
        r.status = "ok";
        r.time_ms = ms;
        r.gflops = gf;
        r.gb_s = bw;
        r.iterations = iters;
        r.notes = std::move(note);
        return r;
    }

    static CellResult unsupported(std::string why) {
        CellResult r;
        r.status = "unsupported";
        r.reason = std::move(why);
        return r;
    }

    static CellResult unavailable(std::string why) {
        CellResult r;
        r.status = "unavailable";
        r.reason = std::move(why);
        return r;
    }

    static CellResult error(std::string why) {
        CellResult r;
        r.status = "error";
        r.reason = std::move(why);
        return r;
    }
};

using ResultTable = std::map<std::string, std::map<std::string, CellResult>>;

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void record_and_print(ResultTable& table,
                             const std::string& workload_id,
                             const std::string& precision,
                             const CellResult& cell) {
    if (cell.status == "ok") {
        std::printf("  [%s] %-24s: %9.3f ms", precision.c_str(), workload_id.c_str(), cell.time_ms);
        if (cell.gflops.has_value()) std::printf(" | %8.1f GF/s", *cell.gflops);
        if (cell.gb_s.has_value()) std::printf(" | %7.1f GB/s", *cell.gb_s);
        if (cell.iterations.has_value()) std::printf(" | %d iters", *cell.iterations);
        if (!cell.notes.empty()) std::printf(" (%s)", cell.notes.c_str());
        std::printf("\n");
    } else {
        std::printf("  [%s] %-24s: %s (%s)\n",
                    precision.c_str(), workload_id.c_str(),
                    cell.status.c_str(), cell.reason.c_str());
    }
    std::fflush(stdout);
    table[workload_id][precision] = cell;
}

struct CliArgs {
    std::string json_path;
    std::string mode;
    std::string suite = "core";
    std::vector<std::string> only;

    bool run_core() const { return suite == "core" || suite == "all"; }
    bool run_deep() const { return suite == "deep" || suite == "all"; }

    bool should_run(const std::string& wid) const {
        if (only.empty()) return true;
        return std::find(only.begin(), only.end(), wid) != only.end();
    }
};

inline CliArgs parse_args(int argc, char** argv) {
    CliArgs cli;
    if (const char* env_json = std::getenv("LIBRESPARSE_BENCH_JSON")) {
        cli.json_path = env_json;
    }
    if (const char* env_suite = std::getenv("CROSS_HW_SUITE")) {
        if (env_suite[0] != '\0') cli.suite = env_suite;
    }
    if (const char* env_only = std::getenv("CROSS_HW_ONLY")) {
        std::stringstream ss(env_only);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) cli.only.push_back(tok);
        }
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) {
            cli.json_path = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            cli.mode = argv[++i];
        } else if (a == "--suite" && i + 1 < argc) {
            cli.suite = argv[++i];
        } else if (a == "--only" && i + 1 < argc) {
            cli.only.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) cli.only.push_back(tok);
            }
        }
    }
    return cli;
}

inline std::string default_deep_unsupported_reason(const std::string& wid,
                                                   const std::string& vendor_label) {
    auto starts_with = [&](const char* prefix) {
        return wid.rfind(prefix, 0) == 0;
    };
    if (starts_with("rank_")) {
        return vendor_label + " does not provide a native dense rank-1 / column / row QR or Cholesky update API";
    }
    if (starts_with("krylov_")) {
        return vendor_label + " does not ship a built-in GPU Krylov iterative solver API for " + wid;
    }
    if (starts_with("precond_") || starts_with("smoothers_")) {
        return vendor_label + " does not ship a matching native GPU preconditioner / AMG / smoother API for " + wid;
    }
    if (starts_with("ordering_") || starts_with("equilibration_")) {
        return vendor_label + " does not expose a standalone native GPU graph ordering or equilibration API for " + wid;
    }
    if (starts_with("sparse_lobpcg") || starts_with("sparse_lanczos") ||
        starts_with("sparse_arnoldi") || starts_with("sparse_shift_invert")) {
        return vendor_label + " does not ship a built-in sparse iterative eigensolver API for " + wid;
    }
    if (starts_with("rand_") || starts_with("tensor_") || starts_with("trace_")) {
        return vendor_label + " does not provide a native randomized low-rank, tensor decomposition, or stochastic trace API";
    }
    if (starts_with("matfun_") || starts_with("control_") || starts_with("opt_")) {
        return vendor_label + " does not provide a native matrix function, control equation, or nonlinear optimization solver API";
    }
    if (starts_with("distributed_")) {
        return vendor_label + " single-node math library does not provide a native distributed Krylov communicator API";
    }
    if (starts_with("vbsr_") || starts_with("sellcs_") || starts_with("blocked_ell_")) {
        return vendor_label + " does not provide a matching native API for composite format workload " + wid;
    }
    if (starts_with("mixed_ir_")) {
        return vendor_label + " does not expose a drop-in mixed-precision iterative refinement API matching " + wid;
    }
    return "No single-call native " + vendor_label + " API equivalent for " + wid;
}

inline void fill_unrecorded_deep_unsupported(ResultTable& table,
                                             const CliArgs& cli,
                                             const std::string& prec,
                                             const std::string& vendor_label) {
    if (!cli.run_deep()) return;
    for (const auto& wid : deep_workload_ids()) {
        if (!cli.should_run(wid)) continue;
        auto wit = table.find(wid);
        if (wit != table.end() && wit->second.find(prec) != wit->second.end()) continue;
        record_and_print(table, wid, prec,
                         CellResult::unsupported(default_deep_unsupported_reason(wid, vendor_label)));
    }
}

inline void write_json_result(const std::string& path,
                              const std::string& contender_id,
                              const std::string& contender_label,
                              const std::string& kind,
                              const std::string& execution,
                              const std::string& backend,
                              const ResultTable& table) {
    if (path.empty()) return;
    std::ostringstream os;
    os << std::fixed;
    os << "{\n";
    os << "  \"contender\": {\n";
    os << "    \"id\": " << json_escape(contender_id) << ",\n";
    os << "    \"label\": " << json_escape(contender_label) << ",\n";
    os << "    \"kind\": " << json_escape(kind) << ",\n";
    os << "    \"execution\": " << json_escape(execution) << ",\n";
    os << "    \"backend\": " << json_escape(backend) << "\n";
    os << "  },\n";
    os << "  \"results\": {\n";
    size_t wi = 0;
    for (const auto& [wid, precs] : table) {
        os << "    " << json_escape(wid) << ": {\n";
        size_t pi = 0;
        for (const auto& [prec, cell] : precs) {
            os << "      " << json_escape(prec) << ": { \"status\": " << json_escape(cell.status);
            if (cell.status == "ok") {
                os << ", \"time_ms\": " << std::setprecision(4) << cell.time_ms;
                if (cell.gflops.has_value()) {
                    os << ", \"gflops\": " << std::setprecision(3) << *cell.gflops;
                }
                if (cell.gb_s.has_value()) {
                    os << ", \"gb_s\": " << std::setprecision(3) << *cell.gb_s;
                }
                if (cell.iterations.has_value()) {
                    os << ", \"iterations\": " << *cell.iterations;
                }
                if (!cell.notes.empty()) {
                    os << ", \"notes\": " << json_escape(cell.notes);
                }
            } else {
                os << ", \"reason\": " << json_escape(cell.reason);
            }
            os << " }" << (++pi < precs.size() ? "," : "") << "\n";
        }
        os << "    }" << (++wi < table.size() ? "," : "") << "\n";
    }
    os << "  }\n";
    os << "}\n";

    std::ofstream ofs(path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open JSON output path: %s\n", path.c_str());
        std::exit(1);
    }
    ofs << os.str();
    std::printf("Wrote JSON results to %s\n", path.c_str());
}

} // namespace cross_hw
