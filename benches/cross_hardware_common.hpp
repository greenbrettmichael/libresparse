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
    std::vector<std::string> only;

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
