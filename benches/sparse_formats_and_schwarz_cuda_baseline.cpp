// Native CUDA 12.8 (cuSPARSE 12.x + cuDSS 0.7.x) baseline matching `benches/sparse_formats_and_schwarz.rs`.
//
// Compile & run:
//   g++ -O3 -std=c++17 benches/sparse_formats_and_schwarz_cuda_baseline.cpp \
//       -I"$CUDA_PATH/include" -I/usr/local/include \
//       -L"$CUDA_PATH/lib64" -L/usr/local/lib \
//       -Wl,-rpath,"$CUDA_PATH/lib64:/usr/local/lib" \
//       -lcudart -lcusparse -lcudss -o /tmp/sparse_formats_and_schwarz_cuda_baseline
//   /tmp/sparse_formats_and_schwarz_cuda_baseline

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cudss.h>

#define CHECK_CUDA(x)                                                                 \
    do {                                                                              \
        cudaError_t err__ = (x);                                                      \
        if (err__ != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err__,              \
                    cudaGetErrorString(err__), __FILE__, __LINE__);                   \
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

template <typename T>
struct CsrHost {
    int n = 0;
    std::vector<int32_t> rp, ci;
    std::vector<T> vals;
};

template <typename T>
static CsrHost<T> fem_3d_27pt(int nx, int ny, int nz) {
    CsrHost<T> m;
    m.n = nx * ny * nz;
    m.rp.reserve(m.n + 1);
    m.ci.reserve((size_t)m.n * 27);
    m.vals.reserve((size_t)m.n * 27);
    m.rp.push_back(0);
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int row = (iz * ny + iy) * nx + ix;
                double diag = 0.0;
                std::vector<std::pair<int, double>> ent;
                ent.reserve(27);
                for (int dz = -1; dz <= 1; ++dz) {
                    int jz = iz + dz;
                    if (jz < 0 || jz >= nz) continue;
                    for (int dy = -1; dy <= 1; ++dy) {
                        int jy = iy + dy;
                        if (jy < 0 || jy >= ny) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int jx = ix + dx;
                            if (jx < 0 || jx >= nx) continue;
                            int col = (jz * ny + jy) * nx + jx;
                            if (col != row) {
                                double w = -1.0 / (double)(dx * dx + dy * dy + dz * dz);
                                ent.push_back({col, w});
                                diag -= w;
                            }
                        }
                    }
                }
                ent.push_back({row, diag + 1.0});
                std::sort(ent.begin(), ent.end());
                for (auto& kv : ent) {
                    m.ci.push_back(kv.first);
                    m.vals.push_back((T)kv.second);
                }
                m.rp.push_back((int32_t)m.ci.size());
            }
        }
    }
    return m;
}

template <typename T>
static CsrHost<T> skewed_powerlaw(int n) {
    CsrHost<T> m;
    m.n = n;
    uint64_t st = 0x5E11C5000001ULL;
    m.rp.reserve(n + 1);
    m.ci.reserve((size_t)n * 18);
    m.vals.reserve((size_t)n * 18);
    m.rp.push_back(0);
    for (int r = 0; r < n; ++r) {
        int deg = (r % 128 == 0) ? 256 : (r % 32 == 0) ? 64 : (r % 8 == 0) ? 20 : (4 + (r % 5));
        std::vector<int> cols;
        cols.reserve(deg);
        for (int j = 0; j < deg; ++j) cols.push_back((r + j * 997) % n);
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) {
            m.ci.push_back(c);
            m.vals.push_back((T)lcg(st));
        }
        m.rp.push_back((int32_t)m.ci.size());
    }
    return m;
}

template <typename T>
static CsrHost<T> block_sparse(int n, int b, int bpr, std::vector<int32_t>& ell_ci, std::vector<T>& ell_vals, int& ell_cols) {
    int mb = n / b;
    uint64_t st = 0xB10CE1100001ULL;
    std::vector<std::vector<int>> rb(mb);
    int max_b = 0;
    for (int br = 0; br < mb; ++br) {
        for (int k = 0; k < bpr; ++k) rb[br].push_back((br + k * 37) % mb);
        std::sort(rb[br].begin(), rb[br].end());
        rb[br].erase(std::unique(rb[br].begin(), rb[br].end()), rb[br].end());
        max_b = std::max(max_b, (int)rb[br].size());
    }
    ell_cols = max_b * b;
    ell_ci.assign((size_t)mb * max_b, -1);
    ell_vals.assign((size_t)n * ell_cols, (T)0);
    CsrHost<T> m;
    m.n = n;
    m.rp.push_back(0);
    for (int br = 0; br < mb; ++br) {
        for (size_t s = 0; s < rb[br].size(); ++s) {
            ell_ci[(size_t)br * max_b + s] = rb[br][s];
        }
    }
    for (int r = 0; r < n; ++r) {
        int br = r / b;
        for (size_t s = 0; s < rb[br].size(); ++s) {
            int bc = rb[br][s];
            for (int lc = 0; lc < b; ++lc) {
                T v = (T)lcg(st);
                m.ci.push_back(bc * b + lc);
                m.vals.push_back(v);
                ell_vals[(size_t)r * ell_cols + s * b + lc] = v;
            }
        }
        m.rp.push_back((int32_t)m.ci.size());
    }
    return m;
}

template <typename T>
static CsrHost<T> high_contrast_2d(int nx, int ny, double contrast) {
    CsrHost<T> m;
    int n = nx * ny;
    m.n = n;
    std::vector<double> kappa(n, 1.0);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            bool stripe = (iy % 8 == 3 && ix % 10 != 0) || (ix % 10 == 4 && iy >= 3 && iy + 3 < ny);
            if (stripe) kappa[iy * nx + ix] = contrast;
        }
    }
    m.rp.push_back(0);
    const int dxs[4] = {-1, 1, 0, 0};
    const int dys[4] = {0, 0, -1, 1};
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int i = iy * nx + ix;
            double ki = kappa[i], diag = 0.0;
            std::vector<std::pair<int, double>> ent;
            for (int d = 0; d < 4; ++d) {
                int jx = ix + dxs[d], jy = iy + dys[d];
                if (jx >= 0 && jx < nx && jy >= 0 && jy < ny) {
                    int j = jy * nx + jx;
                    double kj = kappa[j];
                    double w = 2.0 * ki * kj / (ki + kj);
                    ent.push_back({j, -w});
                    diag += w;
                } else {
                    diag += ki;
                }
            }
            ent.push_back({i, diag});
            std::sort(ent.begin(), ent.end());
            for (auto& kv : ent) {
                m.ci.push_back(kv.first);
                m.vals.push_back((T)kv.second);
            }
            m.rp.push_back((int32_t)m.ci.size());
        }
    }
    return m;
}

// Build cuSPARSE Sliced-ELL (slice_size=32, optional sigma row-length permutation)
template <typename T>
struct SellHost {
    int n, nnz, slice_size, num_slices;
    int64_t values_size;
    std::vector<int32_t> slice_offsets, col_ind;
    std::vector<T> vals;
};

template <typename T>
static SellHost<T> csr_to_sell_host(const CsrHost<T>& csr, int slice_size, int sigma) {
    int n = csr.n;
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    if (sigma > 1) {
        for (int s = 0; s < n; s += sigma) {
            int e = std::min(s + sigma, n);
            std::sort(perm.begin() + s, perm.begin() + e, [&](int a, int b) {
                return (csr.rp[a + 1] - csr.rp[a]) > (csr.rp[b + 1] - csr.rp[b]);
            });
        }
    }
    int ns = (n + slice_size - 1) / slice_size;
    SellHost<T> out;
    out.n = n;
    out.nnz = (int)csr.ci.size();
    out.slice_size = slice_size;
    out.num_slices = ns;
    out.slice_offsets.resize(ns + 1, 0);
    int64_t total = 0;
    for (int s = 0; s < ns; ++s) {
        int max_w = 0;
        for (int l = 0; l < slice_size; ++l) {
            int p = s * slice_size + l;
            if (p < n) {
                int r = perm[p];
                max_w = std::max(max_w, csr.rp[r + 1] - csr.rp[r]);
            }
        }
        total += (int64_t)max_w * slice_size;
        out.slice_offsets[s + 1] = (int32_t)total;
    }
    out.values_size = total;
    out.col_ind.assign(total, -1);
    out.vals.assign(total, (T)0);
    for (int s = 0; s < ns; ++s) {
        int off = out.slice_offsets[s];
        for (int l = 0; l < slice_size; ++l) {
            int p = s * slice_size + l;
            if (p >= n) break;
            int r = perm[p];
            int rs = csr.rp[r], re = csr.rp[r + 1];
            for (int k = 0; k < re - rs; ++k) {
                out.col_ind[off + k * slice_size + l] = csr.ci[rs + k];
                out.vals[off + k * slice_size + l] = csr.vals[rs + k];
            }
        }
    }
    return out;
}

template <typename T>
static void run_dtype(cusparseHandle_t sp, cudssHandle_t dss, const char* dtype_name, cudaDataType dt) {
    printf("\n====================================================================\n");
    printf("Native CUDA 12.8 Baseline (cuSPARSE + cuDSS) — dtype: %s\n", dtype_name);
    printf("====================================================================\n");
    T alpha = (T)1.0, beta = (T)0.0;

    // 1. Pillar 1a: FEM 48^3 CSR + SELL SpMV & CSR SpMM(K=32)
    {
        auto csr = fem_3d_27pt<T>(48, 48, 48);
        int n = csr.n, nnz = (int)csr.ci.size();
        auto sell = csr_to_sell_host(csr, 32, 256);

        int32_t *d_rp, *d_ci, *d_soff, *d_sci;
        T *d_vals, *d_svals, *d_x, *d_y, *d_B, *d_C;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_soff, (sell.num_slices + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sci, sell.values_size * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_svals, sell.values_size * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * 32 * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_C, (size_t)n * 32 * sizeof(T)));

        CHECK_CUDA(cudaMemcpy(d_rp, csr.rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, csr.ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, csr.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_soff, sell.slice_offsets.data(), (sell.num_slices + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sci, sell.col_ind.data(), sell.values_size * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_svals, sell.vals.data(), sell.values_size * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> ones(n, (T)1.0), bhost((size_t)n * 32, (T)0.5);
        CHECK_CUDA(cudaMemcpy(d_x, ones.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, bhost.data(), (size_t)n * 32 * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t mat_csr, mat_sell;
        cusparseDnVecDescr_t vec_x, vec_y;
        cusparseDnMatDescr_t mat_B, mat_C;
        CHECK_CUSPARSE(cusparseCreateCsr(&mat_csr, n, n, nnz, d_rp, d_ci, d_vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateSlicedEll(&mat_sell, n, n, nnz, sell.values_size, 32, d_soff, d_sci, d_svals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_x, n, d_x, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_y, n, d_y, dt));
        CHECK_CUSPARSE(cusparseCreateDnMat(&mat_B, n, 32, n, d_B, dt, CUSPARSE_ORDER_COL));
        CHECK_CUSPARSE(cusparseCreateDnMat(&mat_C, n, 32, n, d_C, dt, CUSPARSE_ORDER_COL));

        size_t buf1 = 0, buf2 = 0, buf3 = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, &buf1));
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_sell, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_SELL_ALG1, &buf2));
        CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_ALG_DEFAULT, &buf3));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max({buf1, buf2, buf3, (size_t)1})));

        double csr_spmv = bench_cuda(3, 15, [&] {
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        });
        double sell_spmv = bench_cuda(3, 15, [&] {
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_sell, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_SELL_ALG1, d_buf));
        });
        double csr_spmm = bench_cuda(2, 10, [&] {
            CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
        });
        printf("[P1a FEM 48^3 n=%d nnz=%d] cuSPARSE SpMV: CSR=%.3fms SELL=%.3fms | SpMM(K=32): CSR=%.3fms\n",
               n, nnz, csr_spmv, sell_spmv, csr_spmm);

        cudaFree(d_buf);
        cusparseDestroySpMat(mat_csr); cusparseDestroySpMat(mat_sell);
        cusparseDestroyDnVec(vec_x); cusparseDestroyDnVec(vec_y);
        cusparseDestroyDnMat(mat_B); cusparseDestroyDnMat(mat_C);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
        cudaFree(d_soff); cudaFree(d_sci); cudaFree(d_svals);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_B); cudaFree(d_C);
    }

    // 1b. Skewed Power-Law CSR vs SELL(sigma=1, 512)
    {
        auto csr = skewed_powerlaw<T>(131072);
        int n = csr.n, nnz = (int)csr.ci.size();
        auto s512 = csr_to_sell_host(csr, 32, 512);
        int32_t *d_rp, *d_ci, *d_soff, *d_sci;
        T *d_vals, *d_svals, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_soff, (s512.num_slices + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sci, s512.values_size * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_svals, s512.values_size * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, csr.rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, csr.ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, csr.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_soff, s512.slice_offsets.data(), (s512.num_slices + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sci, s512.col_ind.data(), s512.values_size * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_svals, s512.vals.data(), s512.values_size * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> ones(n, (T)1.0);
        CHECK_CUDA(cudaMemcpy(d_x, ones.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t mat_csr, mat_sell;
        cusparseDnVecDescr_t vec_x, vec_y;
        CHECK_CUSPARSE(cusparseCreateCsr(&mat_csr, n, n, nnz, d_rp, d_ci, d_vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateSlicedEll(&mat_sell, n, n, nnz, s512.values_size, 32, d_soff, d_sci, d_svals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_x, n, d_x, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_y, n, d_y, dt));

        size_t b1 = 0, b2 = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, &b1));
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_sell, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_SELL_ALG1, &b2));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max({b1, b2, (size_t)1})));

        double csr_ms = bench_cuda(3, 15, [&] {
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        });
        double sell_ms = bench_cuda(3, 15, [&] {
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_sell, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_SELL_ALG1, d_buf));
        });
        printf("[P1a Skewed n=%d nnz=%d] cuSPARSE SpMV: CSR=%.3fms SELL(σ=512)=%.3fms\n", n, nnz, csr_ms, sell_ms);

        cudaFree(d_buf);
        cusparseDestroySpMat(mat_csr); cusparseDestroySpMat(mat_sell);
        cusparseDestroyDnVec(vec_x); cusparseDestroyDnVec(vec_y);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
        cudaFree(d_soff); cudaFree(d_sci); cudaFree(d_svals);
        cudaFree(d_x); cudaFree(d_y);
    }

    // 2. Pillar 1b: Blocked-ELL (b=16, 32) CSR SpMV/SpMM + Blocked-ELL SpMM(K=32, 64)
    for (int b : {16, 32}) {
        int n = 32768;
        std::vector<int32_t> ell_ci;
        std::vector<T> ell_vals;
        int ell_cols = 0;
        auto csr = block_sparse<T>(n, b, 4, ell_ci, ell_vals, ell_cols);
        int nnz = (int)csr.ci.size();

        int32_t *d_rp, *d_ci, *d_eci;
        T *d_vals, *d_evals, *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_eci, ell_ci.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_evals, ell_vals.size() * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, csr.rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, csr.ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, csr.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eci, ell_ci.data(), ell_ci.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_evals, ell_vals.data(), ell_vals.size() * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> ones(n, (T)1.0);
        CHECK_CUDA(cudaMemcpy(d_x, ones.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cusparseSpMatDescr_t mat_csr, mat_bell;
        cusparseDnVecDescr_t vec_x, vec_y;
        CHECK_CUSPARSE(cusparseCreateCsr(&mat_csr, n, n, nnz, d_rp, d_ci, d_vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateBlockedEll(&mat_bell, n, n, b, ell_cols, d_eci, d_evals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_x, n, d_x, dt));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vec_y, n, d_y, dt));

        size_t bspmv = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, &bspmv));
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, std::max(bspmv, (size_t)1)));
        double csr_spmv = bench_cuda(3, 15, [&] {
            CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, vec_x, &beta, vec_y, dt, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));
        });
        cudaFree(d_buf);

        printf("[P1b Blocked-ELL b=%d n=%d nnz=%d] cuSPARSE CSR SpMV=%.3fms", b, n, nnz, csr_spmv);
        for (int K : {32, 64}) {
            T *d_B, *d_C;
            CHECK_CUDA(cudaMalloc(&d_B, (size_t)n * K * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_C, (size_t)n * K * sizeof(T)));
            std::vector<T> bh((size_t)n * K, (T)0.5);
            CHECK_CUDA(cudaMemcpy(d_B, bh.data(), (size_t)n * K * sizeof(T), cudaMemcpyHostToDevice));
            cusparseDnMatDescr_t mat_B, mat_C;
            CHECK_CUSPARSE(cusparseCreateDnMat(&mat_B, n, K, n, d_B, dt, CUSPARSE_ORDER_COL));
            CHECK_CUSPARSE(cusparseCreateDnMat(&mat_C, n, K, n, d_C, dt, CUSPARSE_ORDER_COL));
            size_t b1 = 0, b2 = 0;
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_ALG_DEFAULT, &b1));
            CHECK_CUSPARSE(cusparseSpMM_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_bell, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_BLOCKED_ELL_ALG1, &b2));
            CHECK_CUDA(cudaMalloc(&d_buf, std::max({b1, b2, (size_t)1})));
            double csr_mm = bench_cuda(2, 10, [&] {
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_csr, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
            });
            double bell_mm = bench_cuda(2, 10, [&] {
                CHECK_CUSPARSE(cusparseSpMM(sp, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat_bell, mat_B, &beta, mat_C, dt, CUSPARSE_SPMM_BLOCKED_ELL_ALG1, d_buf));
            });
            printf(" | SpMM(K=%d): CSR=%.3fms BELL=%.3fms", K, csr_mm, bell_mm);
            cudaFree(d_buf);
            cusparseDestroyDnMat(mat_B); cusparseDestroyDnMat(mat_C);
            cudaFree(d_B); cudaFree(d_C);
        }
        printf("\n");
        cusparseDestroySpMat(mat_csr); cusparseDestroySpMat(mat_bell);
        cusparseDestroyDnVec(vec_x); cusparseDestroyDnVec(vec_y);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
        cudaFree(d_eci); cudaFree(d_evals); cudaFree(d_x); cudaFree(d_y);
    }

    // 3. Pillar 2 reference: cuDSS direct Cholesky on the exact same high-contrast 128x128 PDE
    {
        double contrast = (dt == CUDA_R_64F) ? 1e6 : 1e3;
        auto csr = high_contrast_2d<T>(128, 128, contrast);
        int n = csr.n, nnz = (int)csr.ci.size();
        int32_t *d_rp, *d_ci;
        T *d_vals, *d_b, *d_x;
        CHECK_CUDA(cudaMalloc(&d_rp, (n + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ci, nnz * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_vals, nnz * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_b, n * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_rp, csr.rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, csr.ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, csr.vals.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        std::vector<T> bh(n, (T)1.0);
        CHECK_CUDA(cudaMemcpy(d_b, bh.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        cudssConfig_t cfg; cudssData_t data;
        cudssMatrix_t A, x, b;
        CHECK_CUDSS(cudssConfigCreate(&cfg));
        CHECK_CUDSS(cudssDataCreate(dss, &data));
        CHECK_CUDSS(cudssMatrixCreateCsr(&A, n, n, nnz, d_rp, nullptr, d_ci, d_vals, CUDA_R_32I, dt, CUDSS_MTYPE_SPD, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        CHECK_CUDSS(cudssMatrixCreateDn(&b, n, 1, n, d_b, dt, CUDSS_LAYOUT_COL_MAJOR));
        CHECK_CUDSS(cudssMatrixCreateDn(&x, n, 1, n, d_x, dt, CUDSS_LAYOUT_COL_MAJOR));

        auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_ANALYSIS, cfg, data, A, x, b));
        CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_FACTORIZATION, cfg, data, A, x, b));
        CHECK_CUDA(cudaDeviceSynchronize());
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double solve_ms = bench_cuda(2, 10, [&] {
            CHECK_CUDSS(cudssExecute(dss, CUDSS_PHASE_SOLVE, cfg, data, A, x, b));
        });
        printf("[P2 HighContrast 128x128 κ=%.0e] cuDSS Direct Cholesky: analyze+factor=%.2fms solve=%.3fms\n",
               contrast, setup_ms, solve_ms);

        cudssMatrixDestroy(A); cudssMatrixDestroy(b); cudssMatrixDestroy(x);
        cudssDataDestroy(dss, data); cudssConfigDestroy(cfg);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals); cudaFree(d_b); cudaFree(d_x);
    }
}

int main() {
    cusparseHandle_t sp;
    cudssHandle_t dss;
    CHECK_CUSPARSE(cusparseCreate(&sp));
    CHECK_CUDSS(cudssCreate(&dss));
    run_dtype<float>(sp, dss, "f32", CUDA_R_32F);
    run_dtype<double>(sp, dss, "f64", CUDA_R_64F);
    cudssDestroy(dss);
    cusparseDestroy(sp);
    return 0;
}
