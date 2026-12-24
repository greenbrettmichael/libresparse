# C / C++ ABI (`libresparse-capi`)

`capi/` exports a stable, panic-safe **C99 ABI** (`liblibresparse.so` / `liblibresparse.a`) with a single-header interface (`capi/include/libresparse.h`) and CMake support, designed for C/C++ scientific software such as Ceres Solver, FEM codes, and FFI wrappers.

## Building & Testing

```bash
# Build shared & static C libraries (CUDA + Vulkan SPIR-V)
cargo build --release -p libresparse-capi --features cuda,wgpu-spirv

# Compile & run the strict C99 test suite and C++17 Ceres-style LM example
cmake -S capi -B capi/build
cmake --build capi/build
ctest --test-dir capi/build --output-on-failure
```

## Coverage

`include/libresparse.h` exposes opaque handles (`ls_ctx_t`, `ls_vec_t`, `ls_csr_t`, `ls_dense_t`, `ls_precond_t`, `ls_chol_t`, `ls_ldlt_t`, `ls_lu_t`, `ls_qr_t`, `ls_mg_ctx_t`, `ls_mg_chol_t`, etc.) with `ls_status_t` error codes and thread-local `ls_last_error()` diagnostics across:

- Runtime backend selection (`LS_BACKEND_CUDA`, `LS_BACKEND_WGPU_SPIRV`, `LS_BACKEND_WGPU`) and precision (`LS_F32`, `LS_F64`)
- Dense BLAS/LAPACK, Tensor Core mixed-precision GEMM/SpMM/SDDMM, strided & variable-size batched ops, rank updates
- Sparse CSR/CSR64/BSR/SELL-C-σ/Blocked-ELL algebra, sparse direct (`Cholesky`, `LDL^T`, `LU`, `QR`, banded `gtsv2`/`gpsv`, batched, Schur, hybrid OOC)
- Preconditioners (AMG, Schwarz, `ParIC(0)`/`ParILU(0)`, `IC(k)`/`ILU(k)`/`ILUT`, `SPAI`/`AINV`, `Nyström`) & Krylov solvers
- Spectral (`syevd`, `sygvd`, `gesvd`, `geev`, `LOBPCG`, `Lanczos`, `Arnoldi`, `rSVD`, `ID`/`CUR`, `Tucker`/`CP`/`TT`, `Hutch++`/`XTrace`/`XDiag`)
- Complex arithmetic, matrix functions & control (`expm`, `sqrtm`, `polar`, `logm`, `powm`, `sylvester`, `lyap`, `care`, `dare`)
- Optimization (`LM`, `Dogleg`, `JFNK`, `Anderson`, `ADMM QP`) & Multi-GPU (`ls_mg_*`)

## C99 Quickstart

```c
#include <stdio.h>
#include "libresparse.h"

int main(void) {
    ls_ctx_t *ctx = NULL;
    if (ls_ctx_create(LS_BACKEND_CUDA, 0, &ctx) != LS_OK) {
        fprintf(stderr, "init failed: %s\n", ls_last_error());
        return 1;
    }

    const uint32_t row_ptr[] = {0, 2, 4};
    const uint32_t col_idx[] = {0, 1, 0, 1};
    const double vals[] = {4.0, 1.0, 1.0, 3.0};
    const double rhs[]  = {1.0, 2.0};
    double sol[2] = {0.0, 0.0};

    ls_csr_t *A = NULL;
    ls_vec_t *b = NULL, *x = NULL;
    ls_chol_t *chol = NULL;

    ls_csr_from_host(ctx, LS_F64, 2, 2, 4, row_ptr, col_idx, vals, &A);
    ls_vec_from_host(ctx, LS_F64, 2, rhs, &b);
    ls_vec_zeros(ctx, LS_F64, 2, &x);

    ls_chol_analyze(ctx, A, LS_ORDERING_AMD, &chol);
    ls_chol_factorize(ctx, chol, A);
    ls_chol_solve(ctx, chol, b, x);
    ls_vec_to_host(ctx, x, sol);

    printf("x = [%.6f, %.6f]\n", sol[0], sol[1]);

    ls_chol_destroy(chol);
    ls_vec_destroy(x);
    ls_vec_destroy(b);
    ls_csr_destroy(A);
    ls_ctx_destroy(ctx);
    return 0;
}
```
