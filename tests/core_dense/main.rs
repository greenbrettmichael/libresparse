//! Integration test suite: core API, interop, BLAS, dense factorizations, dense spectral, and batched solvers.

#[cfg(any(
    feature = "cuda",
    feature = "wgpu",
    all(feature = "metal-native", target_vendor = "apple")
))]
#[macro_use]
#[path = "../common/mod.rs"]
mod common;

#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod api_ergonomics;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod batched;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod blas1_spmv_pcg;
#[cfg(any(
    feature = "cuda",
    feature = "wgpu",
    all(feature = "metal-native", target_vendor = "apple")
))]
mod dense_blas_cholesky_qr;
#[cfg(any(
    feature = "cuda",
    feature = "wgpu",
    all(feature = "metal-native", target_vendor = "apple")
))]
mod dense_lu_ldlt_rank;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod dense_spectral;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod gpu_interop;
#[cfg(all(
    any(feature = "cuda", feature = "wgpu"),
    any(
        feature = "nalgebra-interop",
        feature = "sprs-interop",
        feature = "faer-interop"
    )
))]
mod interop;
mod unsupported_precision;
