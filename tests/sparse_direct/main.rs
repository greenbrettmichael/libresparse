//! Integration test suite: sparse formats, sparse ops, CSR64, BSR/VBSR, sparse direct solvers, banded, and tensor cores.

#![cfg(any(feature = "cuda", feature = "wgpu"))]

#[macro_use]
#[path = "../common/mod.rs"]
mod common;

mod banded;
mod bsr_and_vbsr;
mod csr64;
mod sparse_cholesky;
mod sparse_direct;
mod sparse_formats;
mod sparse_ops;
mod tensor_core;
