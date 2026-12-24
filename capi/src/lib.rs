//! C/C++ ABI bindings for [`libresparse`](https://github.com/greenbrettmichael/libresparse).
//!
//! Exports a stable, panic-safe C99 ABI (`liblibresparse.so` / `liblibresparse.a` +
//! `include/libresparse.h`) designed for C and C++ consumers such as Ceres Solver, scientific
//! simulations, and language bindings (Python/Julia/C++).

#![allow(clippy::missing_safety_doc)]
#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu")),
    allow(dead_code, unused_imports, unreachable_code, unused_variables)
)]

use core::ffi::c_char;

#[macro_use]
pub mod types;
pub mod blas;
pub mod complex;
pub mod context;
pub mod dense_solvers;
pub mod distributed;
pub mod error;
pub mod id_cur;
pub mod iterative;
pub mod nystrom;
pub mod sparse_solvers;
pub mod tensor;
pub mod tensor_core;
pub mod tier13;
pub mod tier14;
pub mod tier15;
pub mod tier16;
pub mod tier17;
pub mod tier7_11;
pub mod trace;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Return the NUL-terminated library version string (e.g. `"0.1.0"`).
#[unsafe(no_mangle)]
pub extern "C" fn ls_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the major semantic version component.
#[unsafe(no_mangle)]
pub extern "C" fn ls_version_major() -> u32 {
    env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or(0)
}

/// Return the minor semantic version component.
#[unsafe(no_mangle)]
pub extern "C" fn ls_version_minor() -> u32 {
    env!("CARGO_PKG_VERSION_MINOR").parse().unwrap_or(0)
}

/// Return the patch semantic version component.
#[unsafe(no_mangle)]
pub extern "C" fn ls_version_patch() -> u32 {
    env!("CARGO_PKG_VERSION_PATCH").parse().unwrap_or(0)
}
