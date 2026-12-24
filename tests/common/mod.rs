//! Shared multi-backend test utilities for `libresparse` integration tests.

#![allow(dead_code)]

use cubecl::prelude::*;

pub trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    fn is_f64() -> bool {
        false
    }
}

impl TestFloat for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
    fn is_f64() -> bool {
        true
    }
}

#[cfg(feature = "wgpu")]
pub fn shared_wgpu_client() -> Client {
    use std::sync::OnceLock;
    static CLIENT: OnceLock<Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| libresparse::GpuContext::wgpu().into_client())
        .clone()
}

/// Generates `cuda_f64`, `cuda_f32`, `wgpu_spirv_f64`, and `wgpu_f32` test modules
/// for a list of `(test_name => check_fn)` pairs where each `check_fn` has signature
/// `fn<F: TestFloat>(&Client)`.
#[macro_export]
macro_rules! backend_tests {
    ($($test_name:ident => $check_fn:ident),+ $(,)?) => {
        macro_rules! __emit_backend_mod {
            ($mod_name:ident, $get_client:expr, $float:ty) => {
                mod $mod_name {
                    use super::*;
                    $(
                        #[test]
                        fn $test_name() {
                            let client = $get_client;
                            $check_fn::<$float>(&client);
                        }
                    )+
                }
            };
        }

        #[cfg(feature = "cuda")]
        __emit_backend_mod!(
            cuda_f64,
            libresparse::GpuContext::cuda_default().into_client(),
            f64
        );

        #[cfg(feature = "cuda")]
        __emit_backend_mod!(
            cuda_f32,
            libresparse::GpuContext::cuda_default().into_client(),
            f32
        );

        #[cfg(feature = "hip")]
        __emit_backend_mod!(
            hip_f64,
            libresparse::GpuContext::hip_default().into_client(),
            f64
        );

        #[cfg(feature = "hip")]
        __emit_backend_mod!(
            hip_f32,
            libresparse::GpuContext::hip_default().into_client(),
            f32
        );

        #[cfg(all(feature = "metal-native", target_vendor = "apple"))]
        __emit_backend_mod!(
            metal_native_f32,
            libresparse::GpuContext::metal_native_default().into_client(),
            f32
        );

        #[cfg(feature = "wgpu-spirv")]
        __emit_backend_mod!(
            wgpu_spirv_f64,
            $crate::common::shared_wgpu_client(),
            f64
        );

        #[cfg(feature = "wgpu")]
        __emit_backend_mod!(
            wgpu_f32,
            $crate::common::shared_wgpu_client(),
            f32
        );
    };
}
