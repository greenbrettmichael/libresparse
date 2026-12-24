//! Integration tests for zero-copy external GPU buffer export and D2D interop (`gpu_interop`:
//! CUDA `CUdeviceptr` views & `cuMemcpyDtoD_v2`, WGPU `wgpu::Buffer` views & shared `WgpuSetup`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

#[allow(dead_code, unused_imports)]
mod suite {
    use cubecl::prelude::*;
    use libresparse::{
        Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, CsrMatrix, CsrMatrix64,
        CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, ExpmvConfig, LdltConfig, Ordering,
        PolarConfig, SparseCholesky64, SparseLdlt64, SparseLu64, SparseLuConfig, SparseQr64,
        SqrtmConfig, Transpose, Uplo, csr_geam_i64, csr_spgemm_i64, csr_spmm_i64, csr_spmv_op_i64,
        csr_sptrsv_i64, csr_transpose_i64, expm, expmv, expmv_symmetric, gemm, polar, sqrtm, zexpm,
        zexpmv, zgemm, zsqrtm,
    };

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

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn mat_fro_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn mat_fro_norm(a: &[f64]) -> f64 {
        a.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Build a 2D 5-point Dirichlet Laplacian of size `gx * gy` in i64 CSR.
    fn laplacian_2d_i64<F: TestFloat>(gx: usize, gy: usize) -> (usize, Vec<i64>, Vec<i64>, Vec<F>) {
        let n = gx * gy;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(5 * n);
        let mut values = Vec::with_capacity(5 * n);
        row_ptr.push(0i64);
        for y in 0..gy {
            for x in 0..gx {
                let i = y * gx + x;
                if y > 0 {
                    col_idx.push((i - gx) as i64);
                    values.push(F::from_f64(-1.0));
                }
                if x > 0 {
                    col_idx.push((i - 1) as i64);
                    values.push(F::from_f64(-1.0));
                }
                col_idx.push(i as i64);
                values.push(F::from_f64(4.0));
                if x + 1 < gx {
                    col_idx.push((i + 1) as i64);
                    values.push(F::from_f64(-1.0));
                }
                if y + 1 < gy {
                    col_idx.push((i + gx) as i64);
                    values.push(F::from_f64(-1.0));
                }
                row_ptr.push(col_idx.len() as i64);
            }
        }
        (n, row_ptr, col_idx, values)
    }

    // ============================================================================
    // Pillar 3: Zero-Copy External GPU Buffer Interop (CUDA & WGPU)
    // ============================================================================

    #[cfg(feature = "cuda")]
    pub fn check_cuda_zero_copy_interop<F: TestFloat>(
        client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    ) {
        use libresparse::{
            GpuMemoryKind, complex_dense_as_cuda_views, complex_vec_as_cuda_views,
            csr_update_values_from_cuda_ptr, csr_values_as_cuda_view,
            csr64_update_values_from_cuda_ptr, csr64_values_as_cuda_view, cuda_ctx_synchronize,
            cuda_device_alloc, cuda_device_free, cuda_memcpy_dtoh, cuda_memcpy_htod,
            dense_as_cuda_view, dense_copy_to_cuda_ptr, dense_from_cuda_ptr, vec_as_cuda_view,
            vec_copy_to_cuda_ptr, vec_from_cuda_ptr,
        };

        let n = 64usize;
        let host_in: Vec<F> = (0..n).map(|i| F::from_f64(1.5 * i as f64 - 10.0)).collect();
        let nbytes = n * core::mem::size_of::<F>();

        // 1. Allocate external CUDA pointer, upload via driver API, import via D2D (no host staging)
        let ext_in = cuda_device_alloc(nbytes).unwrap();
        let ext_out = cuda_device_alloc(nbytes).unwrap();
        let src_bytes =
            unsafe { core::slice::from_raw_parts(host_in.as_ptr().cast::<u8>(), nbytes) };
        unsafe { cuda_memcpy_htod(ext_in, src_bytes).unwrap() };
        cuda_ctx_synchronize().unwrap();

        let v = unsafe { vec_from_cuda_ptr::<F>(client, ext_in, n).unwrap() };

        // 2. Export zero-copy CUDA buffer view and verify descriptor + direct driver readback
        let view = vec_as_cuda_view(client, &v).unwrap();
        let desc = view.as_desc();
        assert_eq!(desc.kind, GpuMemoryKind::CudaDevicePtr);
        assert_eq!(desc.size_bytes as usize, nbytes);
        assert_eq!(desc.handle, view.cu_device_ptr());
        assert_ne!(desc.handle, 0);

        let mut readback = vec![F::from_f64(0.0); n];
        let dst_bytes =
            unsafe { core::slice::from_raw_parts_mut(readback.as_mut_ptr().cast::<u8>(), nbytes) };
        unsafe { cuda_memcpy_dtoh(dst_bytes, view.cu_device_ptr()).unwrap() };
        drop(view);
        for i in 0..n {
            assert_eq!(readback[i].to_f64_val(), host_in[i].to_f64_val());
        }

        // 3. Write back from DeviceVec directly to external CUDA pointer via D2D
        unsafe { vec_copy_to_cuda_ptr(client, &v, ext_out).unwrap() };
        let mut readback2 = vec![F::from_f64(0.0); n];
        let dst_bytes2 =
            unsafe { core::slice::from_raw_parts_mut(readback2.as_mut_ptr().cast::<u8>(), nbytes) };
        unsafe { cuda_memcpy_dtoh(dst_bytes2, ext_out).unwrap() };
        for i in 0..n {
            assert_eq!(readback2[i].to_f64_val(), host_in[i].to_f64_val());
        }

        // 4. DenseMatrix D2D import/export + view
        let dm = unsafe { dense_from_cuda_ptr::<F>(client, 8, 8, ext_in).unwrap() };
        let dview = dense_as_cuda_view(client, &dm).unwrap();
        assert_eq!(dview.byte_len() as usize, nbytes);
        drop(dview);
        unsafe { dense_copy_to_cuda_ptr(client, &dm, ext_out).unwrap() };

        // 5. CSR & CSR64 in-place D2D values update from external CUdeviceptr
        let rp32 = vec![0i32, 2, 4];
        let ci32 = vec![0i32, 1, 0, 1];
        let init_vals: Vec<F> = vec![F::from_f64(1.0); 4];
        let mut csr32 =
            CsrMatrix::<RCuda, F>::from_host(client, 2, 2, &rp32, &ci32, &init_vals).unwrap();
        let c32_view = csr_values_as_cuda_view(client, &csr32).unwrap();
        assert_eq!(c32_view.byte_len() as usize, 4 * core::mem::size_of::<F>());
        drop(c32_view);
        unsafe { csr_update_values_from_cuda_ptr(client, &mut csr32, ext_in).unwrap() };

        let rp64 = vec![0i64, 2, 4];
        let ci64 = vec![0i64, 1, 0, 1];
        let mut csr64 =
            CsrMatrix64::<RCuda, F>::from_host(client, 2, 2, &rp64, &ci64, &init_vals).unwrap();
        let c64_view = csr64_values_as_cuda_view(client, &csr64).unwrap();
        assert_eq!(c64_view.byte_len() as usize, 4 * core::mem::size_of::<F>());
        drop(c64_view);
        unsafe { csr64_update_values_from_cuda_ptr(client, &mut csr64, ext_in).unwrap() };

        // 6. Complex views
        let cv = ComplexDeviceVec::<RCuda, F>::zeros(client, 8);
        let (vr, vi) = complex_vec_as_cuda_views(client, &cv).unwrap();
        assert_eq!(vr.byte_len() as usize, 8 * core::mem::size_of::<F>());
        assert_eq!(vi.byte_len() as usize, 8 * core::mem::size_of::<F>());
        let cd = ComplexDenseMatrix::<RCuda, F>::zeros(client, 4, 4);
        let (dr, di) = complex_dense_as_cuda_views(client, &cd).unwrap();
        assert_eq!(dr.byte_len() as usize, 16 * core::mem::size_of::<F>());
        assert_eq!(di.byte_len() as usize, 16 * core::mem::size_of::<F>());

        unsafe {
            cuda_device_free(ext_in).unwrap();
            cuda_device_free(ext_out).unwrap();
        }
    }

    #[cfg(feature = "cuda")]
    type RCuda = cubecl::cuda::CudaRuntime;

    #[cfg(feature = "wgpu")]
    pub fn shared_wgpu_client_and_setup() -> &'static (
        ComputeClient<cubecl::wgpu::WgpuRuntime>,
        cubecl::wgpu::WgpuSetup,
    ) {
        static SHARED: std::sync::OnceLock<(
            ComputeClient<cubecl::wgpu::WgpuRuntime>,
            cubecl::wgpu::WgpuSetup,
        )> = std::sync::OnceLock::new();
        SHARED.get_or_init(|| {
            let (ctx, setup) =
                libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu_with_setup();
            (ctx.client().clone(), setup)
        })
    }

    #[cfg(feature = "wgpu")]
    pub fn check_wgpu_zero_copy_interop<F: TestFloat>(
        client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
        setup: &cubecl::wgpu::WgpuSetup,
    ) {
        use libresparse::{
            GpuMemoryKind, csr_values_as_wgpu_view, csr64_values_as_wgpu_view, dense_as_wgpu_view,
            dense_copy_to_wgpu_buffer, dense_from_wgpu_buffer, vec_as_wgpu_view,
            vec_copy_to_wgpu_buffer, vec_from_wgpu_buffer,
        };

        let n = 32usize;
        let host_in: Vec<F> = (0..n).map(|i| F::from_f64(2.0 * i as f64 + 1.0)).collect();
        let nbytes = (n * core::mem::size_of::<F>()) as u64;

        let v = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::from_slice(client, &host_in);
        let view = vec_as_wgpu_view(client, &v).unwrap();
        let desc = view.as_desc();
        assert_eq!(desc.kind, GpuMemoryKind::WgpuBuffer);
        assert_eq!(desc.size_bytes, nbytes);
        assert_ne!(desc.handle, 0);

        // Zero-host-roundtrip D2D copy into a new DeviceVec via WgpuBufferView's wgpu::Buffer
        let v_copy = vec_from_wgpu_buffer::<F>(
            client,
            &setup.device,
            &setup.queue,
            view.wgpu_buffer(),
            view.offset(),
            n,
        )
        .unwrap();
        drop(view);
        let back = v_copy.to_vec(client).unwrap();
        for i in 0..n {
            assert_eq!(back[i].to_f64_val(), host_in[i].to_f64_val());
        }

        // Write back into another libresparse buffer's underlying wgpu::Buffer via D2D
        let v_dst = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, n);
        let dst_view = vec_as_wgpu_view(client, &v_dst).unwrap();
        vec_copy_to_wgpu_buffer(
            client,
            &setup.device,
            &setup.queue,
            &v,
            dst_view.wgpu_buffer(),
            dst_view.offset(),
        )
        .unwrap();
        drop(dst_view);
        let back2 = v_dst.to_vec(client).unwrap();
        for i in 0..n {
            assert_eq!(back2[i].to_f64_val(), host_in[i].to_f64_val());
        }

        // DenseMatrix & CSR/CSR64 views + D2D
        let dm =
            DenseMatrix::<cubecl::wgpu::WgpuRuntime, F>::from_col_major(client, 4, 8, &host_in)
                .unwrap();
        let dview = dense_as_wgpu_view(client, &dm).unwrap();
        let dm2 = dense_from_wgpu_buffer::<F>(
            client,
            &setup.device,
            &setup.queue,
            4,
            8,
            dview.wgpu_buffer(),
            dview.offset(),
        )
        .unwrap();
        drop(dview);
        let dm_dst = DenseMatrix::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, 4, 8);
        let dm_dst_view = dense_as_wgpu_view(client, &dm_dst).unwrap();
        dense_copy_to_wgpu_buffer(
            client,
            &setup.device,
            &setup.queue,
            &dm2,
            dm_dst_view.wgpu_buffer(),
            dm_dst_view.offset(),
        )
        .unwrap();
        drop(dm_dst_view);
        let dm_back = dm_dst.to_col_major_vec(client).unwrap();
        for i in 0..n {
            assert_eq!(dm_back[i].to_f64_val(), host_in[i].to_f64_val());
        }

        let rp32 = vec![0i32, 2, 4];
        let ci32 = vec![0i32, 1, 0, 1];
        let vals = vec![F::from_f64(1.0); 4];
        let csr32 =
            CsrMatrix::<cubecl::wgpu::WgpuRuntime, F>::from_host(client, 2, 2, &rp32, &ci32, &vals)
                .unwrap();
        let c32v = csr_values_as_wgpu_view(client, &csr32).unwrap();
        assert_eq!(c32v.byte_len() as usize, 4 * core::mem::size_of::<F>());
        drop(c32v);

        let rp64 = vec![0i64, 2, 4];
        let ci64 = vec![0i64, 1, 0, 1];
        let csr64 = CsrMatrix64::<cubecl::wgpu::WgpuRuntime, F>::from_host(
            client, 2, 2, &rp64, &ci64, &vals,
        )
        .unwrap();
        let c64v = csr64_values_as_wgpu_view(client, &csr64).unwrap();
        assert_eq!(c64v.byte_len() as usize, 4 * core::mem::size_of::<F>());
    }
}

use suite::*;
#[cfg(feature = "cuda")]
#[test]
fn cuda_zero_copy_interop_f64_and_f32() {
    use cubecl::Runtime;
    let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
    check_cuda_zero_copy_interop::<f64>(&client);
    check_cuda_zero_copy_interop::<f32>(&client);
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_zero_copy_interop_f32() {
    let (client, setup) = shared_wgpu_client_and_setup();
    check_wgpu_zero_copy_interop::<f32>(client, setup);
}

#[cfg(feature = "wgpu-spirv")]
#[test]
fn wgpu_spirv_zero_copy_interop_f64() {
    let (client, setup) = shared_wgpu_client_and_setup();
    check_wgpu_zero_copy_interop::<f64>(client, setup);
}
