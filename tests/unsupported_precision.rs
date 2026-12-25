//! Verifies that calling `f64` operations on a GPU device without hardware FP64
//! (`shaderFloat64` / native FP64) fails eagerly with [`LibreSparseError::UnsupportedPrecision`]
//! instead of compiling/launching unsupported GPU shaders.

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_rejects_unsupported_f64_operations() {
    use libresparse::{
        BatchedDenseMatrix, Complex, ComplexDenseMatrix, CsrMatrix, DenseMatrix, DeviceVec, EigJob,
        GmresConfig, GpuContext, IdentityPreconditioner, IterativeConfig, LibreSparseError,
        MultiGpuContext, MultiGpuSparseCholesky, Ordering, RefinementConfig, SparseCholesky,
        SparseLdlt, SparseLu, Transpose, Uplo, WgpuDevice, axpy, bicgstab_solve, dot, expm, gemm,
        gemv, getrf, gmres_solve, lyap, mixed_precision_dense_cholesky_solve, nrm2, pcg_solve,
        potrf, potrf_strided_batched, qr_solve, syevd,
    };

    let ctx = GpuContext::wgpu();
    if ctx.supports_f64() {
        // Device supports native FP64 (e.g. CUDA/HIP/Vulkan with shaderFloat64);
        // the `wgpu_spirv_f64` suites verify full numerical accuracy on these devices.
        return;
    }
    let client = ctx.client();

    macro_rules! assert_unsupported {
        ($expr:expr) => {
            match $expr {
                Err(LibreSparseError::UnsupportedPrecision(_)) => {}
                other => panic!(
                    "expected Err(LibreSparseError::UnsupportedPrecision(_)) for {}, got {:?}",
                    stringify!($expr),
                    other.err()
                ),
            }
        };
    }

    // Infallible memory containers must not hang or panic on non-FP64 devices.
    let x = DeviceVec::<f64>::from_slice(client, &[1.0, 2.0]);
    let mut y = DeviceVec::<f64>::zeros(client, 2);
    let _y_clone = y.clone_device(client);
    let mut d_mat = DenseMatrix::<f64>::identity(client, 2);
    let d_rhs = DenseMatrix::<f64>::zeros(client, 2, 2);
    let mut d_out = DenseMatrix::<f64>::zeros(client, 2, 2);
    let mut b_mat = BatchedDenseMatrix::<f64>::zeros(client, 2, 2, 2);

    // 1. Container upload constructors
    assert_unsupported!(CsrMatrix::<f64>::from_host(
        client,
        2,
        2,
        &[0, 1, 2],
        &[0, 1],
        &[4.0, 4.0]
    ));
    assert_unsupported!(DenseMatrix::<f64>::from_col_major(
        client,
        2,
        2,
        &[4.0, 0.0, 0.0, 4.0]
    ));
    assert_unsupported!(BatchedDenseMatrix::<f64>::from_col_major(
        client, 2, 2, 2, &[1.0; 8]
    ));
    assert_unsupported!(ComplexDenseMatrix::<f64>::from_col_major(
        client,
        2,
        2,
        &[Complex::new(1.0, 0.0); 4]
    ));

    // 2. BLAS-1
    assert_unsupported!(dot(client, &x, &y));
    assert_unsupported!(nrm2(client, &x));
    assert_unsupported!(axpy(client, 2.0, &x, &mut y));

    // 3. Dense BLAS-2 / BLAS-3 & Direct Solvers / Spectral
    assert_unsupported!(gemv(
        client,
        Transpose::NoTrans,
        1.0,
        &d_mat,
        &x,
        0.0,
        &mut y
    ));
    assert_unsupported!(gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        1.0,
        &d_mat,
        &d_rhs,
        0.0,
        &mut d_out
    ));
    assert_unsupported!(potrf(client, &mut d_mat));
    assert_unsupported!(getrf(client, &mut d_mat));
    assert_unsupported!(qr_solve(client, &d_mat, &x));
    assert_unsupported!(syevd(client, EigJob::ValuesOnly, Uplo::Lower, &d_mat));

    // 4. Batched
    assert_unsupported!(potrf_strided_batched(client, &mut b_mat));

    // 5. Sparse Direct
    let rp = [0i32, 1, 2];
    let ci = [0i32, 1];
    assert_unsupported!(SparseCholesky::<f64>::analyze(
        client,
        2,
        &rp,
        &ci,
        Ordering::Natural
    ));
    assert_unsupported!(SparseLdlt::<f64>::analyze(
        client,
        2,
        &rp,
        &ci,
        Ordering::Natural
    ));
    assert_unsupported!(SparseLu::<f64>::analyze(
        client,
        2,
        &rp,
        &ci,
        Ordering::Natural
    ));

    // 6. Iterative solvers (matrix-free DenseMatrix operator)
    let icfg = IterativeConfig::default();
    let gcfg = GmresConfig::default();
    let id_pre = IdentityPreconditioner;
    assert_unsupported!(pcg_solve(client, &d_mat, &id_pre, &x, &mut y, &icfg));
    assert_unsupported!(gmres_solve(client, &d_mat, &id_pre, &x, &mut y, &gcfg));
    assert_unsupported!(bicgstab_solve(client, &d_mat, &id_pre, &x, &mut y, &icfg));

    // 7. Matrix functions, Control, Refinement
    assert_unsupported!(expm(client, &d_mat));
    assert_unsupported!(lyap(client, &d_mat, &d_rhs));
    assert_unsupported!(mixed_precision_dense_cholesky_solve(
        client,
        &d_mat,
        &x,
        &mut y,
        &RefinementConfig::default()
    ));

    // 8. Multi-GPU / Distributed
    let mg = MultiGpuContext::from_wgpu_devices(&[WgpuDevice::default(), WgpuDevice::default()])
        .unwrap();
    assert!(!mg.supports_f64());
    assert_unsupported!(MultiGpuSparseCholesky::<f64>::analyze(
        &mg,
        2,
        &rp,
        &ci,
        Ordering::Natural
    ));
}
