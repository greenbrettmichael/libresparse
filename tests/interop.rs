//! Ecosystem interoperability tests for optional feature flags:
//! `nalgebra-interop`, `sprs-interop`, and `faer-interop` (`all-interop`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]
#![cfg(any(
    feature = "nalgebra-interop",
    feature = "sprs-interop",
    feature = "faer-interop"
))]

use libresparse::prelude::*;

#[cfg(feature = "nalgebra-interop")]
fn run_nalgebra_interop<R: Backend>(ctx: &GpuContext<R>) {
    use libresparse::gemv;
    use nalgebra::{DMatrix, DVector, SMatrix, SVector};

    // Contiguous DMatrix & DVector round-trip + GPU gemv.
    let a_na = DMatrix::from_row_slice(3, 3, &[4.0f32, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0]);
    let x_na = DVector::from_vec(vec![1.0f32, 2.0, 3.0]);

    let a_gpu = DenseMatrix::from_nalgebra(ctx, &a_na);
    let x_gpu = DeviceVec::from_nalgebra(ctx, &x_na);
    let mut y_gpu = ctx.zeros::<f32>(3);

    gemv(
        ctx,
        Transpose::NoTrans,
        1.0f32,
        &a_gpu,
        &x_gpu,
        0.0f32,
        &mut y_gpu,
    )
    .unwrap();
    let y_na = y_gpu.to_nalgebra(ctx).unwrap();
    let expected = &a_na * &x_na;
    for i in 0..3 {
        assert!((y_na[i] - expected[i]).abs() < 1e-5);
    }

    // Matrix download matches exactly.
    let a_back = a_gpu.to_nalgebra(ctx).unwrap();
    assert_eq!(a_back, a_na);

    // Non-contiguous strided submatrix view (rows 1..3, cols 0..2 of 3x3).
    let sub_view = a_na.view((1, 0), (2, 2));
    let sub_gpu = DenseMatrix::from_nalgebra(ctx, &sub_view);
    let sub_back = sub_gpu.to_nalgebra(ctx).unwrap();
    assert_eq!(sub_back, sub_view.into_owned());

    // Fixed-size SMatrix and SVector upload.
    let s_mat = SMatrix::<f32, 2, 2>::new(2.0, 3.0, 4.0, 5.0);
    let s_vec = SVector::<f32, 2>::new(10.0, 20.0);
    let s_mat_gpu = DenseMatrix::from_nalgebra(ctx, &s_mat);
    let s_vec_gpu = DeviceVec::from_nalgebra(ctx, &s_vec);
    assert_eq!(
        s_mat_gpu.to_col_major_vec(ctx).unwrap(),
        vec![2.0, 4.0, 3.0, 5.0]
    );
    assert_eq!(s_vec_gpu.to_vec(ctx).unwrap(), vec![10.0, 20.0]);
}

#[cfg(feature = "sprs-interop")]
fn run_sprs_interop<R: Backend>(ctx: &GpuContext<R>) {
    use sprs::TriMat;

    // Build a 4x4 SPD tridiagonal matrix via sprs TriMat -> CSR & CSC.
    let mut tri = TriMat::<f32>::new((4, 4));
    for i in 0..4 {
        tri.add_triplet(i, i, 4.0);
        if i + 1 < 4 {
            tri.add_triplet(i, i + 1, -1.0);
            tri.add_triplet(i + 1, i, -1.0);
        }
    }
    let csr_host = tri.to_csr::<usize>();
    let csc_host = tri.to_csc::<usize>();

    // Upload from CSR and CSC; both produce identical sorted GPU CSR matrices.
    let gpu_from_csr = CsrMatrix::from_sprs(ctx, &csr_host).unwrap();
    let gpu_from_csc = CsrMatrix::from_sprs(ctx, &csc_host).unwrap();
    assert!(gpu_from_csr.is_sorted());
    assert!(gpu_from_csc.is_sorted());

    // Solve A * x = b using SparseCholesky on the sprs-ingested matrix.
    let b = ctx.vec_from_slice(&[3.0f32, 2.0, 2.0, 3.0]);
    let mut x = ctx.zeros::<f32>(4);
    let mut chol = SparseCholesky::analyze_csr(ctx, &gpu_from_csc, Ordering::Amd).unwrap();
    chol.factorize(ctx, &gpu_from_csc).unwrap();
    chol.solve(ctx, &b, &mut x).unwrap();
    for v in x.to_vec(ctx).unwrap() {
        assert!((v - 1.0).abs() < 1e-4, "expected 1.0, got {v}");
    }

    // Round-trip back to sprs::CsMat.
    let back = gpu_from_csr.to_sprs(ctx).unwrap();
    assert_eq!(back.shape(), (4, 4));
    assert_eq!(back.nnz(), csr_host.nnz());
    assert_eq!(back.data(), csr_host.data());
    assert_eq!(back.indices(), csr_host.indices());

    // Sliced CsMatView upload (rows 1..3).
    let view = csr_host.slice_outer(1..3);
    let gpu_view = CsrMatrix::from_sprs(ctx, &view).unwrap();
    assert_eq!(gpu_view.nrows(), 2);
    assert_eq!(gpu_view.ncols(), 4);
    assert_eq!(gpu_view.nnz(), 6);
}

#[cfg(feature = "faer-interop")]
fn run_faer_interop<R: Backend>(ctx: &GpuContext<R>) {
    use faer::sparse::{SparseRowMat, Triplet};
    use faer::{Col, Mat};
    use libresparse::gemv;

    // Dense Mat & Col round-trip (including submatrix MatRef).
    let a_faer = Mat::from_fn(3, 3, |r, c| match (r, c) {
        (0, 0) | (1, 1) | (2, 2) => 5.0f32,
        (0, 1) | (1, 0) | (1, 2) | (2, 1) => -1.0f32,
        _ => 0.0f32,
    });
    let x_faer = Col::from_fn(3, |i| (i + 1) as f32);

    let a_gpu = DenseMatrix::from_faer(ctx, a_faer.as_ref());
    let x_gpu = DeviceVec::from_faer(ctx, x_faer.as_ref());
    let mut y_gpu = ctx.zeros::<f32>(3);
    gemv(
        ctx,
        Transpose::NoTrans,
        1.0f32,
        &a_gpu,
        &x_gpu,
        0.0f32,
        &mut y_gpu,
    )
    .unwrap();

    let y_faer = y_gpu.to_faer(ctx).unwrap();
    let expected = &a_faer * &x_faer;
    for i in 0..3 {
        assert!((y_faer[i] - expected[i]).abs() < 1e-5);
    }

    let a_back = a_gpu.to_faer(ctx).unwrap();
    for r in 0..3 {
        for c in 0..3 {
            assert_eq!(a_back[(r, c)], a_faer[(r, c)]);
        }
    }

    let sub = a_faer.submatrix(1, 0, 2, 2);
    let sub_gpu = DenseMatrix::from_faer(ctx, sub);
    let sub_back = sub_gpu.to_faer(ctx).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert_eq!(sub_back[(r, c)], sub[(r, c)]);
        }
    }

    // SparseRowMat round-trip.
    let triplets = vec![
        Triplet::new(0usize, 0usize, 4.0f32),
        Triplet::new(0, 1, -1.0),
        Triplet::new(1, 0, -1.0),
        Triplet::new(1, 1, 4.0),
        Triplet::new(1, 2, -1.0),
        Triplet::new(2, 1, -1.0),
        Triplet::new(2, 2, 4.0),
    ];
    let sp_faer = SparseRowMat::<usize, f32>::try_new_from_triplets(3, 3, &triplets).unwrap();
    let sp_gpu = CsrMatrix::from_faer(ctx, sp_faer.as_ref()).unwrap();
    assert!(sp_gpu.is_sorted());
    assert_eq!(sp_gpu.nnz(), 7);

    let sp_back = sp_gpu.to_faer(ctx).unwrap();
    assert_eq!(sp_back.nrows(), 3);
    assert_eq!(sp_back.ncols(), 3);
    assert_eq!(sp_back.compute_nnz(), 7);
}

fn run_all_enabled<R: Backend>(ctx: &GpuContext<R>) {
    #[cfg(feature = "nalgebra-interop")]
    run_nalgebra_interop(ctx);
    #[cfg(feature = "sprs-interop")]
    run_sprs_interop(ctx);
    #[cfg(feature = "faer-interop")]
    run_faer_interop(ctx);
}

#[cfg(feature = "cuda")]
#[test]
fn interop_cuda() {
    let ctx = GpuContext::cuda(0);
    run_all_enabled(&ctx);
}

#[cfg(feature = "wgpu")]
#[test]
fn interop_wgpu() {
    let ctx = GpuContext::wgpu();
    run_all_enabled(&ctx);
}
