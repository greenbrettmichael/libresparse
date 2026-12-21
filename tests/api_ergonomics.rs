//! API ergonomics, lifecycle safety, pattern-guard, structured error, and object-safety tests.
//!
//! Deliberately avoids importing `cubecl` directly to verify that `libresparse::prelude::*` +
//! `GpuContext` provide a self-contained public API.

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use libresparse::prelude::*;
use libresparse::{
    BatchedDenseMatrix, CsrGeamPlan, CsrMatrix, CsrTransposePlan, CsrTriangularAnalysis,
    DenseMatrix, DeviceVec, Diag, Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner,
    IterativeConfig, JacobiPreconditioner, LdltConfig, LibreSparseError, LinearOperator, Ordering,
    Preconditioner, SparseCholesky, SparseLdlt, Uplo, csr_geam, csr_sptrsv, getrf, pcg_solve,
    potrf_strided_batched,
};

fn assert_vec_close_f32(got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len());
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "mismatch at index {i}: got {g}, expected {e} (tol {tol})"
        );
    }
}

/// 4x4 SPD tridiagonal CSR: diag = 4, off-diag = -1 (nnz = 10).
fn spd_4x4_pattern_a() -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let rp = vec![0, 2, 5, 8, 10];
    let ci = vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    let vals = vec![4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0];
    (rp, ci, vals)
}

/// Different 4x4 symmetric SPD CSR with the EXACT SAME dimensions (4x4) and nnz (10),
/// swapping (0,1)/(1,0) for (0,2)/(2,0) while keeping rows sorted.
fn spd_4x4_pattern_b() -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let rp = vec![0, 2, 4, 8, 10];
    let ci = vec![0, 2, 1, 2, 0, 1, 2, 3, 2, 3];
    let vals = vec![4.0, -1.0, 4.0, -1.0, -1.0, -1.0, 5.0, -1.0, -1.0, 4.0];
    (rp, ci, vals)
}

fn run_ergonomics_suite<R: Backend>(ctx: &GpuContext<R>) {
    // -------------------------------------------------------------------------
    // 1. Happy-path GpuContext workflow (zero `cubecl` imports)
    // -------------------------------------------------------------------------
    let (rp_a, ci_a, vals_a) = spd_4x4_pattern_a();
    let (rp_b, ci_b, vals_b) = spd_4x4_pattern_b();
    assert_eq!(vals_a.len(), vals_b.len());

    let a = ctx.csr_from_host(4, 4, &rp_a, &ci_a, &vals_a).unwrap();
    let a_same_pattern = ctx
        .csr_from_host(4, 4, &rp_a, &ci_a, &[5.0, -1.0, -1.0, 5.0, -1.0, -1.0, 5.0, -1.0, -1.0, 5.0])
        .unwrap();
    let a_diff_pattern = ctx.csr_from_host(4, 4, &rp_b, &ci_b, &vals_b).unwrap();

    assert!(a.is_sorted());
    assert_eq!(a.pattern_id(), a_same_pattern.pattern_id());
    assert_ne!(a.pattern_id(), a_diff_pattern.pattern_id());

    let b = ctx.vec_from_slice(&[3.0f32, 2.0, 2.0, 3.0]); // A * [1, 1, 1, 1] = [3, 2, 2, 3]
    let mut x = ctx.zeros::<f32>(4);

    // SparseCholesky via analyze_csr -> factorize -> solve
    let mut chol = SparseCholesky::<R, f32>::analyze_csr(ctx, &a, Ordering::Amd).unwrap();
    assert_eq!(chol.dim(), 4);
    assert!(!chol.is_factorized());

    // Calling solve / solve_mat before factorize must return NotFactorized.
    assert!(matches!(
        chol.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized(_))
    ));
    let b_mat = ctx
        .dense_from_col_major(4, 2, &[3.0f32, 2.0, 2.0, 3.0, 6.0, 4.0, 4.0, 6.0])
        .unwrap();
    let mut x_mat = ctx.dense_zeros::<f32>(4, 2);
    assert!(matches!(
        chol.solve_mat(ctx, &b_mat, &mut x_mat),
        Err(LibreSparseError::NotFactorized(_))
    ));

    // Factorize with mismatched pattern (same n & nnz) must return InvalidCsr.
    assert!(matches!(
        chol.factorize(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(!chol.is_factorized());

    // Factorize with matching matrix succeeds and solves accurately.
    chol.factorize(ctx, &a).unwrap();
    assert!(chol.is_factorized());
    chol.solve(ctx, &b, &mut x).unwrap();
    assert_vec_close_f32(&x.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);

    // Owned status from factorize_device_status does NOT borrow `chol`, so `solve` can be
    // called while holding `status`!
    let status = chol.factorize_device_status(ctx, &a_same_pattern).unwrap();
    chol.solve(ctx, &b, &mut x).unwrap();
    status.check(ctx).unwrap();

    // A failed factorize on a non-SPD matrix resets factorized state -> subsequent solve fails
    // with NotFactorized rather than silently reusing stale factors.
    let non_spd = ctx
        .csr_from_host(
            4,
            4,
            &rp_a,
            &ci_a,
            &[-4.0f32, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0],
        )
        .unwrap();
    assert!(matches!(
        chol.factorize(ctx, &non_spd),
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));
    assert!(!chol.is_factorized());
    assert!(matches!(
        chol.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized(_))
    ));

    // -------------------------------------------------------------------------
    // 2. SparseLdlt parity lifecycle (analyze_csr, dim, NotFactorized, solve_mat)
    // -------------------------------------------------------------------------
    let mut ldlt = SparseLdlt::<R, f32>::analyze_csr(ctx, &a, Ordering::Amd).unwrap();
    assert_eq!(ldlt.dim(), 4);
    assert!(!ldlt.is_factorized());
    assert!(matches!(
        ldlt.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized(_))
    ));
    assert!(matches!(
        ldlt.solve_mat(ctx, &b_mat, &mut x_mat),
        Err(LibreSparseError::NotFactorized(_))
    ));
    let mut x_mat_ip = ctx
        .dense_from_col_major(4, 2, &[3.0f32, 2.0, 2.0, 3.0, 6.0, 4.0, 4.0, 6.0])
        .unwrap();
    assert!(matches!(
        ldlt.solve_mat_in_place(ctx, &mut x_mat_ip),
        Err(LibreSparseError::NotFactorized(_))
    ));
    assert!(matches!(
        ldlt.factorize(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    let inertia = ldlt.factorize(ctx, &a).unwrap();
    assert_eq!(inertia.positive, 4);
    assert_eq!(inertia.negative, 0);
    assert!(ldlt.is_factorized());
    ldlt.solve_mat(ctx, &b_mat, &mut x_mat).unwrap();
    assert_vec_close_f32(
        &x_mat.to_col_major_vec(ctx).unwrap(),
        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
        1e-4,
    );
    ldlt.solve_mat_in_place(ctx, &mut x_mat_ip).unwrap();
    assert_vec_close_f32(
        &x_mat_ip.to_col_major_vec(ctx).unwrap(),
        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
        1e-4,
    );

    // Owned status from SparseLdlt::factorize_device_status coexists with solve.
    let ldlt_status = ldlt.factorize_device_status(ctx, &a_same_pattern).unwrap();
    ldlt.solve(ctx, &b, &mut x).unwrap();
    let st_inertia = ldlt_status.read_inertia(ctx).unwrap();
    assert_eq!(st_inertia.zero, 0);
    assert_eq!(st_inertia.positive, 4);

    // Strictly singular matrix reports zero pivot in Inertia (exact inertia tracking for KKT/IPM).
    let sing_rp = [0i32, 2, 4, 5];
    let sing_ci = [0i32, 1, 0, 1, 2];
    let sing_a = ctx
        .csr_from_host(3, 3, &sing_rp, &sing_ci, &[1.0f32, 1.0, 1.0, 1.0, 2.0])
        .unwrap();
    let cfg_no_reg = LdltConfig {
        static_reg: 0.0,
        ..Default::default()
    };
    let mut ldlt_sing =
        SparseLdlt::<R, f32>::analyze_csr_with_config(ctx, &sing_a, Ordering::Natural, cfg_no_reg)
            .unwrap();
    let sing_inertia = ldlt_sing.factorize(ctx, &sing_a).unwrap();
    assert_eq!(sing_inertia.zero, 1);

    // Failed factorize on an already-factorized SparseLdlt resets factorized state -> NotFactorized.
    assert!(matches!(
        ldlt.factorize(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(!ldlt.is_factorized());
    assert!(matches!(
        ldlt.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized(_))
    ));

    // -------------------------------------------------------------------------
    // 3. Pattern guards across CsrTriangularAnalysis, IC(0), ILU(0), CsrTransposePlan
    // -------------------------------------------------------------------------
    // Lower triangular 4x4 with same nnz=6 but different off-diagonal pattern.
    let l1 = ctx
        .csr_from_host(
            4,
            4,
            &[0, 1, 3, 4, 6],
            &[0, 0, 1, 2, 2, 3],
            &[2.0f32, -1.0, 2.0, 2.0, -1.0, 2.0],
        )
        .unwrap();
    let l2 = ctx
        .csr_from_host(
            4,
            4,
            &[0, 1, 2, 4, 6],
            &[0, 1, 0, 2, 1, 3],
            &[2.0f32, 2.0, -1.0, 2.0, -1.0, 2.0],
        )
        .unwrap();
    let tri_plan = CsrTriangularAnalysis::analyze_csr(ctx, &l1, Uplo::Lower).unwrap();
    assert!(matches!(
        csr_sptrsv(ctx, &l2, &tri_plan, Diag::NonUnit, &b, &mut x),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    // Bounds validation in CsrTriangularAnalysis::analyze.
    assert!(matches!(
        CsrTriangularAnalysis::analyze(ctx, 2, &[0, 1, 2], &[0, 99], Uplo::Lower),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    let mut ic0 = Ic0Preconditioner::from_csr(ctx, &a).unwrap();
    assert!(matches!(
        ic0.refactorize(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    ic0.refactorize(ctx, &a_same_pattern).unwrap();

    let mut ilu0 = Ilu0Preconditioner::from_csr(ctx, &a).unwrap();
    assert!(matches!(
        ilu0.refactorize(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    ilu0.refactorize(ctx, &a_same_pattern).unwrap();

    let tplan = CsrTransposePlan::analyze(ctx, &a).unwrap();
    let mut at = tplan.transpose(ctx, &a).unwrap();
    assert!(matches!(
        tplan.transpose(ctx, &a_diff_pattern),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        tplan.update_values(ctx, &a_diff_pattern, &mut at),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    tplan.update_values(ctx, &a_same_pattern, &mut at).unwrap();

    // -------------------------------------------------------------------------
    // 4. Unsorted CSR detection & enforcement in csr_geam / CsrGeamPlan
    // -------------------------------------------------------------------------
    let unsorted = ctx
        .csr_from_host(2, 2, &[0, 2, 4], &[1, 0, 0, 1], &[1.0f32, 2.0, 1.0, 2.0])
        .unwrap();
    assert!(!unsorted.is_sorted());
    let sorted2 = ctx
        .csr_from_host(2, 2, &[0, 2, 4], &[0, 1, 0, 1], &[2.0f32, 1.0, 1.0, 2.0])
        .unwrap();
    assert!(sorted2.is_sorted());
    assert!(matches!(
        csr_geam(ctx, 1.0f32, &unsorted, 1.0f32, &sorted2),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        CsrGeamPlan::analyze(ctx, &sorted2, &unsorted),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    // GpuContext::csr_from_coo always produces sorted CSR.
    let coo_csr = ctx
        .csr_from_coo(2, 2, &[0, 0, 1, 1], &[1, 0, 1, 0], &[1.0f32, 2.0, 2.0, 1.0])
        .unwrap();
    assert!(coo_csr.is_sorted());

    // -------------------------------------------------------------------------
    // 5. Actionable structured errors: BatchedNotPositiveDefinite, SingularMatrix, NonConvergence
    // -------------------------------------------------------------------------
    // 3 batches of 2x2 matrices: batch 0 & 1 SPD, batch 2 non-SPD at pivot 1.
    let batched_data: Vec<f32> = vec![
        4.0, 1.0, 1.0, 4.0, // batch 0: SPD
        3.0, 0.0, 0.0, 3.0, // batch 1: SPD
        -2.0, 0.0, 0.0, 4.0, // batch 2: non-SPD at pivot 1
    ];
    let mut batched = BatchedDenseMatrix::from_col_major(ctx, 3, 2, 2, &batched_data).unwrap();
    let err = potrf_strided_batched(ctx, &mut batched).unwrap_err();
    assert!(
        matches!(
            err,
            LibreSparseError::BatchedNotPositiveDefinite { batch: 2, pivot: 1 }
        ),
        "expected BatchedNotPositiveDefinite {{ batch: 2, pivot: 1 }}, got {err:?}"
    );

    // Dense LU on a singular 2x2 matrix reports SingularMatrix { pivot }.
    let mut sing_dense = DenseMatrix::from_col_major(ctx, 2, 2, &[1.0f32, 2.0, 2.0, 4.0]).unwrap();
    let lu_err = getrf(ctx, &mut sing_dense).unwrap_err();
    assert!(
        matches!(lu_err, LibreSparseError::SingularMatrix { pivot } if pivot >= 1),
        "expected SingularMatrix, got {lu_err:?}"
    );

    // SolveReport::into_result() converts non-convergence into Err(NonConvergence).
    let mut x_short = ctx.zeros::<f32>(4);
    let short_cfg = IterativeConfig {
        max_iters: 1,
        rtol: 1e-12,
        atol: 0.0,
        check_interval: 1,
    };
    let rep = pcg_solve(ctx, &a, &IdentityPreconditioner, &b, &mut x_short, &short_cfg).unwrap();
    assert!(!rep.converged);
    assert!(matches!(
        rep.into_result(),
        Err(LibreSparseError::NonConvergence { .. })
    ));

    // -------------------------------------------------------------------------
    // 6. Object safety: &dyn LinearOperator and &dyn Preconditioner
    // -------------------------------------------------------------------------
    let jac = JacobiPreconditioner::from_csr(ctx, &a).unwrap();
    let dyn_op: &dyn LinearOperator<R, f32> = &a;
    let dyn_pre: &dyn Preconditioner<R, f32> = &jac;
    let mut x_dyn = DeviceVec::<R, f32>::zeros(ctx, 4);
    let cfg = IterativeConfig {
        max_iters: 50,
        rtol: 1e-6,
        atol: 0.0,
        check_interval: 1,
    };
    let report = pcg_solve(ctx, dyn_op, dyn_pre, &b, &mut x_dyn, &cfg)
        .unwrap()
        .into_result()
        .unwrap();
    assert!(report.converged);
    assert_vec_close_f32(&x_dyn.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);

    // Ensure `CsrMatrix` still validates `from_host` negative/oob indices cleanly.
    assert!(matches!(
        CsrMatrix::<R, f32>::from_host(ctx, 2, 2, &[0, 1, 2], &[0, 5], &[1.0, 1.0]),
        Err(LibreSparseError::InvalidCsr(_))
    ));
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_refinement_report_check<R: Backend>(ctx: &GpuContext<R>) {
    use libresparse::{RefinementConfig, mixed_precision_dense_cholesky_solve};

    let a_f64 = ctx
        .dense_from_col_major(2, 2, &[4.0f64, 1.0, 1.0, 4.0])
        .unwrap();
    let b_f64 = ctx.vec_from_slice(&[5.0f64, 5.0]);
    let mut x_f64 = ctx.zeros::<f64>(2);
    let cfg = RefinementConfig::default();
    let rep = mixed_precision_dense_cholesky_solve(ctx, &a_f64, &b_f64, &mut x_f64, &cfg)
        .unwrap()
        .into_result()
        .unwrap();
    assert!(rep.converged);
}

#[cfg(feature = "cuda")]
#[test]
fn api_ergonomics_cuda() {
    let ctx = GpuContext::cuda(0);
    run_ergonomics_suite(&ctx);
    run_refinement_report_check(&ctx);
}

#[cfg(feature = "wgpu")]
#[test]
fn api_ergonomics_wgpu() {
    let ctx = GpuContext::wgpu();
    run_ergonomics_suite(&ctx);
    #[cfg(feature = "wgpu-spirv")]
    run_refinement_report_check(&ctx);
}
