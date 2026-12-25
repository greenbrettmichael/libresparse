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

fn run_ergonomics_suite(ctx: &GpuContext) {
    // -------------------------------------------------------------------------
    // 1. Happy-path GpuContext workflow (zero `cubecl` imports)
    // -------------------------------------------------------------------------
    let (rp_a, ci_a, vals_a) = spd_4x4_pattern_a();
    let (rp_b, ci_b, vals_b) = spd_4x4_pattern_b();
    assert_eq!(vals_a.len(), vals_b.len());

    let a = ctx.csr_from_host(4, 4, &rp_a, &ci_a, &vals_a).unwrap();
    let a_same_pattern = ctx
        .csr_from_host(
            4,
            4,
            &rp_a,
            &ci_a,
            &[5.0, -1.0, -1.0, 5.0, -1.0, -1.0, 5.0, -1.0, -1.0, 5.0],
        )
        .unwrap();
    let a_diff_pattern = ctx.csr_from_host(4, 4, &rp_b, &ci_b, &vals_b).unwrap();

    assert!(a.is_sorted());
    assert_eq!(a.pattern_id(), a_same_pattern.pattern_id());
    assert_ne!(a.pattern_id(), a_diff_pattern.pattern_id());

    let b = ctx.vec_from_slice(&[3.0f32, 2.0, 2.0, 3.0]); // A * [1, 1, 1, 1] = [3, 2, 2, 3]
    let mut x = ctx.zeros::<f32>(4);

    // SparseCholesky via analyze_csr -> factorize -> solve
    let mut chol = SparseCholesky::<f32>::analyze_csr(ctx, &a, Ordering::Amd).unwrap();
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
    let mut ldlt = SparseLdlt::<f32>::analyze_csr(ctx, &a, Ordering::Amd).unwrap();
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
        SparseLdlt::<f32>::analyze_csr_with_config(ctx, &sing_a, Ordering::Natural, cfg_no_reg)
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
    let rep = pcg_solve(
        ctx,
        &a,
        &IdentityPreconditioner,
        &b,
        &mut x_short,
        &short_cfg,
    )
    .unwrap();
    assert!(!rep.converged);
    assert!(matches!(
        rep.into_result(),
        Err(LibreSparseError::NonConvergence { .. })
    ));

    // -------------------------------------------------------------------------
    // 6. Object safety: &dyn LinearOperator and &dyn Preconditioner
    // -------------------------------------------------------------------------
    let jac = JacobiPreconditioner::from_csr(ctx, &a).unwrap();
    let dyn_op: &dyn LinearOperator<f32> = &a;
    let dyn_pre: &dyn Preconditioner<f32> = &jac;
    let mut x_dyn = DeviceVec::<f32>::zeros(ctx, 4);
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
        CsrMatrix::<f32>::from_host(ctx, 2, 2, &[0, 1, 2], &[0, 5], &[1.0, 1.0]),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    // -------------------------------------------------------------------------
    // 7. Workspace-reusable Krylov solvers (PcgSolver, CgnrSolver, BiCgStabSolver,
    //    GmresSolver, MinresSolver)
    // -------------------------------------------------------------------------
    let b2 = ctx.vec_from_slice(&[6.0f32, 4.0, 4.0, 6.0]); // A * [2, 2, 2, 2]
    let mut pcg_ws = PcgSolver::<f32>::new(ctx, 4);
    assert_eq!(pcg_ws.dim(), 4);
    let mut x1 = ctx.zeros::<f32>(4);
    let mut x2 = ctx.zeros::<f32>(4);
    let rep1 = pcg_ws
        .solve(ctx, &a, &jac, &b, &mut x1, &cfg)
        .unwrap()
        .into_result()
        .unwrap();
    assert!(rep1.converged);
    let rep2 = pcg_ws
        .solve(ctx, &a, &jac, &b2, &mut x2, &cfg)
        .unwrap()
        .into_result()
        .unwrap();
    assert!(rep2.converged);
    assert_vec_close_f32(&x1.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);
    assert_vec_close_f32(&x2.to_vec(ctx).unwrap(), &[2.0, 2.0, 2.0, 2.0], 1e-4);

    // Dimension mismatch against workspace dim fails cleanly.
    let small_a = ctx
        .csr_from_host(2, 2, &[0, 1, 2], &[0, 1], &[2.0f32, 2.0])
        .unwrap();
    let small_b = ctx.vec_from_slice(&[2.0f32, 2.0]);
    let mut small_x = ctx.zeros::<f32>(2);
    assert!(matches!(
        pcg_ws.solve(
            ctx,
            &small_a,
            &IdentityPreconditioner,
            &small_b,
            &mut small_x,
            &cfg
        ),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    // CgnrSolver reusing workspace across two solves on a 4x3 full-column-rank matrix.
    let j_csr = ctx
        .csr_from_host(
            4,
            3,
            &[0, 1, 2, 3, 6],
            &[0, 1, 2, 0, 1, 2],
            &[2.0f32, 2.0, 2.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
    let j_pair = CsrTransposePair::new(ctx, j_csr).unwrap();
    let mut cgnr_ws = CgnrSolver::<f32>::new(ctx, 4, 3);
    assert_eq!((cgnr_ws.nrows(), cgnr_ws.ncols()), (4, 3));
    let rhs1 = ctx.vec_from_slice(&[2.0f32, 2.0, 2.0, 3.0]); // J * [1, 1, 1]
    let rhs2 = ctx.vec_from_slice(&[4.0f32, 2.0, 6.0, 6.0]); // J * [2, 1, 3]
    let mut sol_cgnr = ctx.zeros::<f32>(3);
    assert!(
        cgnr_ws
            .solve(
                ctx,
                &j_pair,
                None,
                &IdentityPreconditioner,
                &rhs1,
                &mut sol_cgnr,
                &cfg
            )
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&sol_cgnr.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0], 1e-4);
    sol_cgnr.write_slice(ctx, &[0.0f32, 0.0, 0.0]).unwrap();
    assert!(
        cgnr_ws
            .solve(
                ctx,
                &j_pair,
                None,
                &IdentityPreconditioner,
                &rhs2,
                &mut sol_cgnr,
                &cfg
            )
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&sol_cgnr.to_vec(ctx).unwrap(), &[2.0, 1.0, 3.0], 1e-4);

    // BiCgStabSolver & GmresSolver on a non-symmetric 4x4 matrix.
    let nonsym = ctx
        .csr_from_host(
            4,
            4,
            &[0, 2, 5, 8, 10],
            &[0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
            &[4.0f32, -2.0, -0.5, 4.0, -2.0, -0.5, 4.0, -2.0, -0.5, 4.0],
        )
        .unwrap();
    let ns_b1 = ctx.vec_from_slice(&[2.0f32, 1.5, 1.5, 3.5]); // A * [1, 1, 1, 1]
    let ns_b2 = ctx.vec_from_slice(&[4.0f32, 3.0, 3.0, 7.0]); // A * [2, 2, 2, 2]

    let mut bicg_ws = BiCgStabSolver::<f32>::new(ctx, 4);
    assert_eq!(bicg_ws.dim(), 4);
    let mut xb = ctx.zeros::<f32>(4);
    assert!(
        bicg_ws
            .solve(ctx, &nonsym, &IdentityPreconditioner, &ns_b1, &mut xb, &cfg)
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&xb.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);
    xb.write_slice(ctx, &[0.0f32; 4]).unwrap();
    assert!(
        bicg_ws
            .solve(ctx, &nonsym, &IdentityPreconditioner, &ns_b2, &mut xb, &cfg)
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&xb.to_vec(ctx).unwrap(), &[2.0, 2.0, 2.0, 2.0], 1e-4);

    // GmresSolver starting with max_restart=2 then dynamically growing to restart=4.
    let mut gmres_ws = GmresSolver::<f32>::new(ctx, 4, 2);
    assert_eq!((gmres_ws.dim(), gmres_ws.max_restart()), (4, 2));
    let gmres_cfg_2 = GmresConfig {
        max_iters: 40,
        restart: 2,
        rtol: 1e-6,
        atol: 0.0,
        reorthogonalize: true,
    };
    let gmres_cfg_4 = GmresConfig {
        restart: 4,
        ..gmres_cfg_2
    };
    let mut xg = ctx.zeros::<f32>(4);
    assert!(
        gmres_ws
            .solve(
                ctx,
                &nonsym,
                &IdentityPreconditioner,
                &ns_b1,
                &mut xg,
                &gmres_cfg_2
            )
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&xg.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);
    xg.write_slice(ctx, &[0.0f32; 4]).unwrap();
    assert!(
        gmres_ws
            .solve(
                ctx,
                &nonsym,
                &IdentityPreconditioner,
                &ns_b2,
                &mut xg,
                &gmres_cfg_4
            )
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_eq!(gmres_ws.max_restart(), 4);
    assert_vec_close_f32(&xg.to_vec(ctx).unwrap(), &[2.0, 2.0, 2.0, 2.0], 1e-4);

    // MinresSolver on a symmetric indefinite 4x4 matrix.
    let indef = ctx
        .csr_from_host(
            4,
            4,
            &[0, 2, 5, 8, 10],
            &[0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
            &[3.0f32, 1.0, 1.0, -3.0, 1.0, 1.0, 4.0, 1.0, 1.0, -4.0],
        )
        .unwrap();
    let ind_b1 = ctx.vec_from_slice(&[4.0f32, -1.0, 6.0, -3.0]); // A * [1, 1, 1, 1]
    let ind_b2 = ctx.vec_from_slice(&[8.0f32, -2.0, 12.0, -6.0]); // A * [2, 2, 2, 2]
    let mut minres_ws = MinresSolver::<f32>::new(ctx, 4);
    assert_eq!(minres_ws.dim(), 4);
    let mut xm = ctx.zeros::<f32>(4);
    assert!(
        minres_ws
            .solve(ctx, &indef, &IdentityPreconditioner, &ind_b1, &mut xm, &cfg)
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&xm.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);
    xm.write_slice(ctx, &[0.0f32; 4]).unwrap();
    assert!(
        minres_ws
            .solve(ctx, &indef, &IdentityPreconditioner, &ind_b2, &mut xm, &cfg)
            .unwrap()
            .into_result()
            .unwrap()
            .converged
    );
    assert_vec_close_f32(&xm.to_vec(ctx).unwrap(), &[2.0, 2.0, 2.0, 2.0], 1e-4);

    // -------------------------------------------------------------------------
    // 8. Zero-copy DenseView / DenseViewMut, BLAS-3 view ops, from_vec/into_vec,
    //    and polymorphic DirectSolver trait
    // -------------------------------------------------------------------------
    let raw_v = ctx.vec_from_slice(&[1.0f32, 2.0, 3.0, 4.0]);
    let mat_from_v = DenseMatrix::from_vec(raw_v);
    assert_eq!((mat_from_v.nrows(), mat_from_v.ncols()), (4, 1));
    assert_eq!(
        mat_from_v.to_col_major_vec(ctx).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let vec_back = mat_from_v.into_vec().unwrap();
    assert_eq!(vec_back.to_vec(ctx).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    // Submatrix slicing, nested views, copy_from, and to_owned_matrix.
    let big = ctx
        .dense_from_col_major(
            4,
            4,
            &[
                1.0f32, 2.0, 3.0, 4.0, // col 0
                5.0, 6.0, 7.0, 8.0, // col 1
                9.0, 10.0, 11.0, 12.0, // col 2
                13.0, 14.0, 15.0, 16.0, // col 3
            ],
        )
        .unwrap();
    let sub = big.submatrix(1, 1, 2, 2).unwrap();
    assert_eq!(
        sub.to_col_major_vec(ctx).unwrap(),
        vec![6.0, 7.0, 10.0, 11.0]
    );
    assert_eq!(
        sub.col(1).unwrap().to_col_major_vec(ctx).unwrap(),
        vec![10.0, 11.0]
    );
    let sub_owned = sub.to_owned_matrix(ctx).unwrap();
    assert_eq!(
        sub_owned.to_col_major_vec(ctx).unwrap(),
        vec![6.0, 7.0, 10.0, 11.0]
    );
    assert!(matches!(
        big.submatrix(0, 0, 5, 2),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    // gemm_view on an interior 2x2 submatrix of a 4x4 matrix leaves border entries untouched.
    let mut c_big = ctx.dense_zeros::<f32>(4, 4);
    c_big.write_col_major(ctx, &[99.0f32; 16]).unwrap();
    let lhs_v = ctx
        .dense_from_col_major(2, 2, &[1.0f32, 0.0, 0.0, 2.0])
        .unwrap();
    let rhs_v = ctx
        .dense_from_col_major(2, 2, &[3.0f32, 4.0, 5.0, 6.0])
        .unwrap();
    {
        let mut c_sub = c_big.submatrix_mut(1, 1, 2, 2).unwrap();
        gemm_view(
            ctx,
            Transpose::NoTrans,
            Transpose::NoTrans,
            1.0f32,
            lhs_v.as_view(),
            rhs_v.as_view(),
            0.0f32,
            &mut c_sub,
        )
        .unwrap();
    }
    let c_host = c_big.to_col_major_vec(ctx).unwrap();
    assert_eq!(c_host[0], 99.0);
    assert_eq!(c_host[15], 99.0);
    assert_vec_close_f32(
        &[c_host[5], c_host[6], c_host[9], c_host[10]],
        &[3.0, 8.0, 5.0, 12.0],
        1e-4,
    );

    // syrk_view and trsm_view on submatrix views.
    let mut sym_big = ctx.dense_zeros::<f32>(3, 3);
    {
        let mut sym_sub = sym_big.submatrix_mut(0, 0, 2, 2).unwrap();
        syrk_view(
            ctx,
            Uplo::Lower,
            Transpose::NoTrans,
            1.0f32,
            lhs_v.as_view(),
            0.0f32,
            &mut sym_sub,
        )
        .unwrap();
    }
    let mut rhs_big = ctx
        .dense_from_col_major(3, 2, &[2.0f32, 8.0, 0.0, 4.0, 12.0, 0.0])
        .unwrap();
    {
        let l_tri = sym_big.submatrix(0, 0, 2, 2).unwrap();
        let mut b_sub = rhs_big.rows_mut(0, 2).unwrap();
        trsm_view(
            ctx,
            Side::Left,
            Uplo::Lower,
            Transpose::NoTrans,
            Diag::NonUnit,
            1.0f32,
            l_tri,
            &mut b_sub,
        )
        .unwrap();
    }
    // sym_sub lower = diag(1, 4), so solving L * X = [[2, 4], [8, 12]] gives [[2, 4], [2, 3]].
    assert_vec_close_f32(
        &rhs_big.rows(0, 2).unwrap().to_col_major_vec(ctx).unwrap(),
        &[2.0, 2.0, 4.0, 3.0],
        1e-4,
    );

    // Unified object-safe DirectSolver across SparseCholesky, SparseLdlt, DenseCholesky, DenseLu.
    fn solve_dyn(
        ctx: &GpuContext,
        solver: &mut dyn DirectSolver<f32>,
        b: &DeviceVec<f32>,
        b_mat: &DenseMatrix<f32>,
    ) {
        assert!(solver.is_factorized());
        assert_eq!(solver.dim(), 4);
        let mut x = ctx.zeros::<f32>(4);
        solver.solve(ctx, b, &mut x).unwrap();
        assert_vec_close_f32(&x.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0, 1.0], 1e-4);

        let mut x_mat = ctx.dense_zeros::<f32>(4, 2);
        solver.solve_mat(ctx, b_mat, &mut x_mat).unwrap();
        assert_vec_close_f32(
            &x_mat.to_col_major_vec(ctx).unwrap(),
            &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
            1e-4,
        );
    }

    let dense_spd = ctx
        .dense_from_row_major(
            4,
            4,
            &[
                4.0f32, -1.0, 0.0, 0.0, //
                -1.0, 4.0, -1.0, 0.0, //
                0.0, -1.0, 4.0, -1.0, //
                0.0, 0.0, -1.0, 4.0,
            ],
        )
        .unwrap();

    // Re-factorize SparseCholesky & SparseLdlt so all 4 solvers are active.
    chol.factorize(ctx, &a).unwrap();
    ldlt.factorize(ctx, &a).unwrap();

    let mut dchol_l = DenseCholesky::<f32>::new(Uplo::Lower);
    assert!(!dchol_l.is_factorized());
    assert!(matches!(
        dchol_l.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized("DenseCholesky"))
    ));
    dchol_l.factorize(ctx, &dense_spd).unwrap();
    let mut dchol_u = DenseCholesky::factorize_new(ctx, Uplo::Upper, &dense_spd).unwrap();

    let mut dlu = DenseLu::<f32>::new();
    assert!(!dlu.is_factorized());
    assert!(matches!(
        dlu.solve(ctx, &b, &mut x),
        Err(LibreSparseError::NotFactorized("DenseLu"))
    ));
    dlu.factorize(ctx, &dense_spd).unwrap();

    solve_dyn(ctx, &mut chol, &b, &b_mat);
    solve_dyn(ctx, &mut ldlt, &b, &b_mat);
    solve_dyn(ctx, &mut dchol_l, &b, &b_mat);
    solve_dyn(ctx, &mut dchol_u, &b, &b_mat);
    solve_dyn(ctx, &mut dlu, &b, &b_mat);

    // Failed factorize resets DenseCholesky and DenseLu to NotFactorized.
    let bad_dense = ctx
        .dense_from_col_major(2, 2, &[-1.0f32, 0.0, 0.0, 2.0])
        .unwrap();
    assert!(matches!(
        dchol_l.factorize(ctx, &bad_dense),
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));
    assert!(!dchol_l.is_factorized());

    let sing2 = ctx
        .dense_from_col_major(2, 2, &[1.0f32, 2.0, 2.0, 4.0])
        .unwrap();
    assert!(matches!(
        dlu.factorize(ctx, &sing2),
        Err(LibreSparseError::SingularMatrix { .. })
    ));
    assert!(!dlu.is_factorized());

    // -------------------------------------------------------------------------
    // 9. Explicit sync/flush, in-place host staging, usize CSR, GPU sort_indices
    // -------------------------------------------------------------------------
    ctx.flush().unwrap();
    ctx.sync().unwrap();
    sync_device(ctx).unwrap();
    ctx.memory_cleanup();

    let mut v_stage = ctx.zeros::<f32>(3);
    v_stage.write_slice(ctx, &[7.0, 8.0, 9.0]).unwrap();
    assert_eq!(v_stage.to_vec(ctx).unwrap(), vec![7.0, 8.0, 9.0]);
    assert!(matches!(
        v_stage.write_slice(ctx, &[1.0, 2.0]),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    let mut s_stage = ctx.scalar(1.0f32);
    s_stage.write_value(ctx, 42.0f32);
    assert_eq!(s_stage.to_host(ctx).unwrap(), 42.0f32);

    let mut d_stage = ctx.dense_zeros::<f32>(2, 2);
    d_stage.write_row_major(ctx, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(
        d_stage.to_col_major_vec(ctx).unwrap(),
        vec![1.0, 3.0, 2.0, 4.0]
    );

    // usize CSR ingestion + i32 overflow guard.
    let csr_u = ctx
        .csr_from_host_usize(
            2,
            2,
            &[0usize, 2, 4],
            &[0usize, 1, 0, 1],
            &[4.0f32, 1.0, 1.0, 3.0],
        )
        .unwrap();
    assert!(csr_u.is_sorted());
    assert!(matches!(
        ctx.csr_from_host_usize(
            2,
            2,
            &[0usize, 1, 2],
            &[0usize, (i32::MAX as usize) + 1],
            &[1.0f32, 1.0],
        ),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    // GPU sort_indices turns unsorted CSR into sorted CSR usable by csr_geam.
    let now_sorted = unsorted.sort_indices(ctx).unwrap();
    assert!(now_sorted.is_sorted());
    let sum_geam = csr_geam(ctx, 1.0f32, &now_sorted, 1.0f32, &sorted2).unwrap();
    let (_, _, sum_vals) = sum_geam.to_host(ctx).unwrap();
    assert_vec_close_f32(&sum_vals, &[4.0, 2.0, 2.0, 4.0], 1e-5);
    // Fast-path when already sorted preserves exact values.
    let already = sorted2.sort_indices(ctx).unwrap();
    assert!(already.is_sorted());
    assert_eq!(already.to_host(ctx).unwrap(), sorted2.to_host(ctx).unwrap());

    // -------------------------------------------------------------------------
    // 10. Pure-Rust Matrix Market (.mtx) loader
    // -------------------------------------------------------------------------
    let mm_sym = "\
%%MatrixMarket matrix coordinate real symmetric
% 3x3 SPD tridiagonal
3 3 5
1 1 4.0
2 1 -1.0
2 2 4.0
3 2 -1.0
3 3 4.0
";
    let mm_csr = CsrMatrix::<f32>::from_matrix_market_str(ctx, mm_sym).unwrap();
    assert!(mm_csr.is_sorted());
    assert_eq!((mm_csr.nrows(), mm_csr.ncols(), mm_csr.nnz()), (3, 3, 7));
    let mut mm_chol = SparseCholesky::analyze_csr(ctx, &mm_csr, Ordering::Amd).unwrap();
    mm_chol.factorize(ctx, &mm_csr).unwrap();
    let mm_b = ctx.vec_from_slice(&[3.0f32, 2.0, 3.0]);
    let mut mm_x = ctx.zeros::<f32>(3);
    mm_chol.solve(ctx, &mm_b, &mut mm_x).unwrap();
    assert_vec_close_f32(&mm_x.to_vec(ctx).unwrap(), &[1.0, 1.0, 1.0], 1e-4);

    let mm_skew = "\
%%MatrixMarket matrix coordinate integer skew-symmetric
3 3 2
2 1 5
3 2 -2
";
    let mm_skew_dense = DenseMatrix::<f32>::from_matrix_market_str(ctx, mm_skew).unwrap();
    assert_vec_close_f32(
        &mm_skew_dense.to_col_major_vec(ctx).unwrap(),
        &[0.0, 5.0, 0.0, -5.0, 0.0, -2.0, 0.0, 2.0, 0.0],
        1e-5,
    );

    let mm_pattern = "\
%%MatrixMarket matrix coordinate pattern symmetric
2 2 2
1 1
2 1
";
    let mm_pat_dense = DenseMatrix::<f32>::from_matrix_market_str(ctx, mm_pattern).unwrap();
    assert_vec_close_f32(
        &mm_pat_dense.to_col_major_vec(ctx).unwrap(),
        &[1.0, 1.0, 1.0, 0.0],
        1e-5,
    );

    let mm_arr_sym = "\
%%MatrixMarket matrix array real symmetric
2 2
4.0
1.5
3.0
";
    let mm_arr_dense = DenseMatrix::<f32>::from_matrix_market_str(ctx, mm_arr_sym).unwrap();
    assert_vec_close_f32(
        &mm_arr_dense.to_col_major_vec(ctx).unwrap(),
        &[4.0, 1.5, 1.5, 3.0],
        1e-5,
    );

    // File loader round-trip using temp file.
    let tmp_path = std::env::temp_dir().join("libresparse_test_mm.mtx");
    std::fs::write(&tmp_path, mm_sym).unwrap();
    let mm_file_csr = CsrMatrix::<f32>::from_matrix_market_file(ctx, &tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(mm_file_csr.nnz(), 7);

    // Malformed Matrix Market input returns InvalidConfig.
    assert!(matches!(
        CsrMatrix::<f32>::from_matrix_market_str(ctx, "not a matrix market header\n"),
        Err(LibreSparseError::InvalidConfig(_))
    ));
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_refinement_report_check(ctx: &GpuContext) {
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
    if ctx.supports_f64() {
        run_refinement_report_check(&ctx);
    } else {
        let res = ctx.dense_from_col_major(2, 2, &[4.0f64, 1.0, 1.0, 4.0]);
        assert!(
            matches!(
                res,
                Err(libresparse::LibreSparseError::UnsupportedPrecision(_))
            ),
            "expected UnsupportedPrecision, got {:?}",
            res.err()
        );
    }
}
