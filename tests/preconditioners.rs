//! Integration tests for sparse orderings, equilibration, and advanced preconditioners (`ordering`, `equilibration`, `par_ilu`, `ilu_fill`, `spai`):
//! - Pillar 1: Bandwidth & Parallel Coloring Orderings (`rcm_order_csr`, `Ordering::Rcm`,
//!   `csr_bandwidth_and_profile`, `multicolor_order`, `csr_permute`, `csr_permute_symmetric`)
//! - Pillar 2: MC64 Weighted Bipartite Matching & GPU Equilibration (`mc64_matching_csr`,
//!   `equilibrate_csr` with `RuizInf`/`RuizL2`/`SinkhornL1`/`Mc64`/`Mc64Ruiz`, symmetric inertia
//!   preservation, and direct solver integration in `SparseLu` and `SparseLdlt`)
//! - Pillar 3: Chow–Patel Asynchronous Fixed-Point GPU Incomplete Factorizations
//!   (`ParIc0Preconditioner`, `ParIlu0Preconditioner`, `ExactSpTrsv` & `JacobiIter`, RCM &
//!   multicolor reordering, zero-alloc `refactorize`, `nonlinear_residual`)
//! - Pillar 4: Fill-Level & Threshold Incomplete Factorizations (`IckPreconditioner`,
//!   `IlukPreconditioner` wavefront + `ParILU(k)`/`ParIC(k)` + `refactorize`, `IlutPreconditioner`
//!   with RCM & MC64+Ruiz equilibration)
//! - Pillar 5: Sparse Approximate Inverse Preconditioners (`SpaiPreconditioner` with `SparsityOfA`,
//!   `PowerOfA(2)`, `Adaptive`, hub-row fallback `s > 36`, `refactorize`, `apply_mat`; and
//!   `AinvPreconditioner` stabilized SPD `SAINV` + `LOBPCG` + nonsymmetric `AINV`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    AinvConfig, AinvPreconditioner, CsrMatrix, DenseMatrix, DeviceVec, DirectSolver,
    EquilibrationConfig, EquilibrationMethod, GmresConfig, IckConfig, IckPreconditioner,
    IlukConfig, IlukPreconditioner, IlutConfig, IlutPreconditioner, IterativeConfig, LdltConfig,
    LobpcgConfig, Ordering, ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode,
    ParIluConfig, Preconditioner, SpaiConfig, SpaiPattern, SpaiPreconditioner, SparseCholesky,
    SparseLdlt, SparseLu, SparseLuConfig, SparseQr, Transpose, axpy, bicgstab_solve,
    csr_bandwidth_and_profile, csr_permute, csr_permute_symmetric, csr_spmv, csr_transpose,
    equilibrate_csr, gmres_solve, lobpcg_solve, mc64_matching_csr, multicolor_order, nrm2,
    pcg_solve, rcm_order_csr,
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

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn build_poisson_2d<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    diag_add: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            if iy > 0 {
                ci.push(((iy - 1) * nx + ix) as i32);
                vals.push(F::from_f64(-1.0));
            }
            if ix > 0 {
                ci.push((iy * nx + (ix - 1)) as i32);
                vals.push(F::from_f64(-1.0));
            }
            ci.push(r as i32);
            vals.push(F::from_f64(4.0 + diag_add));
            if ix + 1 < nx {
                ci.push((iy * nx + (ix + 1)) as i32);
                vals.push(F::from_f64(-1.0));
            }
            if iy + 1 < ny {
                ci.push(((iy + 1) * nx + ix) as i32);
                vals.push(F::from_f64(-1.0));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_2d<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    conv: f64,
    diag_add: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            if iy > 0 {
                ci.push(((iy - 1) * nx + ix) as i32);
                vals.push(F::from_f64(-1.0 - conv));
            }
            if ix > 0 {
                ci.push((iy * nx + (ix - 1)) as i32);
                vals.push(F::from_f64(-1.0 - 0.8 * conv));
            }
            ci.push(r as i32);
            vals.push(F::from_f64(4.0 + diag_add + 1.8 * conv.abs()));
            if ix + 1 < nx {
                ci.push((iy * nx + (ix + 1)) as i32);
                vals.push(F::from_f64(-1.0 + 0.8 * conv));
            }
            if iy + 1 < ny {
                ci.push(((iy + 1) * nx + ix) as i32);
                vals.push(F::from_f64(-1.0 + conv));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn rel_residual<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
) -> f64 {
    let mut r = DeviceVec::<R, F>::zeros(client, b.len());
    csr_spmv(client, F::from_f64(1.0), a, x, F::from_f64(0.0), &mut r).unwrap();
    axpy(client, F::from_f64(-1.0), b, &mut r).unwrap();
    let rn = nrm2(client, &r).unwrap().to_f64_val();
    let bn = nrm2(client, b).unwrap().to_f64_val().max(1.0e-30);
    rn / bn
}

fn rel_residual_trans<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
) -> f64 {
    let at = libresparse::csr_transpose(client, a).unwrap();
    rel_residual(client, &at, x, b)
}

fn make_rhs<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    n: usize,
    seed: u64,
) -> DeviceVec<R, F> {
    let vals: Vec<F> = (0..n)
        .map(|i| F::from_f64(det_val(seed.wrapping_add(i as u64))))
        .collect();
    DeviceVec::from_slice(client, &vals)
}

// ============================================================================
// Pillar 1: RCM, Multicolor Ordering, and GPU CSR Permutation
// ============================================================================

fn check_rcm_and_multicolor<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let nx = 14;
    let ny = 14;
    let n = nx * ny;
    let a = build_poisson_2d::<R, F>(client, nx, ny, 0.25);

    // Scramble A with a deterministic random permutation so its bandwidth is O(n).
    let mut scramble: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (splitmix64(42 + i as u64) as usize) % (i + 1);
        scramble.swap(i, j);
    }
    let a_scr = csr_permute_symmetric(client, &a, &scramble).unwrap();
    let (scr_rp, scr_ci, scr_vals) = a_scr.to_host(client).unwrap();
    let (bw_scr, prof_scr) = csr_bandwidth_and_profile(n, &scr_rp, &scr_ci, None);

    // Verify RCM restores tight bandwidth & profile.
    let perm_rcm = rcm_order_csr(n, &scr_rp, &scr_ci).unwrap();
    assert_eq!(perm_rcm.len(), n);
    let mut seen = vec![false; n];
    for &p in &perm_rcm {
        assert!(!seen[p], "RCM permutation must be bijective");
        seen[p] = true;
    }

    let a_rcm = csr_permute_symmetric(client, &a_scr, &perm_rcm).unwrap();
    let (rcm_rp, rcm_ci, rcm_vals) = a_rcm.to_host(client).unwrap();
    let (bw_rcm, prof_rcm) = csr_bandwidth_and_profile(n, &rcm_rp, &rcm_ci, None);
    assert!(
        bw_rcm * 3 < bw_scr,
        "RCM should dramatically shrink bandwidth: scrambled={bw_scr}, rcm={bw_rcm}"
    );
    assert!(
        prof_rcm * 3 < prof_scr,
        "RCM should dramatically shrink profile: scrambled={prof_scr}, rcm={prof_rcm}"
    );

    // Verify csr_permute_symmetric exact values: a_rcm[new_r, new_c] == a_scr[perm[new_r], perm[new_c]].
    let mut inv_rcm = vec![0usize; n];
    for (new_i, &orig_i) in perm_rcm.iter().enumerate() {
        inv_rcm[orig_i] = new_i;
    }
    for new_r in 0..n {
        let orig_r = perm_rcm[new_r];
        let mut expected: Vec<(i32, f64)> = Vec::new();
        for p in (scr_rp[orig_r] as usize)..(scr_rp[orig_r + 1] as usize) {
            expected.push((inv_rcm[scr_ci[p] as usize] as i32, scr_vals[p].to_f64_val()));
        }
        expected.sort_unstable_by_key(|&(c, _)| c);
        let rs = rcm_rp[new_r] as usize;
        let re = rcm_rp[new_r + 1] as usize;
        assert_eq!(re - rs, expected.len());
        for (k, &(ec, ev)) in expected.iter().enumerate() {
            assert_eq!(rcm_ci[rs + k], ec);
            assert!((rcm_vals[rs + k].to_f64_val() - ev).abs() < 1.0e-12);
        }
    }

    // Verify rectangular csr_permute on non-square matrix.
    let rect_rp = vec![0i32, 2, 3, 5];
    let rect_ci = vec![0i32, 3, 1, 2, 4];
    let rect_vals: Vec<F> = [1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .map(|&v| F::from_f64(v))
        .collect();
    let rect = CsrMatrix::from_host(client, 3, 5, &rect_rp, &rect_ci, &rect_vals).unwrap();
    let rperm = [2usize, 0, 1];
    let cperm = [4usize, 1, 0, 3, 2];
    let rect_p = csr_permute(client, &rect, &rperm, &cperm).unwrap();
    let (prp, pci, pvals) = rect_p.to_host(client).unwrap();
    assert_eq!(prp, vec![0, 2, 4, 5]);
    // Row 0 of rect_p is orig row 2 (orig cols 2->4, 4->0) => sorted [(0, 5.0), (4, 4.0)]
    assert_eq!(&pci[0..2], &[0, 4]);
    assert!((pvals[0].to_f64_val() - 5.0).abs() < 1e-6);
    assert!((pvals[1].to_f64_val() - 4.0).abs() < 1e-6);

    // Verify Ordering::Rcm works end-to-end in SparseCholesky and SparseQr.
    let b = make_rhs::<R, F>(client, n, 100);
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let mut chol = SparseCholesky::analyze_csr(client, &a_scr, Ordering::Rcm).unwrap();
    chol.factorize(client, &a_scr).unwrap();
    chol.solve(client, &b, &mut x).unwrap();
    let tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };
    assert!(rel_residual(client, &a_scr, &x, &b) < tol);

    let mut qr = SparseQr::analyze_csr(client, &a_scr, Ordering::Rcm).unwrap();
    qr.factorize(client, &a_scr).unwrap();
    qr.solve(client, &b, &mut x).unwrap();
    assert!(rel_residual(client, &a_scr, &x, &b) < tol * 10.0);

    // Verify multicolor_order collapses triangular DAG depth on 2D 5-point stencil.
    let (mc_perm, coloring) = multicolor_order(client, &a).unwrap();
    let par_nat = ParIc0Preconditioner::from_csr_with_config(
        client,
        &a,
        &ParIluConfig {
            sweeps: 5,
            ordering: Ordering::Natural,
            ..Default::default()
        },
    )
    .unwrap();
    let par_mc = ParIc0Preconditioner::from_csr_with_config(
        client,
        &a,
        &ParIluConfig {
            sweeps: 5,
            ordering: Ordering::Custom(mc_perm),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        par_mc.num_levels() <= coloring.num_colors(),
        "Multicolor DAG levels ({}) should be <= num_colors ({})",
        par_mc.num_levels(),
        coloring.num_colors()
    );
    assert!(
        par_mc.num_levels() < par_nat.num_levels() / 3,
        "Multicolor ({}) should dramatically collapse levels vs natural ({})",
        par_mc.num_levels(),
        par_nat.num_levels()
    );
}

// ============================================================================
// Pillar 2: MC64 Bipartite Matching, GPU Equilibration & Direct Solver Integration
// ============================================================================

fn check_equilibration_and_mc64<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let n = 48;

    // 1. Severely ill-scaled SPD matrix (scales spanning 1e-4 .. 1e4).
    let base_spd = build_poisson_2d::<R, F>(client, 6, 8, 0.2);
    let (brp, bci, bvals) = base_spd.to_host(client).unwrap();
    let scales: Vec<f64> = (0..n)
        .map(|i| 10.0_f64.powf(-3.0 + 6.0 * (i as f64) / ((n - 1) as f64)))
        .collect();
    let mut bad_vals = Vec::with_capacity(bvals.len());
    for r in 0..n {
        for p in (brp[r] as usize)..(brp[r + 1] as usize) {
            let c = bci[p] as usize;
            bad_vals.push(F::from_f64(bvals[p].to_f64_val() * scales[r] * scales[c]));
        }
    }
    let a_bad_spd = CsrMatrix::from_host(client, n, n, &brp, &bci, &bad_vals).unwrap();

    // Test RuizInf, RuizL2, SinkhornL1 on nonsymmetric mode and symmetric mode.
    for method in [
        EquilibrationMethod::RuizInf,
        EquilibrationMethod::RuizL2,
        EquilibrationMethod::SinkhornL1,
    ] {
        let eq = equilibrate_csr(
            client,
            &a_bad_spd,
            &EquilibrationConfig {
                method,
                max_iters: 40,
                tol: 1.0e-3,
                symmetric: true,
            },
        )
        .unwrap();
        assert!(
            eq.max_row_imbalance < 5.0e-2 && eq.max_col_imbalance < 5.0e-2,
            "{method:?} symmetric imbalance too large: row={}, col={}",
            eq.max_row_imbalance,
            eq.max_col_imbalance
        );
        // Verify symmetry of D_s A D_s.
        let a_eq = eq.scale_csr(client, &a_bad_spd).unwrap();
        let (erp, eci, evals) = a_eq.to_host(client).unwrap();
        for r in 0..n {
            for p in (erp[r] as usize)..(erp[r + 1] as usize) {
                let c = eci[p] as usize;
                let v_rc = evals[p].to_f64_val();
                let mut v_cr = None;
                for q in (erp[c] as usize)..(erp[c + 1] as usize) {
                    if eci[q] as usize == r {
                        v_cr = Some(evals[q].to_f64_val());
                        break;
                    }
                }
                assert!((v_rc - v_cr.unwrap()).abs() < 1.0e-5);
            }
        }
    }

    // 2. Zero-diagonal, severely ill-scaled nonsymmetric matrix (cyclic row shift of conv-diff).
    let cd = build_conv_diff_2d::<R, F>(client, 6, 8, 0.4, 0.5);
    let (crp, cci, cvals) = cd.to_host(client).unwrap();
    let row_shift: Vec<usize> = (0..n).map(|i| (i + 7) % n).collect();
    let mut z_rp = Vec::with_capacity(n + 1);
    let mut z_ci = Vec::with_capacity(cci.len());
    let mut z_vals = Vec::with_capacity(cvals.len());
    z_rp.push(0i32);
    for (r, &src_r) in row_shift.iter().enumerate() {
        let r_scale = 10.0_f64.powf(-3.0 + 6.0 * (r as f64) / ((n - 1) as f64));
        for p in (crp[src_r] as usize)..(crp[src_r + 1] as usize) {
            let c = cci[p] as usize;
            let c_scale = 10.0_f64.powf(2.0 - 4.0 * (c as f64) / ((n - 1) as f64));
            // Drop any accidental diagonal entry to guarantee ZERO main diagonal!
            if c != r {
                z_ci.push(c as i32);
                z_vals.push(F::from_f64(cvals[p].to_f64_val() * r_scale * c_scale));
            }
        }
        z_rp.push(z_ci.len() as i32);
    }
    let a_zero_diag = CsrMatrix::from_host(client, n, n, &z_rp, &z_ci, &z_vals).unwrap();

    // Verify MC64 matching properties: matched_count == n, |scaled diag| == 1, |scaled offdiag| <= 1.
    let mc64 = mc64_matching_csr(client, &a_zero_diag).unwrap();
    assert_eq!(mc64.matched_count, n, "MC64 must find full matching");
    let eq_mc64 = equilibrate_csr(
        client,
        &a_zero_diag,
        &EquilibrationConfig {
            method: EquilibrationMethod::Mc64,
            max_iters: 20,
            tol: 1.0e-3,
            symmetric: false,
        },
    )
    .unwrap();
    let a_mc64 = eq_mc64.scale_csr(client, &a_zero_diag).unwrap();
    let (mrp, mci, mvals) = a_mc64.to_host(client).unwrap();
    let mc64_tol = if F::is_f64() { 1.0e-9 } else { 1.0e-4 };
    for r in 0..n {
        let mut found_unit_diag = false;
        for p in (mrp[r] as usize)..(mrp[r + 1] as usize) {
            let c = mci[p] as usize;
            let av = mvals[p].to_f64_val().abs();
            assert!(
                av <= 1.0 + mc64_tol,
                "MC64 scaled entry ({r},{c}) has |val|={av} > 1"
            );
            if c == r {
                assert!(
                    (av - 1.0).abs() <= mc64_tol,
                    "MC64 matched diagonal ({r},{r}) has |val|={av} != 1"
                );
                found_unit_diag = true;
            }
        }
        assert!(
            found_unit_diag,
            "MC64 must place unit entry on diagonal row {r}"
        );
    }

    // 3. SparseLu with MC64 & MC64+Ruiz solves zero-diagonal ill-scaled matrix (NoTrans & Trans).
    let x_true = make_rhs::<R, F>(client, n, 2026);
    let mut b = DeviceVec::<R, F>::zeros(client, n);
    csr_spmv(
        client,
        F::from_f64(1.0),
        &a_zero_diag,
        &x_true,
        F::from_f64(0.0),
        &mut b,
    )
    .unwrap();
    let mut b_t = DeviceVec::<R, F>::zeros(client, n);
    let a_zd_t = csr_transpose(client, &a_zero_diag).unwrap();
    csr_spmv(
        client,
        F::from_f64(1.0),
        &a_zd_t,
        &x_true,
        F::from_f64(0.0),
        &mut b_t,
    )
    .unwrap();
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let solve_tol = if F::is_f64() { 1.0e-9 } else { 1.0e-4 };

    for method in [EquilibrationMethod::Mc64, EquilibrationMethod::Mc64Ruiz] {
        let cfg = SparseLuConfig {
            ordering: Ordering::Colamd,
            equilibration: method,
            ..Default::default()
        };
        let mut lu = SparseLu::analyze_csr_with_config(client, &a_zero_diag, &cfg).unwrap();
        lu.factorize(client, &a_zero_diag).unwrap();
        lu.solve(client, &b, &mut x).unwrap();
        let res = rel_residual(client, &a_zero_diag, &x, &b);
        assert!(
            res < solve_tol,
            "SparseLu({method:?}) NoTrans residual too high: {res:e}"
        );
        lu.solve_op(client, Transpose::Trans, &b_t, &mut x).unwrap();
        let res_t = rel_residual_trans(client, &a_zero_diag, &x, &b_t);
        assert!(
            res_t < solve_tol,
            "SparseLu({method:?}) Trans residual too high: {res_t:e}"
        );
    }

    // 4. SparseLdlt with symmetric RuizInf & MC64 solves ill-scaled symmetric-indefinite KKT
    //    saddle-point matrix [H, B^T; B, -eps I] and preserves exact Sylvester inertia!
    let n_u = 24;
    let n_p = 12;
    let n_kkt = n_u + n_p;
    let mut kkt_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_kkt];
    for i in 0..n_u {
        let s = 10.0_f64.powf(-2.0 + 4.0 * (i as f64) / ((n_u - 1) as f64));
        kkt_rows[i].push((i, 4.0 * s * s));
        if i + 1 < n_u {
            let s1 = 10.0_f64.powf(-2.0 + 4.0 * ((i + 1) as f64) / ((n_u - 1) as f64));
            kkt_rows[i].push((i + 1, -0.5 * s * s1));
            kkt_rows[i + 1].push((i, -0.5 * s * s1));
        }
    }
    for j in 0..n_p {
        let r_p = n_u + j;
        let u1 = (2 * j) % n_u;
        let u2 = (2 * j + 1) % n_u;
        let sp = 10.0_f64.powf(-2.0 + 4.0 * (j as f64) / ((n_p - 1) as f64));
        kkt_rows[u1].push((r_p, 1.5 * sp));
        kkt_rows[r_p].push((u1, 1.5 * sp));
        kkt_rows[u2].push((r_p, -1.2 * sp));
        kkt_rows[r_p].push((u2, -1.2 * sp));
    }
    let mut krp = Vec::with_capacity(n_kkt + 1);
    let mut kci = Vec::new();
    let mut kvals = Vec::new();
    krp.push(0i32);
    for row in &mut kkt_rows {
        row.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in row.iter() {
            kci.push(c as i32);
            kvals.push(F::from_f64(v));
        }
        krp.push(kci.len() as i32);
    }
    let a_kkt = CsrMatrix::from_host(client, n_kkt, n_kkt, &krp, &kci, &kvals).unwrap();
    let b_kkt = make_rhs::<R, F>(client, n_kkt, 9001);
    let mut x_kkt = DeviceVec::<R, F>::zeros(client, n_kkt);

    for method in [EquilibrationMethod::RuizInf, EquilibrationMethod::Mc64] {
        let cfg = LdltConfig {
            equilibration: method,
            ..Default::default()
        };
        let mut ldlt =
            SparseLdlt::analyze_csr_with_config(client, &a_kkt, Ordering::Amd, cfg).unwrap();
        ldlt.factorize(client, &a_kkt).unwrap();
        let inertia = ldlt.inertia();
        assert_eq!(
            inertia.positive, n_u,
            "KKT positive inertia must be preserved under {method:?}"
        );
        assert_eq!(
            inertia.negative, n_p,
            "KKT negative inertia must be preserved under {method:?}"
        );
        assert_eq!(inertia.zero, 0);
        ldlt.solve(client, &b_kkt, &mut x_kkt).unwrap();
        let res = rel_residual(client, &a_kkt, &x_kkt, &b_kkt);
        assert!(
            res < solve_tol,
            "SparseLdlt({method:?}) KKT residual too high: {res:e}"
        );
    }
}

// ============================================================================
// Pillar 3: Chow–Patel ParIC(0) & ParILU(0)
// ============================================================================

fn check_par_ic_and_par_ilu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let nx = 16;
    let ny = 16;
    let n = nx * ny;
    let a_spd = build_poisson_2d::<R, F>(client, nx, ny, 0.25);
    let b = make_rhs::<R, F>(client, n, 300);
    let tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };
    let iter_cfg = IterativeConfig {
        max_iters: 400,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };

    // 1. ParIC(0): ExactSpTrsv (Natural, RCM, Multicolor) + JacobiIter + nonlinear_residual + refactorize.
    let (mc_perm, _) = multicolor_order(client, &a_spd).unwrap();
    for (label, cfg) in [
        (
            "natural-exact",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: 0.0,
                ordering: Ordering::Natural,
            },
        ),
        (
            "rcm-exact",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: 0.0,
                ordering: Ordering::Rcm,
            },
        ),
        (
            "multicolor-exact",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: 0.0,
                ordering: Ordering::Custom(mc_perm),
            },
        ),
        (
            "natural-jacobi",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::JacobiIter { sweeps: 4 },
                diag_shift: 0.0,
                ordering: Ordering::Natural,
            },
        ),
    ] {
        let pre = ParIc0Preconditioner::from_csr_with_config(client, &a_spd, &cfg).unwrap();
        let nl_res = pre.nonlinear_residual(client).unwrap();
        assert!(
            nl_res < 5.0e-3,
            "ParIC({label}) nonlinear residual too high: {nl_res:e}"
        );
        let mut x = DeviceVec::<R, F>::zeros(client, n);
        let rep = pcg_solve(client, &a_spd, &pre, &b, &mut x, &iter_cfg).unwrap();
        assert!(rep.converged, "PCG+ParIC({label}) failed to converge");
        assert!(rel_residual(client, &a_spd, &x, &b) < tol * 20.0);

        // Zero-alloc refactorize on updated values sharing the same pattern.
        let mut a_mod = build_poisson_2d::<R, F>(client, nx, ny, 0.25);
        let (_, _, vals_mod) = build_poisson_2d::<R, F>(client, nx, ny, 1.5)
            .to_host(client)
            .unwrap();
        a_mod.update_values(client, &vals_mod).unwrap();
        let mut a_same_pat = build_poisson_2d::<R, F>(client, nx, ny, 0.25);
        // Refactorize using the original matrix handle updated in place!
        let pre_orig =
            ParIc0Preconditioner::from_csr_with_config(client, &a_same_pat, &cfg).unwrap();
        let mut pre_ref = pre_orig;
        a_same_pat.update_values(client, &vals_mod).unwrap();
        pre_ref.refactorize(client, &a_same_pat).unwrap();
        let mut x2 = DeviceVec::<R, F>::zeros(client, n);
        let rep2 = pcg_solve(client, &a_same_pat, &pre_ref, &b, &mut x2, &iter_cfg).unwrap();
        assert!(
            rep2.converged,
            "PCG+ParIC({label}) after refactorize failed"
        );
        assert!(rel_residual(client, &a_same_pat, &x2, &b) < tol * 20.0);
        let _ = a_mod;
    }

    // 2. ParILU(0): nonsymmetric convection-diffusion with GMRES & BiCGSTAB.
    let mut a_ns = build_conv_diff_2d::<R, F>(client, nx, ny, 0.6, 0.3);
    let gmres_cfg = GmresConfig {
        restart: 30,
        max_iters: 300,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };
    for (label, cfg) in [
        (
            "natural-exact",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: 0.0,
                ordering: Ordering::Natural,
            },
        ),
        (
            "rcm-exact",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::ExactSpTrsv,
                diag_shift: 0.0,
                ordering: Ordering::Rcm,
            },
        ),
        (
            "natural-jacobi",
            ParIluConfig {
                sweeps: 6,
                apply_mode: ParIluApplyMode::JacobiIter { sweeps: 4 },
                diag_shift: 0.0,
                ordering: Ordering::Natural,
            },
        ),
    ] {
        let mut pre = ParIlu0Preconditioner::from_csr_with_config(client, &a_ns, &cfg).unwrap();
        let nl_res = pre.nonlinear_residual(client).unwrap();
        assert!(
            nl_res < 5.0e-3,
            "ParILU({label}) nonlinear residual too high: {nl_res:e}"
        );
        let mut x = DeviceVec::<R, F>::zeros(client, n);
        let rep = gmres_solve(client, &a_ns, &pre, &b, &mut x, &gmres_cfg).unwrap();
        assert!(rep.converged, "GMRES+ParILU({label}) failed");
        assert!(rel_residual(client, &a_ns, &x, &b) < tol * 20.0);

        let mut x_bc = DeviceVec::<R, F>::zeros(client, n);
        let rep_bc = bicgstab_solve(client, &a_ns, &pre, &b, &mut x_bc, &iter_cfg).unwrap();
        assert!(rep_bc.converged, "BiCGSTAB+ParILU({label}) failed");

        // Verify refactorize on modified values.
        let (_, _, new_vals) = build_conv_diff_2d::<R, F>(client, nx, ny, 0.3, 1.0)
            .to_host(client)
            .unwrap();
        let (_, _, orig_vals) = a_ns.to_host(client).unwrap();
        a_ns.update_values(client, &new_vals).unwrap();
        pre.refactorize(client, &a_ns).unwrap();
        let mut x2 = DeviceVec::<R, F>::zeros(client, n);
        let rep2 = gmres_solve(client, &a_ns, &pre, &b, &mut x2, &gmres_cfg).unwrap();
        assert!(rep2.converged, "GMRES+ParILU({label}) refactorize failed");
        a_ns.update_values(client, &orig_vals).unwrap();
    }
}

// ============================================================================
// Pillar 4: Fill-Level IC(k), ILU(k), and Dual-Threshold ILUT(p, tau)
// ============================================================================

fn check_iluk_ick_and_ilut<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let nx = 18;
    let ny = 18;
    let n = nx * ny;
    let mut a_spd = build_poisson_2d::<R, F>(client, nx, ny, 0.05);
    let b = make_rhs::<R, F>(client, n, 400);
    let tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };
    let iter_cfg = IterativeConfig {
        max_iters: 400,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };

    // 1. IC(0) vs IC(1) vs IC(2): monotone fill increase & PCG iteration reduction!
    let mut prev_nnz = 0usize;
    let mut prev_iters = usize::MAX;
    for k in [0usize, 1, 2] {
        let mut ick = IckPreconditioner::from_csr_with_config(
            client,
            &a_spd,
            &IckConfig {
                fill_level: k,
                ordering: Ordering::Rcm,
                use_par_factor: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ick.fill_level(), k);
        assert!(
            ick.factor_nnz() > prev_nnz,
            "IC({k}) nnz {} should exceed previous {}",
            ick.factor_nnz(),
            prev_nnz
        );
        let mut x = DeviceVec::<R, F>::zeros(client, n);
        let rep = pcg_solve(client, &a_spd, &ick, &b, &mut x, &iter_cfg).unwrap();
        assert!(rep.converged, "PCG+IC({k}) failed");
        assert!(rel_residual(client, &a_spd, &x, &b) < tol * 20.0);
        assert!(
            rep.iterations <= prev_iters,
            "IC({k}) iters ({}) should be <= previous ({prev_iters})",
            rep.iterations
        );
        prev_nnz = ick.factor_nnz();
        prev_iters = rep.iterations;

        // Verify GPU refactorize on IC(1).
        if k == 1 {
            let (_, _, orig_vals) = a_spd.to_host(client).unwrap();
            let (_, _, mod_vals) = build_poisson_2d::<R, F>(client, nx, ny, 0.5)
                .to_host(client)
                .unwrap();
            a_spd.update_values(client, &mod_vals).unwrap();
            ick.refactorize(client, &a_spd).unwrap();
            let mut x2 = DeviceVec::<R, F>::zeros(client, n);
            let rep2 = pcg_solve(client, &a_spd, &ick, &b, &mut x2, &iter_cfg).unwrap();
            assert!(rep2.converged, "PCG+IC(1) refactorize failed");
            a_spd.update_values(client, &orig_vals).unwrap();
        }
    }

    // Also test ParIC(1) (use_par_factor: true).
    let par_ic1 = IckPreconditioner::from_csr_with_config(
        client,
        &a_spd,
        &IckConfig {
            fill_level: 1,
            ordering: Ordering::Natural,
            use_par_factor: true,
            par_sweeps: 8,
            diag_shift: 0.0,
        },
    )
    .unwrap();
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let rep = pcg_solve(client, &a_spd, &par_ic1, &b, &mut x, &iter_cfg).unwrap();
    assert!(rep.converged, "PCG+ParIC(1) failed");
    assert!(rel_residual(client, &a_spd, &x, &b) < tol * 20.0);

    // 2. ILU(0) vs ILU(1) vs ILU(2) on nonsymmetric convection-diffusion.
    let mut a_ns = build_conv_diff_2d::<R, F>(client, nx, ny, 0.8, 0.1);
    let gmres_cfg = GmresConfig {
        restart: 40,
        max_iters: 300,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };
    let mut prev_lu_nnz = 0usize;
    let mut prev_lu_iters = usize::MAX;
    for k in [0usize, 1, 2] {
        let mut iluk = IlukPreconditioner::from_csr_with_config(
            client,
            &a_ns,
            &IlukConfig {
                fill_level: k,
                ordering: Ordering::Rcm,
                use_par_factor: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(iluk.factor_nnz() > prev_lu_nnz);
        let mut x = DeviceVec::<R, F>::zeros(client, n);
        let rep = gmres_solve(client, &a_ns, &iluk, &b, &mut x, &gmres_cfg).unwrap();
        assert!(rep.converged, "GMRES+ILU({k}) failed");
        assert!(rel_residual(client, &a_ns, &x, &b) < tol * 20.0);
        assert!(rep.iterations <= prev_lu_iters);
        prev_lu_nnz = iluk.factor_nnz();
        prev_lu_iters = rep.iterations;

        if k == 1 {
            let (_, _, orig_vals) = a_ns.to_host(client).unwrap();
            let (_, _, mod_vals) = build_conv_diff_2d::<R, F>(client, nx, ny, 0.4, 0.8)
                .to_host(client)
                .unwrap();
            a_ns.update_values(client, &mod_vals).unwrap();
            iluk.refactorize(client, &a_ns).unwrap();
            let mut x2 = DeviceVec::<R, F>::zeros(client, n);
            let rep2 = gmres_solve(client, &a_ns, &iluk, &b, &mut x2, &gmres_cfg).unwrap();
            assert!(rep2.converged, "GMRES+ILU(1) refactorize failed");
            a_ns.update_values(client, &orig_vals).unwrap();
        }
    }

    // ParILU(1) mode.
    let par_ilu1 = IlukPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &IlukConfig {
            fill_level: 1,
            ordering: Ordering::Natural,
            use_par_factor: true,
            par_sweeps: 8,
            diag_shift: 0.0,
        },
    )
    .unwrap();
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let rep = gmres_solve(client, &a_ns, &par_ilu1, &b, &mut x, &gmres_cfg).unwrap();
    assert!(rep.converged, "GMRES+ParILU(1) failed");

    // 3. ILUT(p, tau) on convection-diffusion AND on a zero-diagonal ill-scaled matrix via MC64Ruiz!
    let ilut = IlutPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &IlutConfig {
            drop_tol: 1.0e-3,
            max_fill_per_row: 15,
            pivot_tol: 1.0e-12,
            ordering: Ordering::Rcm,
            equilibration: EquilibrationMethod::None,
        },
    )
    .unwrap();
    assert!(ilut.fill_ratio() >= 1.0);
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let rep = gmres_solve(client, &a_ns, &ilut, &b, &mut x, &gmres_cfg).unwrap();
    assert!(rep.converged, "GMRES+ILUT failed");
    assert!(
        rep.iterations <= 15,
        "ILUT(15, 1e-3) should converge rapidly, got {} iters",
        rep.iterations
    );

    // Zero-diagonal ill-scaled system: ILUT + MC64Ruiz + RCM!
    let n_z = 64;
    let cd_z = build_conv_diff_2d::<R, F>(client, 8, 8, 0.5, 0.4);
    let (zrp0, zci0, zvals0) = cd_z.to_host(client).unwrap();
    let mut zrp = Vec::with_capacity(n_z + 1);
    let mut zci = Vec::new();
    let mut zvals = Vec::new();
    zrp.push(0i32);
    for r in 0..n_z {
        let src_r = (r + 5) % n_z;
        let rs = 10.0_f64.powf(-2.0 + 4.0 * (r as f64) / ((n_z - 1) as f64));
        for p in (zrp0[src_r] as usize)..(zrp0[src_r + 1] as usize) {
            let c = zci0[p] as usize;
            if c != r {
                zci.push(c as i32);
                zvals.push(F::from_f64(zvals0[p].to_f64_val() * rs));
            }
        }
        zrp.push(zci.len() as i32);
    }
    let a_zd = CsrMatrix::from_host(client, n_z, n_z, &zrp, &zci, &zvals).unwrap();
    let b_zd = make_rhs::<R, F>(client, n_z, 555);
    let ilut_mc64 = IlutPreconditioner::from_csr_with_config(
        client,
        &a_zd,
        &IlutConfig {
            drop_tol: 1.0e-3,
            max_fill_per_row: 20,
            pivot_tol: 1.0e-12,
            ordering: Ordering::Rcm,
            equilibration: EquilibrationMethod::Mc64Ruiz,
        },
    )
    .unwrap();
    let mut x_zd = DeviceVec::<R, F>::zeros(client, n_z);
    let rep_zd = gmres_solve(client, &a_zd, &ilut_mc64, &b_zd, &mut x_zd, &gmres_cfg).unwrap();
    assert!(
        rep_zd.converged,
        "GMRES+ILUT(MC64Ruiz) on zero-diagonal system failed"
    );
    assert!(rel_residual(client, &a_zd, &x_zd, &b_zd) < tol * 50.0);
}

// ============================================================================
// Pillar 5: SPAI & Factorized SAINV / AINV
// ============================================================================

fn approx_inv_frob_error<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    m: &CsrMatrix<R, F>,
) -> f64 {
    let prod = libresparse::csr_spgemm(client, m, a).unwrap();
    let n = prod.nrows();
    let (rp, ci, vals) = prod.to_host(client).unwrap();
    let mut err_sq = 0.0_f64;
    for r in 0..n {
        let mut saw_diag = false;
        for p in (rp[r] as usize)..(rp[r + 1] as usize) {
            let c = ci[p] as usize;
            let v = vals[p].to_f64_val();
            if c == r {
                err_sq += (v - 1.0) * (v - 1.0);
                saw_diag = true;
            } else {
                err_sq += v * v;
            }
        }
        if !saw_diag {
            err_sq += 1.0;
        }
    }
    err_sq.sqrt()
}

fn check_spai_and_ainv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let nx = 14;
    let ny = 14;
    let n = nx * ny;
    let mut a_spd = build_poisson_2d::<R, F>(client, nx, ny, 0.5);
    let a_ns = build_conv_diff_2d::<R, F>(client, nx, ny, 0.6, 0.5);
    let b = make_rhs::<R, F>(client, n, 700);
    let tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };
    let iter_cfg = IterativeConfig {
        max_iters: 400,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };
    let gmres_cfg = GmresConfig {
        restart: 30,
        max_iters: 300,
        rtol: tol,
        atol: 0.0,
        ..Default::default()
    };

    // 1. SPAI: SparsityOfA vs PowerOfA(2) vs Adaptive.
    let mut spai_1 = SpaiPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &SpaiConfig {
            pattern: SpaiPattern::SparsityOfA,
            regularization: 1.0e-12,
        },
    )
    .unwrap();
    let spai_2 = SpaiPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &SpaiConfig {
            pattern: SpaiPattern::PowerOfA(2),
            regularization: 1.0e-12,
        },
    )
    .unwrap();
    let spai_ad = SpaiPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &SpaiConfig {
            pattern: SpaiPattern::Adaptive {
                max_nnz_per_row: 12,
                residual_tol: 0.10,
            },
            regularization: 1.0e-12,
        },
    )
    .unwrap();

    let err_1 = approx_inv_frob_error(client, &a_ns, spai_1.matrix());
    let err_2 = approx_inv_frob_error(client, &a_ns, spai_2.matrix());
    let err_ad = approx_inv_frob_error(client, &a_ns, spai_ad.matrix());
    assert!(
        err_2 < err_1,
        "SPAI PowerOfA(2) error ({err_2:.4}) must be < SparsityOfA ({err_1:.4})"
    );
    assert!(
        err_ad < err_1,
        "Adaptive SPAI error ({err_ad:.4}) must be < SparsityOfA ({err_1:.4})"
    );

    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let rep1 = gmres_solve(client, &a_ns, &spai_1, &b, &mut x, &gmres_cfg).unwrap();
    assert!(rep1.converged);
    let mut x2 = DeviceVec::<R, F>::zeros(client, n);
    let rep2 = gmres_solve(client, &a_ns, &spai_2, &b, &mut x2, &gmres_cfg).unwrap();
    assert!(rep2.converged);
    assert!(rep2.iterations <= rep1.iterations);
    let mut x3 = DeviceVec::<R, F>::zeros(client, n);
    let rep3 = gmres_solve(client, &a_ns, &spai_ad, &b, &mut x3, &gmres_cfg).unwrap();
    assert!(rep3.converged);

    // Verify SPAI GPU refactorize matches fresh build on updated values.
    let mut a_ref = build_conv_diff_2d::<R, F>(client, nx, ny, 0.6, 0.5);
    let mut spai_ref = SpaiPreconditioner::from_csr(client, &a_ref).unwrap();
    let (_, _, new_vals) = build_conv_diff_2d::<R, F>(client, nx, ny, 0.2, 2.0)
        .to_host(client)
        .unwrap();
    a_ref.update_values(client, &new_vals).unwrap();
    spai_ref.refactorize(client, &a_ref).unwrap();
    let spai_fresh = SpaiPreconditioner::from_csr(client, &a_ref).unwrap();
    let (_, _, v_ref) = spai_ref.matrix().to_host(client).unwrap();
    let (_, _, v_fresh) = spai_fresh.matrix().to_host(client).unwrap();
    let diff_tol = if F::is_f64() { 1.0e-11 } else { 1.0e-5 };
    for (vr, vf) in v_ref.iter().zip(v_fresh.iter()) {
        assert!((vr.to_f64_val() - vf.to_f64_val()).abs() < diff_tol);
    }
    let _ = &mut spai_1;

    // Verify SPAI apply_mat (SpMM) matches column-by-column apply (SpMV).
    let k_cols = 4;
    let r_host: Vec<F> = (0..(n * k_cols))
        .map(|i| F::from_f64(det_val(8000 + i as u64)))
        .collect();
    let r_mat = DenseMatrix::from_col_major(client, n, k_cols, &r_host).unwrap();
    let mut z_mat = DenseMatrix::<R, F>::zeros(client, n, k_cols);
    spai_2.apply_mat(client, &r_mat, &mut z_mat).unwrap();
    let z_mat_host = z_mat.to_col_major_vec(client).unwrap();
    let mut z_col = DeviceVec::<R, F>::zeros(client, n);
    for col in 0..k_cols {
        let r_col = DeviceVec::from_slice(client, &r_host[col * n..(col + 1) * n]);
        spai_2.apply(client, &r_col, &mut z_col).unwrap();
        let zc = z_col.to_vec(client).unwrap();
        for row in 0..n {
            assert!(
                (z_mat_host[col * n + row].to_f64_val() - zc[row].to_f64_val()).abs()
                    < diff_tol * 10.0
            );
        }
    }

    // Verify hub-row fallback (s > 36) on a 48x48 arrow matrix with a dense row of 48 nonzeros!
    let n_arr = 48;
    let mut arp = Vec::with_capacity(n_arr + 1);
    let mut aci = Vec::new();
    let mut avals = Vec::new();
    arp.push(0i32);
    for r in 0..n_arr {
        if r == 0 {
            for c in 0..n_arr {
                aci.push(c as i32);
                avals.push(F::from_f64(if c == 0 { 100.0 } else { 0.5 }));
            }
        } else {
            aci.push(0i32);
            avals.push(F::from_f64(0.5));
            aci.push(r as i32);
            avals.push(F::from_f64(5.0 + 0.1 * (r as f64)));
        }
        arp.push(aci.len() as i32);
    }
    let a_arrow = CsrMatrix::from_host(client, n_arr, n_arr, &arp, &aci, &avals).unwrap();
    let spai_arrow = SpaiPreconditioner::from_csr(client, &a_arrow).unwrap();
    // Row 0 has s=48 (> SPAI_MAX_GPU_S=36), exercising the host QR fallback; since row 0 of M
    // spans all 48 rows of A, row 0 of (M*A - I) must be exact to machine precision, while
    // rows 1..48 approximate the dense rank-1 Schur-complement fill within ~2e-2.
    let (mrp, mci, mvals) = spai_arrow.matrix().to_host(client).unwrap();
    let (arp_h, aci_h, avals_h) = a_arrow.to_host(client).unwrap();
    let mut row0_prod = vec![0.0_f64; n_arr];
    for p in (mrp[0] as usize)..(mrp[1] as usize) {
        let j = mci[p] as usize;
        let mij = mvals[p].to_f64_val();
        for q in (arp_h[j] as usize)..(arp_h[j + 1] as usize) {
            row0_prod[aci_h[q] as usize] += mij * avals_h[q].to_f64_val();
        }
    }
    row0_prod[0] -= 1.0;
    let row0_err = row0_prod.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        row0_err < if F::is_f64() { 1.0e-10 } else { 1.0e-4 },
        "Arrow hub row 0 (s=48) SPAI residual must be machine-exact, got {row0_err:e}"
    );
    let arrow_err = approx_inv_frob_error(client, &a_arrow, spai_arrow.matrix());
    assert!(
        arrow_err < 0.05,
        "Arrow matrix SPAI overall Frobenius error too high: {arrow_err:e}"
    );

    // 2. Stabilized SPD SAINV (natural + RCM): PCG AND LOBPCG block apply_mat!
    for ord in [Ordering::Natural, Ordering::Rcm] {
        let sainv = AinvPreconditioner::from_csr_with_config(
            client,
            &a_spd,
            &AinvConfig {
                drop_tol: 0.05,
                max_nnz_per_col: 24,
                symmetric: true,
                ordering: ord,
            },
        )
        .unwrap();
        assert!(sainv.is_symmetric());
        let mut x_s = DeviceVec::<R, F>::zeros(client, n);
        let rep_s = pcg_solve(client, &a_spd, &sainv, &b, &mut x_s, &iter_cfg).unwrap();
        assert!(rep_s.converged, "PCG+SAINV failed");
        assert!(rel_residual(client, &a_spd, &x_s, &b) < tol * 20.0);

        // Verify SAINV works cleanly inside block LOBPCG (exercising apply_mat via 2x csr_spmm)!
        let eig_res = lobpcg_solve(
            client,
            &a_spd,
            &sainv,
            &LobpcgConfig {
                num_eigenvalues: 3,
                max_iter: 150,
                tol: if F::is_f64() { 1.0e-7 } else { 1.0e-3 },
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
        assert!(
            eig_res.converged,
            "LOBPCG+SAINV should converge all 3 eigenpairs"
        );
    }

    // 3. Nonsymmetric AINV: GMRES + BiCGSTAB + apply_mat parity.
    let ainv_ns = AinvPreconditioner::from_csr_with_config(
        client,
        &a_ns,
        &AinvConfig {
            drop_tol: 0.05,
            max_nnz_per_col: 24,
            symmetric: false,
            ordering: Ordering::Rcm,
        },
    )
    .unwrap();
    assert!(!ainv_ns.is_symmetric());
    let mut x_g = DeviceVec::<R, F>::zeros(client, n);
    let rep_g = gmres_solve(client, &a_ns, &ainv_ns, &b, &mut x_g, &gmres_cfg).unwrap();
    assert!(rep_g.converged, "GMRES+AINV failed");
    assert!(rel_residual(client, &a_ns, &x_g, &b) < tol * 20.0);

    let mut x_b = DeviceVec::<R, F>::zeros(client, n);
    let rep_b = bicgstab_solve(client, &a_ns, &ainv_ns, &b, &mut x_b, &iter_cfg).unwrap();
    assert!(rep_b.converged, "BiCGSTAB+AINV failed");

    // Verify AINV apply_mat matches column-by-column apply.
    ainv_ns.apply_mat(client, &r_mat, &mut z_mat).unwrap();
    let z_ainv_host = z_mat.to_col_major_vec(client).unwrap();
    for col in 0..k_cols {
        let r_col = DeviceVec::from_slice(client, &r_host[col * n..(col + 1) * n]);
        ainv_ns.apply(client, &r_col, &mut z_col).unwrap();
        let zc = z_col.to_vec(client).unwrap();
        for row in 0..n {
            assert!(
                (z_ainv_host[col * n + row].to_f64_val() - zc[row].to_f64_val()).abs()
                    < diff_tol * 10.0
            );
        }
    }
    let _ = &mut a_spd;
}

// ============================================================================
// Multi-Backend Test Harness
// ============================================================================

macro_rules! preconditioners_suite {
    ($mod_name:ident, $runtime:ty, $device:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn rcm_and_multicolor_orderings() {
                let client = <$runtime>::client(&$device);
                check_rcm_and_multicolor::<$runtime, $float>(&client);
            }

            #[test]
            fn equilibration_and_mc64() {
                let client = <$runtime>::client(&$device);
                check_equilibration_and_mc64::<$runtime, $float>(&client);
            }

            #[test]
            fn par_ic_and_par_ilu() {
                let client = <$runtime>::client(&$device);
                check_par_ic_and_par_ilu::<$runtime, $float>(&client);
            }

            #[test]
            fn iluk_ick_and_ilut() {
                let client = <$runtime>::client(&$device);
                check_iluk_ick_and_ilut::<$runtime, $float>(&client);
            }

            #[test]
            fn spai_and_ainv() {
                let client = <$runtime>::client(&$device);
                check_spai_and_ainv::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
preconditioners_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f64
);

#[cfg(feature = "cuda")]
preconditioners_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f32
);

#[cfg(feature = "wgpu-spirv")]
preconditioners_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f64
);

#[cfg(feature = "wgpu")]
preconditioners_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f32
);
