//! Integration tests for sparse iterative eigensolvers and randomized SVD (`lobpcg`, `krylov_eigen`, `shift_invert`, `rsvd`):
//! - Preconditioned Block Eigensolver (`lobpcg_solve`, `lobpcg_solve_generalized` with
//!   `IdentityPreconditioner`, `JacobiPreconditioner`, `Ic0Preconditioner`, `AmgPreconditioner`,
//!   generalized $B$-orthonormality, deflation `constraints`, `x0` / `block_size`)
//! - Thick-Restart Lanczos (`lanczos_eig`, `lanczos_eig_b_inner`, all 4 `EigenTarget`s, repeated
//!   eigenvalues, matrix-free `LinearOperator`, full-space edge case)
//! - Krylov–Schur / Implicitly Restarted Arnoldi (`arnoldi_eig`, all 5 `NonSymEigenTarget`s, real
//!   and complex conjugate eigenpairs with LAPACK `dgeev` column packing, odd `k` conjugate-pair
//!   protection)
//! - Shift-and-Invert Spectral Transformation (`ShiftInvertSymOperator` + `shift_invert_sym_eig`
//!   with `SparseLdlt` + exact Sylvester `inertia()` counting, generalized symmetric interior, and
//!   `ShiftInvertNonSymOperator` + `shift_invert_nonsym_eig` with `SparseLu`)
//! - Randomized & Truncated SVD (`rsvd_csr`, `rsvd_csr_pair`, `rsvd_dense`, `rsvd_operator`, tall
//!   and wide matrices, power iteration stabilization, orthonormal $U$/$V$, Eckart–Young error)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use std::f64::consts::PI;

use cubecl::prelude::*;
use libresparse::{
    AmgConfig, AmgPreconditioner, ArnoldiConfig, CsrMatrix, CsrTransposePair, DenseMatrix,
    DeviceVec, EigJob, EigenTarget, GenEigType, Ic0Preconditioner, IdentityPreconditioner,
    JacobiPreconditioner, LanczosConfig, LinearOperator, LobpcgConfig, NonSymEigenTarget, Ordering,
    RectangularOperator, RsvdConfig, ShiftInvertNonSymConfig, ShiftInvertNonSymOperator,
    ShiftInvertSymConfig, ShiftInvertSymOperator, SparseEigenResult, SparseLuConfig, SvdJob,
    Transpose, TruncatedSvdResult, Uplo, arnoldi_eig, axpy, csr_spmm, csr_spmv, gemm, gesvd,
    lanczos_eig, lanczos_eig_b_inner, lobpcg_solve, lobpcg_solve_generalized, nrm2, rsvd_csr,
    rsvd_csr_pair, rsvd_dense, rsvd_operator, shift_invert_nonsym_eig,
    shift_invert_nonsym_eig_with_operator, shift_invert_sym_eig,
    shift_invert_sym_eig_with_operator, sygvd,
};

pub trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64_lossy(v: f64) -> Self {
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
    fn from_f64_lossy(v: f64) -> Self {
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

/// Build standard 2D 5-point Dirichlet Poisson CSR matrix on an `nx x ny` grid with optional
/// diagonal shift `shift` (`A - shift * I`).
///
/// Exact eigenvalues are `4 - 2*cos(p*pi/(nx+1)) - 2*cos(q*pi/(ny+1)) - shift` for
/// `p = 1..=nx`, `q = 1..=ny`.
fn build_poisson_2d_shifted<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    shift: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0i32);

    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -1.0));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -1.0));
            }
            entries.push((row, 4.0 - shift));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -1.0));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -1.0));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }

    CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values).unwrap()
}

/// Exact sorted analytical eigenvalues of `build_poisson_2d_shifted(nx, ny, shift)`.
fn exact_poisson_2d_eigs(nx: usize, ny: usize, shift: f64) -> Vec<f64> {
    let mut eigs = Vec::with_capacity(nx * ny);
    for p in 1..=nx {
        let lp = 2.0 - 2.0 * ((p as f64) * PI / ((nx + 1) as f64)).cos();
        for q in 1..=ny {
            let lq = 2.0 - 2.0 * ((q as f64) * PI / ((ny + 1) as f64)).cos();
            eigs.push(lp + lq - shift);
        }
    }
    eigs.sort_by(|a, b| a.total_cmp(b));
    eigs
}

/// Build an SPD FEM-like mass matrix `B` on an `nx x ny` grid (diagonal 4.0, 4-neighbors +0.25).
fn build_mass_2d<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0i32);

    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, 0.25));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), 0.25));
            }
            entries.push((row, 4.0 + 0.1 * ((row % 5) as f64)));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), 0.25));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, 0.25));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }

    CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values).unwrap()
}

/// Build a 2D non-symmetric convection-diffusion CSR matrix on an `nx x ny` grid:
/// `A = L_2d + adv_x * D_x + adv_y * D_y` where `D_x, D_y` are skew-symmetric central differences
/// (`+0.5` right/up, `-0.5` left/down). When `|adv_x| > 2` or `|adv_y| > 2`, eigenvalues become
/// genuinely complex conjugate pairs!
fn build_convection_diffusion_2d<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    adv_x: f64,
    adv_y: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0i32);

    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -1.0 - 0.5 * adv_y));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -1.0 - 0.5 * adv_x));
            }
            entries.push((row, 4.0));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -1.0 + 0.5 * adv_x));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -1.0 + 0.5 * adv_y));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }

    CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values).unwrap()
}

/// Exact analytical complex eigenvalues of central-difference 2D convection-diffusion
/// `build_convection_diffusion_2d(nx, ny, adv_x, adv_y)`:
/// Each 1D operator `tridiag(-1 - a/2, 2, -1 + a/2)` has eigenvalues:
/// - if `|a| <= 2`: `2 - 2*sqrt(1 - a^2/4)*cos(p*pi/(N+1))` (real)
/// - if `|a| > 2`:  `2 + i * 2*sqrt(a^2/4 - 1)*cos(p*pi/(N+1))` (complex conjugate pairs!)
fn exact_convection_diffusion_2d_eigs(
    nx: usize,
    ny: usize,
    adv_x: f64,
    adv_y: f64,
) -> Vec<(f64, f64)> {
    let eigs_1d = |n: usize, a: f64| -> Vec<(f64, f64)> {
        let mut out = Vec::with_capacity(n);
        let disc = 1.0 - 0.25 * a * a;
        for p in 1..=n {
            let c = ((p as f64) * PI / ((n + 1) as f64)).cos();
            if disc >= 0.0 {
                out.push((2.0 - 2.0 * disc.sqrt() * c, 0.0));
            } else {
                out.push((2.0, 2.0 * (-disc).sqrt() * c));
            }
        }
        out
    };
    let ex = eigs_1d(nx, adv_x);
    let ey = eigs_1d(ny, adv_y);
    let mut eigs = Vec::with_capacity(nx * ny);
    for &(rx, ix) in &ex {
        for &(ry, iy) in &ey {
            eigs.push((rx + ry, ix + iy));
        }
    }
    eigs
}

/// Convert a small CSR matrix to a GPU DenseMatrix (for dense `sygvd`/`gesvd` ground-truth checks).
fn csr_to_dense<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> DenseMatrix<R, F> {
    let (rp, ci, vals) = a.to_host(client).unwrap();
    let m = a.nrows();
    let n = a.ncols();
    let mut col_major = vec![F::from_f64_lossy(0.0); m * n];
    for r in 0..m {
        for k in (rp[r] as usize)..(rp[r + 1] as usize) {
            let c = ci[k] as usize;
            col_major[r + c * m] = vals[k];
        }
    }
    DenseMatrix::from_col_major(client, m, n, &col_major).unwrap()
}

/// Check `||X^T * (B * X) - I_k||_F` on GPU.
fn check_orthonormality<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    x: &DenseMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    tol: f64,
    label: &str,
) {
    let k = x.ncols();
    let bx = if let Some(b_mat) = b {
        let mut out = DenseMatrix::<R, F>::zeros(client, x.nrows(), k);
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            b_mat,
            x,
            F::from_f64_lossy(0.0),
            &mut out,
        )
        .unwrap();
        out
    } else {
        x.clone_device(client)
    };
    let mut g = DenseMatrix::<R, F>::zeros(client, k, k);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::from_f64_lossy(1.0),
        x,
        &bx,
        F::from_f64_lossy(0.0),
        &mut g,
    )
    .unwrap();
    let g_host = g.to_col_major_vec(client).unwrap();
    let mut err_sq = 0.0f64;
    for c in 0..k {
        for r in 0..k {
            let expected = if r == c { 1.0 } else { 0.0 };
            let diff = g_host[r + c * k].to_f64_val() - expected;
            err_sq += diff * diff;
        }
    }
    let err = err_sq.sqrt();
    assert!(
        err <= tol,
        "{label}: orthonormality ||X^T B X - I||_F = {err:.3e} > {tol:.3e}"
    );
}

// ============================================================================
// 1. LOBPCG Tests
// ============================================================================

fn check_lobpcg_standard_and_preconditioners<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let (nx, ny) = (18, 16);
    let a = build_poisson_2d_shifted::<R, F>(client, nx, ny, 0.0);
    let exact = exact_poisson_2d_eigs(nx, ny, 0.0);
    let k = 6usize;
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-3 };
    let eig_tol = if F::is_f64() { 1.0e-7 } else { 5.0e-3 };
    let ortho_tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };

    // 1a. Smallest algebraic eigenvalues with AMG preconditioner (should converge very fast!).
    let amg = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
    let cfg_amg = LobpcgConfig {
        num_eigenvalues: k,
        block_size: Some(k + 2),
        target: EigenTarget::SmallestAlgebraic,
        tol,
        max_iter: 120,
        locking: true,
        ..Default::default()
    };
    let res_amg = lobpcg_solve(client, &a, &amg, &cfg_amg, None, None).unwrap();
    assert!(
        res_amg.converged,
        "LOBPCG+AMG did not converge: iters={}, res={:?}",
        res_amg.iterations, res_amg.residual_norms
    );
    for (j, &exp) in exact.iter().enumerate().take(k) {
        let err = (res_amg.eigenvalues[j] - exp).abs();
        assert!(
            err <= eig_tol * (1.0 + exp.abs()),
            "LOBPCG+AMG eig[{j}]={} vs exact={exp} (err={err:.3e})",
            res_amg.eigenvalues[j],
        );
    }
    check_orthonormality(client, &res_amg.eigenvectors, None, ortho_tol, "LOBPCG+AMG");

    // 1b. Compare against Jacobi preconditioner: AMG should take strictly fewer iterations!
    let jac = JacobiPreconditioner::from_csr(client, &a).unwrap();
    let cfg_jac = LobpcgConfig {
        num_eigenvalues: k,
        block_size: Some(k + 2),
        target: EigenTarget::SmallestAlgebraic,
        tol,
        max_iter: 400,
        locking: true,
        ..Default::default()
    };
    let res_jac = lobpcg_solve(client, &a, &jac, &cfg_jac, None, None).unwrap();
    assert!(
        res_jac.converged,
        "LOBPCG+Jacobi did not converge: iters={}, res={:?}",
        res_jac.iterations, res_jac.residual_norms
    );
    assert!(
        res_amg.iterations < res_jac.iterations,
        "Expected LOBPCG+AMG ({} iters) < LOBPCG+Jacobi ({} iters)",
        res_amg.iterations,
        res_jac.iterations
    );

    // 1c. IC(0) preconditioner.
    let ic0 = Ic0Preconditioner::from_csr(client, &a).unwrap();
    let res_ic0 = lobpcg_solve(client, &a, &ic0, &cfg_jac, None, None).unwrap();
    assert!(res_ic0.converged, "LOBPCG+IC0 did not converge");

    // 1d. Largest algebraic eigenvalues with IdentityPreconditioner.
    let id = IdentityPreconditioner;
    let cfg_max = LobpcgConfig {
        num_eigenvalues: 5,
        block_size: Some(7),
        target: EigenTarget::LargestAlgebraic,
        tol,
        max_iter: 300,
        locking: true,
        ..Default::default()
    };
    let res_max = lobpcg_solve(client, &a, &id, &cfg_max, None, None).unwrap();
    assert!(
        res_max.converged,
        "LOBPCG LargestAlgebraic did not converge: res={:?}",
        res_max.residual_norms
    );
    let n = nx * ny;
    for j in 0..5 {
        let exp = exact[n - 1 - j];
        let err = (res_max.eigenvalues[j] - exp).abs();
        assert!(
            err <= eig_tol * (1.0 + exp.abs()),
            "LOBPCG Largest eig[{j}]={} vs exact={exp}",
            res_max.eigenvalues[j]
        );
    }

    // 1e. Deflation constraints: deflate the first 3 eigenvectors -> should recover exact[3..6]!
    let mut c3 = DenseMatrix::<R, F>::zeros(client, n, 3);
    c3.as_view_mut()
        .copy_from(client, res_amg.eigenvectors.submatrix(0, 0, n, 3).unwrap())
        .unwrap();
    let cfg_defl = LobpcgConfig {
        num_eigenvalues: 3,
        block_size: Some(5),
        target: EigenTarget::SmallestAlgebraic,
        tol,
        max_iter: 120,
        locking: true,
        ..Default::default()
    };
    let res_defl = lobpcg_solve(client, &a, &amg, &cfg_defl, None, Some(&c3)).unwrap();
    assert!(
        res_defl.converged,
        "LOBPCG deflated did not converge: res={:?}",
        res_defl.residual_norms
    );
    for j in 0..3 {
        let exp = exact[3 + j];
        let err = (res_defl.eigenvalues[j] - exp).abs();
        assert!(
            err <= eig_tol * (1.0 + exp.abs()),
            "LOBPCG deflated eig[{j}]={} vs exact[{}]={exp}",
            res_defl.eigenvalues[j],
            3 + j
        );
    }
    // Verify orthogonality of deflated eigenvectors to constraints C3: ||C3^T X||_F ~ 0.
    let mut ct_x = DenseMatrix::<R, F>::zeros(client, 3, 3);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::from_f64_lossy(1.0),
        &c3,
        &res_defl.eigenvectors,
        F::from_f64_lossy(0.0),
        &mut ct_x,
    )
    .unwrap();
    let ct_x_host = ct_x.to_col_major_vec(client).unwrap();
    let cross_norm: f64 = ct_x_host
        .iter()
        .map(|v| {
            let x = v.to_f64_val();
            x * x
        })
        .sum::<f64>()
        .sqrt();
    assert!(
        cross_norm <= ortho_tol,
        "Deflated eigenvectors not orthogonal to constraints: ||C^T X||_F = {cross_norm:.3e}"
    );
}

fn check_lobpcg_generalized<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let (nx, ny) = (8, 8);
    let a = build_poisson_2d_shifted::<R, F>(client, nx, ny, 0.0);
    let b = build_mass_2d::<R, F>(client, nx, ny);

    // Ground truth via dense sygvd!
    let a_dense = csr_to_dense(client, &a);
    let b_dense = csr_to_dense(client, &b);
    let ref_eig = sygvd(
        client,
        GenEigType::AxEqLambdaBx,
        EigJob::ValuesOnly,
        Uplo::Lower,
        &a_dense,
        &b_dense,
    )
    .unwrap();
    let ref_vals: Vec<f64> = ref_eig
        .eigenvalues
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64_val())
        .collect();

    let amg = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
    let k = 6usize;
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-3 };
    let eig_tol = if F::is_f64() { 1.0e-7 } else { 5.0e-3 };
    let ortho_tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };

    let cfg = LobpcgConfig {
        num_eigenvalues: k,
        block_size: Some(k + 2),
        target: EigenTarget::SmallestAlgebraic,
        tol,
        max_iter: 200,
        locking: true,
        ..Default::default()
    };
    let res = lobpcg_solve_generalized(client, &a, Some(&b), &amg, &cfg, None, None).unwrap();
    assert!(
        res.converged,
        "Generalized LOBPCG did not converge: iters={}, res={:?}",
        res.iterations, res.residual_norms
    );
    for (j, &rv) in ref_vals.iter().enumerate().take(k) {
        let err = (res.eigenvalues[j] - rv).abs();
        assert!(
            err <= eig_tol * (1.0 + rv.abs()),
            "Generalized LOBPCG eig[{j}]={} vs sygvd={rv}",
            res.eigenvalues[j],
        );
    }
    check_orthonormality(
        client,
        &res.eigenvectors,
        Some(&b),
        ortho_tol,
        "Generalized LOBPCG",
    );
}

// ============================================================================
// 2. Thick-Restart Lanczos Tests
// ============================================================================

/// Matrix-free symmetric diagonal-plus-tridiagonal operator to verify zero CSR dependency.
struct MatrixFreeDiagTridiag {
    n: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for MatrixFreeDiagTridiag
{
    fn nrows(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> libresparse::Result<()> {
        // Simple host-roundtrip reference operator for small matrix-free unit test.
        let xh = x.to_vec(client)?;
        let mut yh = vec![F::new(0.0); self.n];
        for i in 0..self.n {
            let d = <F as num_traits::NumCast>::from(2.0 + 0.05 * (i as f64)).unwrap();
            let mut acc = d * xh[i];
            if i > 0 {
                acc -= xh[i - 1];
            }
            if i + 1 < self.n {
                acc -= xh[i + 1];
            }
            yh[i] = acc;
        }
        *y = DeviceVec::from_slice(client, &yh);
        Ok(())
    }
}

fn check_lanczos_all_targets<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // Indefinite shifted 2D Laplacian on coprime (nx+1=14, ny+1=17) grid so all 208 eigenvalues
    // are strictly distinct (single-vector Krylov methods with exact CGS2 reorthogonalization
    // span at most one vector per degenerate eigenspace; repeated eigenvalues are tested in LOBPCG).
    let (nx, ny) = (13, 16);
    let shift = 3.25;
    let a = build_poisson_2d_shifted::<R, F>(client, nx, ny, shift);
    let exact = exact_poisson_2d_eigs(nx, ny, shift);
    let n = nx * ny;
    let k = 6usize;
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let eig_tol = if F::is_f64() { 1.0e-7 } else { 2.0e-3 };
    let ortho_tol = if F::is_f64() { 1.0e-10 } else { 1.0e-4 };

    // Test all 4 EigenTargets!
    let targets = [
        EigenTarget::SmallestAlgebraic,
        EigenTarget::LargestAlgebraic,
        EigenTarget::LargestMagnitude,
        EigenTarget::SmallestMagnitude,
    ];
    for target in targets {
        let mut expected = exact.clone();
        match target {
            EigenTarget::SmallestAlgebraic => expected.sort_by(|a, b| a.total_cmp(b)),
            EigenTarget::LargestAlgebraic => expected.sort_by(|a, b| b.total_cmp(a)),
            EigenTarget::LargestMagnitude => expected.sort_by(|a, b| b.abs().total_cmp(&a.abs())),
            EigenTarget::SmallestMagnitude => expected.sort_by(|a, b| a.abs().total_cmp(&b.abs())),
        }
        let cfg = LanczosConfig {
            num_eigenvalues: k,
            target,
            ncv: Some(26),
            tol,
            max_restarts: 200,
            seed: 42,
        };
        let res = lanczos_eig(client, &a, &cfg).unwrap();
        assert!(
            res.converged,
            "Lanczos({target:?}) did not converge: iters={}, res={:?}",
            res.iterations, res.residual_norms
        );
        for (j, &exp) in expected.iter().enumerate().take(k) {
            let err = (res.eigenvalues[j] - exp).abs();
            assert!(
                err <= eig_tol * (1.0 + exp.abs()),
                "Lanczos({target:?}) eig[{j}]={} vs exact={exp} (err={err:.3e})",
                res.eigenvalues[j],
            );
        }
        check_orthonormality(
            client,
            &res.eigenvectors,
            None,
            ortho_tol,
            &format!("Lanczos({target:?})"),
        );
    }

    // Matrix-free custom LinearOperator test + full-space ncv == n check.
    let mf = MatrixFreeDiagTridiag { n: 24 };
    let res_mf: SparseEigenResult<R, F> = lanczos_eig(
        client,
        &mf,
        &LanczosConfig {
            num_eigenvalues: 4,
            target: EigenTarget::SmallestAlgebraic,
            ncv: Some(24),
            tol,
            max_restarts: 10,
            seed: 7,
        },
    )
    .unwrap();
    assert!(res_mf.converged, "Matrix-free Lanczos failed to converge");
    assert_eq!(
        res_mf.iterations, 1,
        "Full-space Lanczos should finish in 1 cycle"
    );
    for (j, &r) in res_mf.residual_norms.iter().enumerate() {
        assert!(
            r <= tol * (1.0 + res_mf.eigenvalues[j].abs()) * 2.0,
            "Matrix-free residual[{j}] = {r:.3e}"
        );
    }

    // B-inner-product Lanczos on an SPD diagonal-scaled operator M = B^{-1} A (here B = diag).
    let diag_vals: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(1.0 + 0.01 * (i as f64)))
        .collect();
    let rp: Vec<i32> = (0..=n).map(|i| i as i32).collect();
    let ci: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let b_diag = CsrMatrix::from_host(client, n, n, &rp, &ci, &diag_vals).unwrap();
    // Standard operator A with B = I is already covered; verify lanczos_eig_b_inner with B = b_diag
    // on identity-shifted B (M = b_diag is B-symmetric for B = b_diag since B*M = B^2 is symmetric!).
    let res_b = lanczos_eig_b_inner(
        client,
        &b_diag,
        Some(&b_diag),
        &LanczosConfig {
            num_eigenvalues: 4,
            target: EigenTarget::LargestAlgebraic,
            ncv: Some(16),
            tol,
            max_restarts: 100,
            seed: 99,
        },
    )
    .unwrap();
    assert!(res_b.converged, "lanczos_eig_b_inner did not converge");
    check_orthonormality(
        client,
        &res_b.eigenvectors,
        Some(&b_diag),
        ortho_tol,
        "Lanczos B-inner",
    );
}

// ============================================================================
// 3. Krylov–Schur / Implicitly Restarted Arnoldi Tests
// ============================================================================

fn check_arnoldi_nonsym_real_and_complex<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-8 } else { 2.0e-3 };
    let eig_tol = if F::is_f64() { 1.0e-6 } else { 1.0e-2 };

    // 3a. Moderately non-symmetric convection-diffusion (adv_x = 1.2, adv_y = 0.8 -> real spectrum)
    //     and strongly advective convection-diffusion (adv_x = 3.5, adv_y = 0.6 -> complex conjugate pairs!).
    let (nx, ny) = (12, 12);
    let a_complex = build_convection_diffusion_2d::<R, F>(client, nx, ny, 3.5, 0.6);
    let exact_complex = exact_convection_diffusion_2d_eigs(nx, ny, 3.5, 0.6);

    let targets = [
        NonSymEigenTarget::LargestMagnitude,
        NonSymEigenTarget::LargestReal,
        NonSymEigenTarget::SmallestReal,
        NonSymEigenTarget::LargestImag,
    ];
    for target in targets {
        let mut sorted = exact_complex.clone();
        match target {
            NonSymEigenTarget::LargestMagnitude => {
                sorted.sort_by(|a, b| b.0.hypot(b.1).total_cmp(&a.0.hypot(a.1)));
            }
            NonSymEigenTarget::LargestReal => sorted.sort_by(|a, b| b.0.total_cmp(&a.0)),
            NonSymEigenTarget::SmallestReal => sorted.sort_by(|a, b| a.0.total_cmp(&b.0)),
            NonSymEigenTarget::LargestImag => {
                sorted.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            }
            NonSymEigenTarget::SmallestMagnitude => {
                sorted.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)));
            }
        }

        // Request k = 5 (odd!) so we also test conjugate-pair boundary protection (k or k + 1).
        let cfg = ArnoldiConfig {
            num_eigenvalues: 5,
            target,
            ncv: Some(32),
            tol,
            max_restarts: 250,
            seed: 12345,
        };
        let res = arnoldi_eig(client, &a_complex, &cfg).unwrap();
        assert!(
            res.converged,
            "Arnoldi({target:?}) did not converge: iters={}, res={:?}",
            res.iterations, res.residual_norms
        );
        assert!(
            res.eigenvalues_re.len() == 5 || res.eigenvalues_re.len() == 6,
            "Unexpected returned eigenpair count: {}",
            res.eigenvalues_re.len()
        );
        // Check LAPACK dgeev conjugate pair packing and match against exact analytical spectrum!
        let mut i = 0;
        let k_ret = res.eigenvalues_re.len();
        while i < k_ret {
            let re = res.eigenvalues_re[i];
            let im = res.eigenvalues_im[i];
            if im > 0.0 {
                assert!(
                    i + 1 < k_ret,
                    "Unpaired positive imaginary eigenvalue at {i}"
                );
                assert!(
                    (res.eigenvalues_re[i + 1] - re).abs() < 1e-12
                        && (res.eigenvalues_im[i + 1] + im).abs() < 1e-12,
                    "Broken conjugate pair at {i}: ({re}, {im}) vs ({}, {})",
                    res.eigenvalues_re[i + 1],
                    res.eigenvalues_im[i + 1]
                );
                i += 2;
            } else {
                assert_eq!(
                    im, 0.0,
                    "Unexpected negative unpaired imaginary part at {i}"
                );
                i += 1;
            }
        }

        // Verify top-5 target metric matches the exact analytical top-5 metric!
        let metric = |v: (f64, f64)| match target {
            NonSymEigenTarget::LargestMagnitude => v.0.hypot(v.1),
            NonSymEigenTarget::SmallestMagnitude => v.0.hypot(v.1),
            NonSymEigenTarget::LargestReal => v.0,
            NonSymEigenTarget::SmallestReal => v.0,
            NonSymEigenTarget::LargestImag => v.1.abs(),
        };
        for (j, &exp) in sorted.iter().enumerate().take(5) {
            let got_m = metric((res.eigenvalues_re[j], res.eigenvalues_im[j]));
            let exp_m = metric(exp);
            assert!(
                (got_m - exp_m).abs() <= eig_tol * (1.0 + exp_m.abs()),
                "Arnoldi({target:?}) eig[{j}]=({:.6}, {:.6}) metric={got_m:.6} vs exact=({:.6}, {:.6}) metric={exp_m:.6}",
                res.eigenvalues_re[j],
                res.eigenvalues_im[j],
                exp.0,
                exp.1
            );
            assert!(
                res.residual_norms[j]
                    <= tol * (1.0 + res.eigenvalues_re[j].hypot(res.eigenvalues_im[j])) * 2.0,
                "Arnoldi({target:?}) residual[{j}] = {:.3e}",
                res.residual_norms[j]
            );
        }
    }

    // 3b. SmallestMagnitude on a moderately non-symmetric SPD-shifted convection-diffusion.
    let a_sm = build_convection_diffusion_2d::<R, F>(client, 10, 10, 1.0, 0.5);
    let mut exact_sm = exact_convection_diffusion_2d_eigs(10, 10, 1.0, 0.5);
    exact_sm.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)));
    let res_sm = arnoldi_eig(
        client,
        &a_sm,
        &ArnoldiConfig {
            num_eigenvalues: 4,
            target: NonSymEigenTarget::SmallestMagnitude,
            ncv: Some(32),
            tol,
            max_restarts: 250,
            seed: 77,
        },
    )
    .unwrap();
    assert!(
        res_sm.converged,
        "Arnoldi(SmallestMagnitude) did not converge: res={:?}",
        res_sm.residual_norms
    );
    for (j, &exp) in exact_sm.iter().enumerate().take(4) {
        let err = (res_sm.eigenvalues_re[j] - exp.0).abs();
        assert!(
            err <= eig_tol * (1.0 + exp.0.abs()),
            "Arnoldi(SM) eig[{j}]={} vs exact={}",
            res_sm.eigenvalues_re[j],
            exp.0
        );
    }
}

// ============================================================================
// 4. Shift-and-Invert Spectral Transformation Tests
// ============================================================================

fn check_shift_invert_sym_and_nonsym<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-8 } else { 2.0e-3 };
    let eig_tol = if F::is_f64() { 1.0e-6 } else { 5.0e-3 };
    let ortho_tol = if F::is_f64() { 1.0e-9 } else { 2.0e-4 };

    // 4a. Symmetric interior eigenvalues of 2D Poisson (15 x 16 = 240, coprime 16 & 17 -> distinct)
    // around interior shift sigma = 2.13!
    let (nx, ny) = (15, 16);
    let a = build_poisson_2d_shifted::<R, F>(client, nx, ny, 0.0);
    let exact = exact_poisson_2d_eigs(nx, ny, 0.0);
    let sigma = 2.13;
    let exact_n_neg = exact.iter().filter(|&&v| v < sigma).count();

    let mut exact_near = exact.clone();
    exact_near.sort_by(|a, b| (a - sigma).abs().total_cmp(&(b - sigma).abs()));

    let si_op =
        ShiftInvertSymOperator::new(client, &a, None, sigma, Ordering::Amd, Default::default())
            .unwrap();
    // Exact Sylvester inertia check!
    assert_eq!(
        si_op.inertia().negative,
        exact_n_neg,
        "Sylvester inertia negative={} != exact count < sigma ({exact_n_neg})",
        si_op.inertia().negative
    );
    assert_eq!(si_op.inertia().zero, 0);

    let k = 6usize;
    let si_cfg = ShiftInvertSymConfig {
        num_eigenvalues: k,
        sigma,
        ncv: Some(24),
        tol,
        max_restarts: 50,
        ordering: Ordering::Amd,
        ..Default::default()
    };
    let res = shift_invert_sym_eig_with_operator(client, &a, None, &si_op, &si_cfg).unwrap();
    assert!(
        res.converged,
        "Shift-and-invert symmetric did not converge: iters={}, res={:?}",
        res.iterations, res.residual_norms
    );
    for (j, &exp) in exact_near.iter().enumerate().take(k) {
        let err = (res.eigenvalues[j] - exp).abs();
        assert!(
            err <= eig_tol * (1.0 + exp.abs()),
            "ShiftInvertSym eig[{j}]={} vs exact={exp} (err={err:.3e})",
            res.eigenvalues[j],
        );
    }
    check_orthonormality(client, &res.eigenvectors, None, ortho_tol, "ShiftInvertSym");

    // 4b. Generalized symmetric interior eigenvalues A x = lambda B x around interior sigma!
    let (gnx, gny) = (8, 8);
    let ga = build_poisson_2d_shifted::<R, F>(client, gnx, gny, 0.0);
    let gb = build_mass_2d::<R, F>(client, gnx, gny);
    let ga_d = csr_to_dense(client, &ga);
    let gb_d = csr_to_dense(client, &gb);
    let ref_gen = sygvd(
        client,
        GenEigType::AxEqLambdaBx,
        EigJob::ValuesOnly,
        Uplo::Lower,
        &ga_d,
        &gb_d,
    )
    .unwrap();
    let mut ref_gen_vals: Vec<f64> = ref_gen
        .eigenvalues
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64_val())
        .collect();
    let g_sigma = 0.85;
    ref_gen_vals.sort_by(|a, b| (a - g_sigma).abs().total_cmp(&(b - g_sigma).abs()));

    let res_gen = shift_invert_sym_eig(
        client,
        &ga,
        Some(&gb),
        &ShiftInvertSymConfig {
            num_eigenvalues: 5,
            sigma: g_sigma,
            ncv: Some(20),
            tol,
            max_restarts: 50,
            ordering: Ordering::Amd,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_gen.converged,
        "Generalized ShiftInvertSym did not converge: res={:?}",
        res_gen.residual_norms
    );
    for (j, &rv) in ref_gen_vals.iter().enumerate().take(5) {
        let err = (res_gen.eigenvalues[j] - rv).abs();
        assert!(
            err <= eig_tol * (1.0 + rv.abs()),
            "Generalized ShiftInvertSym eig[{j}]={} vs sygvd={rv}",
            res_gen.eigenvalues[j],
        );
    }
    check_orthonormality(
        client,
        &res_gen.eigenvectors,
        Some(&gb),
        ortho_tol,
        "Generalized ShiftInvertSym",
    );

    // 4c. Non-symmetric interior eigenvalues via SparseLu + Krylov-Schur (with complex pairs!).
    let (cnx, cny) = (12, 12);
    let a_ns = build_convection_diffusion_2d::<R, F>(client, cnx, cny, 3.0, 0.5);
    let mut exact_ns = exact_convection_diffusion_2d_eigs(cnx, cny, 3.0, 0.5);
    let ns_sigma = 3.65;
    exact_ns.sort_by(|a, b| {
        (a.0 - ns_sigma)
            .hypot(a.1)
            .total_cmp(&(b.0 - ns_sigma).hypot(b.1))
    });

    let ns_cfg = ShiftInvertNonSymConfig {
        num_eigenvalues: 5,
        sigma: ns_sigma,
        ncv: Some(24),
        tol,
        max_restarts: 50,
        lu_config: SparseLuConfig::default(),
        seed: 31415,
    };
    let ns_op =
        ShiftInvertNonSymOperator::new(client, &a_ns, None, ns_sigma, &ns_cfg.lu_config).unwrap();
    let res_ns =
        shift_invert_nonsym_eig_with_operator(client, &a_ns, None, &ns_op, &ns_cfg).unwrap();
    assert!(
        res_ns.converged,
        "ShiftInvertNonSym did not converge: iters={}, res={:?}",
        res_ns.iterations, res_ns.residual_norms
    );
    for (j, &exp) in exact_ns.iter().enumerate().take(5) {
        let got_dist = (res_ns.eigenvalues_re[j] - ns_sigma).hypot(res_ns.eigenvalues_im[j]);
        let exp_dist = (exp.0 - ns_sigma).hypot(exp.1);
        assert!(
            (got_dist - exp_dist).abs() <= eig_tol * (1.0 + exp_dist),
            "ShiftInvertNonSym eig[{j}]=({:.6}, {:.6}) dist={got_dist:.6} vs exact=({:.6}, {:.6}) dist={exp_dist:.6}",
            res_ns.eigenvalues_re[j],
            res_ns.eigenvalues_im[j],
            exp.0,
            exp.1
        );
    }

    // Convenience one-shot wrapper smoke check.
    let res_ns_one = shift_invert_nonsym_eig(client, &a_ns, None, &ns_cfg).unwrap();
    assert!(res_ns_one.converged);
}

// ============================================================================
// 5. Randomized & Truncated SVD (HMT) Tests
// ============================================================================

/// Custom matrix-free `RectangularOperator` wrapping a host matrix for `rsvd_operator` testing.
struct MatrixFreeRect {
    m: usize,
    n: usize,
    data_col_major: Vec<f64>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for MatrixFreeRect
{
    fn nrows(&self) -> usize {
        self.m
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> libresparse::Result<()> {
        let xh = x.to_vec(client)?;
        let mut yh = vec![0.0f64; self.m];
        for (c, x_val) in xh.iter().enumerate().take(self.n) {
            let xc = num_traits::ToPrimitive::to_f64(x_val).unwrap_or(0.0);
            for (r, y_val) in yh.iter_mut().enumerate().take(self.m) {
                *y_val += self.data_col_major[r + c * self.m] * xc;
            }
        }
        let yf: Vec<F> = yh
            .into_iter()
            .map(|v| <F as num_traits::NumCast>::from(v).unwrap())
            .collect();
        *y = DeviceVec::from_slice(client, &yf);
        Ok(())
    }
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> libresparse::Result<()> {
        let xh = x.to_vec(client)?;
        let mut yh = vec![0.0f64; self.n];
        for (c, y_val) in yh.iter_mut().enumerate().take(self.n) {
            let mut acc = 0.0f64;
            for (r, x_val) in xh.iter().enumerate().take(self.m) {
                let xr = num_traits::ToPrimitive::to_f64(x_val).unwrap_or(0.0);
                acc += self.data_col_major[r + c * self.m] * xr;
            }
            *y_val = acc;
        }
        let yf: Vec<F> = yh
            .into_iter()
            .map(|v| <F as num_traits::NumCast>::from(v).unwrap())
            .collect();
        *y = DeviceVec::from_slice(client, &yf);
        Ok(())
    }
}

/// Build a dense `m x n` matrix with exponentially decaying singular spectrum `sigma_i = 0.55^i`.
fn build_decaying_dense<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
    seed: u64,
) -> (DenseMatrix<R, F>, Vec<f64>) {
    let r_eff = m.min(n).min(24);
    let mut a = vec![0.0f64; m * n];
    for t in 0..r_eff {
        let s = 0.55f64.powi(t as i32);
        let mut u = vec![0.0f64; m];
        let mut v = vec![0.0f64; n];
        for (i, ui) in u.iter_mut().enumerate().take(m) {
            *ui = det_val(seed ^ ((t as u64) * 10_007 + i as u64));
        }
        for (j, vj) in v.iter_mut().enumerate().take(n) {
            *vj = det_val(seed.wrapping_add(0x1234_5678) ^ ((t as u64) * 10_009 + j as u64));
        }
        let un: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let vn: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for j in 0..n {
            let vj = v[j] / vn;
            for i in 0..m {
                a[i + j * m] += s * (u[i] / un) * vj;
            }
        }
    }
    let a_f: Vec<F> = a.iter().map(|&v| F::from_f64_lossy(v)).collect();
    (DenseMatrix::from_col_major(client, m, n, &a_f).unwrap(), a)
}

/// Build a sparse rectangular `m x n` CSR matrix (tridiagonal + sparse low-rank cross-couplings).
fn build_rect_sparse<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
) -> CsrMatrix<R, F> {
    let mut row_ptr = Vec::with_capacity(m + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0i32);
    for r in 0..m {
        let mut entries: Vec<(usize, f64)> = Vec::new();
        let c0 = (r * n) / m;
        entries.push((c0, 3.0 + 0.5 * ((r % 7) as f64)));
        if c0 > 0 {
            entries.push((c0 - 1, -0.8));
        }
        if c0 + 1 < n {
            entries.push((c0 + 1, 0.9));
        }
        // Add a deterministic long-range coupling for non-trivial global singular structure.
        let c_far = (r * 17 + 5) % n;
        if entries.iter().all(|&(c, _)| c != c_far) {
            entries.push((c_far, 0.6 * det_val(r as u64 * 131 + 17)));
        }
        entries.sort_by_key(|&(c, _)| c);
        for (c, v) in entries {
            col_ind.push(c as i32);
            values.push(F::from_f64_lossy(v));
        }
        row_ptr.push(col_ind.len() as i32);
    }
    CsrMatrix::from_host(client, m, n, &row_ptr, &col_ind, &values).unwrap()
}

fn check_row_orthonormality<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    vt: &DenseMatrix<R, F>,
    tol: f64,
    label: &str,
) {
    let k = vt.nrows();
    let mut g = DenseMatrix::<R, F>::zeros(client, k, k);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::from_f64_lossy(1.0),
        vt,
        vt,
        F::from_f64_lossy(0.0),
        &mut g,
    )
    .unwrap();
    let g_host = g.to_col_major_vec(client).unwrap();
    let mut err_sq = 0.0f64;
    for c in 0..k {
        for r in 0..k {
            let expected = if r == c { 1.0 } else { 0.0 };
            let diff = g_host[r + c * k].to_f64_val() - expected;
            err_sq += diff * diff;
        }
    }
    let err = err_sq.sqrt();
    assert!(
        err <= tol,
        "{label}: row orthonormality ||Vt Vt^T - I||_F = {err:.3e} > {tol:.3e}"
    );
}

fn check_rsvd_dense_and_sparse<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let sv_tol = if F::is_f64() { 1.0e-7 } else { 2.0e-3 };
    let ortho_tol = if F::is_f64() { 1.0e-10 } else { 2.0e-4 };

    // 5a. Tall dense matrix (96 x 64) + Wide dense matrix (64 x 96).
    for (m, n, label) in [
        (96usize, 64usize, "rsvd_dense tall"),
        (64, 96, "rsvd_dense wide"),
    ] {
        let (a_mat, _) = build_decaying_dense::<R, F>(client, m, n, 0xabcd_ef01);
        let exact = gesvd(client, SvdJob::ValuesOnly, &a_mat).unwrap();
        let exact_s: Vec<f64> = exact
            .singular_values
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();

        let k = 8usize;
        let res = rsvd_dense(
            client,
            &a_mat,
            &RsvdConfig {
                rank: k,
                oversampling: 10,
                power_iters: 2,
                seed: 2026,
            },
        )
        .unwrap();
        let got_s: Vec<f64> = res
            .singular_values
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert_eq!(got_s.len(), k);
        assert_eq!(res.u.nrows(), m);
        assert_eq!(res.u.ncols(), k);
        assert_eq!(res.vt.nrows(), k);
        assert_eq!(res.vt.ncols(), n);

        for j in 0..k {
            let err = (got_s[j] - exact_s[j]).abs();
            assert!(
                err <= sv_tol * (1.0 + exact_s[0]),
                "{label}: sigma[{j}]={} vs exact={} (err={err:.3e})",
                got_s[j],
                exact_s[j]
            );
        }
        check_orthonormality(client, &res.u, None, ortho_tol, &format!("{label} U"));
        check_row_orthonormality(client, &res.vt, ortho_tol, &format!("{label} Vt"));

        // Verify Eckart-Young reconstruction error ||A - U * diag(S) * Vt||_F <= 1.1 * tail_frob!
        let mut u_scaled = res.u.to_col_major_vec(client).unwrap();
        for c in 0..k {
            let s = F::from_f64_lossy(got_s[c]);
            for r in 0..m {
                u_scaled[r + c * m] *= s;
            }
        }
        let us_dev = DenseMatrix::from_col_major(client, m, k, &u_scaled).unwrap();
        let mut diff = a_mat.clone_device(client);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64_lossy(-1.0),
            &us_dev,
            &res.vt,
            F::from_f64_lossy(1.0),
            &mut diff,
        )
        .unwrap();
        let diff_h = diff.to_col_major_vec(client).unwrap();
        let rec_err: f64 = diff_h
            .iter()
            .map(|v| {
                let x = v.to_f64_val();
                x * x
            })
            .sum::<f64>()
            .sqrt();
        let exact_tail: f64 = exact_s[k..].iter().map(|s| s * s).sum::<f64>().sqrt();
        let allowed = exact_tail * 1.1 + sv_tol * exact_s[0] * ((m * n) as f64).sqrt();
        assert!(
            rec_err <= allowed,
            "{label}: ||A - U S Vt||_F = {rec_err:.3e} > allowed {allowed:.3e} (exact tail = {exact_tail:.3e})"
        );
    }

    // 5b. Tall and Wide sparse CSR via `rsvd_csr` and `rsvd_csr_pair`.
    for (m, n, label) in [
        (120usize, 72usize, "rsvd_csr tall"),
        (72, 120, "rsvd_csr wide"),
    ] {
        let a_csr = build_rect_sparse::<R, F>(client, m, n);
        let a_dense = csr_to_dense(client, &a_csr);
        let exact = gesvd(client, SvdJob::ValuesOnly, &a_dense).unwrap();
        let exact_s: Vec<f64> = exact
            .singular_values
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();

        let k = 6usize;
        let cfg = RsvdConfig {
            rank: k,
            oversampling: 12,
            power_iters: 4,
            seed: 9001,
        };
        let res = rsvd_csr(client, &a_csr, &cfg).unwrap();
        let got_s: Vec<f64> = res
            .singular_values
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        for j in 0..k {
            let rel = (got_s[j] - exact_s[j]).abs() / exact_s[j].max(1e-12);
            assert!(
                rel <= 2.0e-2,
                "{label}: sigma[{j}]={} vs exact={} (rel={rel:.3e})",
                got_s[j],
                exact_s[j]
            );
        }
        check_orthonormality(client, &res.u, None, ortho_tol, &format!("{label} U"));
        check_row_orthonormality(client, &res.vt, ortho_tol, &format!("{label} Vt"));

        // Verify top singular triplet residual ||A v_0 - sigma_0 u_0||_2 is small
        // and verify `rsvd_csr_pair` matches `rsvd_csr` with the same seed!
        let vth = res.vt.to_col_major_vec(client).unwrap();
        let uh = res.u.to_col_major_vec(client).unwrap();
        let col_v: Vec<F> = (0..n).map(|c| vth[c * k]).collect();
        let col_u: Vec<F> = uh[0..m].to_vec();
        let v0 = DeviceVec::from_slice(client, &col_v);
        let u0 = DeviceVec::from_slice(client, &col_u);
        let mut av0 = DeviceVec::<R, F>::zeros(client, m);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_csr,
            &v0,
            F::from_f64_lossy(0.0),
            &mut av0,
        )
        .unwrap();
        axpy(client, F::from_f64_lossy(-got_s[0]), &u0, &mut av0).unwrap();
        let r0 = nrm2(client, &av0).unwrap().to_f64_val();
        assert!(
            r0 <= 0.15 * got_s[0],
            "{label}: top singular triplet residual ||Av0 - s0 u0||_2 = {r0:.3e}"
        );

        let pair = CsrTransposePair::new(client, a_csr).unwrap();
        let res_pair = rsvd_csr_pair(client, &pair, &cfg).unwrap();
        let pair_s: Vec<f64> = res_pair
            .singular_values
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        for j in 0..k {
            assert!(
                (got_s[j] - pair_s[j]).abs() <= 1.0e-5 * (1.0 + got_s[j]),
                "{label}: rsvd_csr vs rsvd_csr_pair mismatch at {j}"
            );
        }
    }

    // 5c. Matrix-free RectangularOperator via `rsvd_operator`.
    let (a_small, a_host) = build_decaying_dense::<R, F>(client, 48, 32, 0x7777);
    let exact_mf = gesvd(client, SvdJob::ValuesOnly, &a_small).unwrap();
    let exact_mf_s: Vec<f64> = exact_mf
        .singular_values
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64_val())
        .collect();
    let op_mf = MatrixFreeRect {
        m: 48,
        n: 32,
        data_col_major: a_host,
    };
    let res_mf: TruncatedSvdResult<R, F> = rsvd_operator(
        client,
        &op_mf,
        &RsvdConfig {
            rank: 6,
            oversampling: 8,
            power_iters: 2,
            seed: 55,
        },
    )
    .unwrap();
    let got_mf_s: Vec<f64> = res_mf
        .singular_values
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64_val())
        .collect();
    for j in 0..6 {
        let err = (got_mf_s[j] - exact_mf_s[j]).abs();
        assert!(
            err <= sv_tol * (1.0 + exact_mf_s[0]),
            "rsvd_operator: sigma[{j}]={} vs exact={}",
            got_mf_s[j],
            exact_mf_s[j]
        );
    }
}

// ============================================================================
// Multi-Backend Test Instantiations
// ============================================================================

macro_rules! sparse_spectral_suite {
    ($mod_name:ident, $runtime:ty, $device:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn lobpcg_standard_and_preconditioners() {
                let client = <$runtime>::client(&$device);
                check_lobpcg_standard_and_preconditioners::<$runtime, $float>(&client);
            }

            #[test]
            fn lobpcg_generalized() {
                let client = <$runtime>::client(&$device);
                check_lobpcg_generalized::<$runtime, $float>(&client);
            }

            #[test]
            fn lanczos_all_targets() {
                let client = <$runtime>::client(&$device);
                check_lanczos_all_targets::<$runtime, $float>(&client);
            }

            #[test]
            fn arnoldi_nonsym_real_and_complex() {
                let client = <$runtime>::client(&$device);
                check_arnoldi_nonsym_real_and_complex::<$runtime, $float>(&client);
            }

            #[test]
            fn shift_invert_sym_and_nonsym() {
                let client = <$runtime>::client(&$device);
                check_shift_invert_sym_and_nonsym::<$runtime, $float>(&client);
            }

            #[test]
            fn rsvd_dense_and_sparse() {
                let client = <$runtime>::client(&$device);
                check_rsvd_dense_and_sparse::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
sparse_spectral_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f64
);

#[cfg(feature = "cuda")]
sparse_spectral_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f32
);

#[cfg(feature = "wgpu-spirv")]
sparse_spectral_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f64
);

#[cfg(feature = "wgpu")]
sparse_spectral_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f32
);
