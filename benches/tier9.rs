//! Tier 9 scaled GPU benchmark suite for `libresparse` matching
//! `benches/tier9_cuda_baseline.cpp` on identical workloads:
//! 1. Preconditioned Block Eigensolver (`LOBPCG`):
//!    - 2D Poisson `256²` (`n = 65,536`, `k = 8`, SA): `AmgPreconditioner` vs `JacobiPreconditioner`
//!    - 2D Poisson `512²` (`n = 262,144`, `k = 8`, SA): `AmgPreconditioner`
//!    - 3D Poisson `48³` (`n = 110,592`, `k = 8`, SA): `AmgPreconditioner`
//!    - Generalized FEM ($Ax = \lambda Bx$, 2D `256²`, `k = 8`, SA): `AmgPreconditioner`
//! 2. Thick-Restart Lanczos (`lanczos_eig`):
//!    - 2D Poisson `256²` (`n = 65,536`, `k = 10`, `ncv = 40`): LA & SA
//!    - 2D Poisson `512²` (`n = 262,144`, `k = 10`, `ncv = 40`): LA
//!    - 3D Poisson `48³` (`n = 110,592`, `k = 10`, `ncv = 40`): LA & SA
//! 3. Krylov–Schur / Implicitly Restarted Arnoldi (`arnoldi_eig`):
//!    - 2D Convection–Diffusion `128²` (`n = 16,384`, `k = 8`, `ncv = 36`): LM & LR
//!    - 2D Convection–Diffusion `256²` (`n = 65,536`, `k = 8`, `ncv = 36`): LM
//! 4. Shift-and-Invert Spectral Transformation:
//!    - Symmetric Interior (`ShiftInvertSymOperator` via `SparseLdlt` AMD, `sigma = 0.5`, `k = 8`):
//!      2D `128²`, 2D `256²`, 3D `24³`
//!    - Non-Symmetric Interior (`ShiftInvertNonSymOperator` via `SparseLu` AMD, `sigma = 0.5`, `k = 8`):
//!      2D Convection–Diffusion `128²`
//! 5. Randomized & Truncated SVD (Halko–Martinsson–Tropp):
//!    - Sparse `rsvd_csr_pair`: `100,000 × 40,000` (`16 nnz/row`, `nnz = 1.6M`), `k = 16, 32` (`p = 10, q = 2`)
//!    - Dense `rsvd_dense`: `4096 × 2048`, `k = 16, 32` (`p = 10, q = 2`)
//!
//! Run with:
//! - `cargo bench --bench tier9 --features cuda`
//! - `cargo bench --bench tier9 --features wgpu-spirv`
//! - `cargo bench --bench tier9 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AmgConfig, AmgPreconditioner, ArnoldiConfig, CsrMatrix, CsrTransposePair, DenseMatrix,
    EigenTarget, JacobiPreconditioner, LanczosConfig, LobpcgConfig, NonSymEigenTarget, Ordering,
    RsvdConfig, ShiftInvertNonSymConfig, ShiftInvertNonSymOperator, ShiftInvertSymConfig,
    ShiftInvertSymOperator, SparseLuConfig, arnoldi_eig, lanczos_eig, lobpcg_solve,
    lobpcg_solve_generalized, rsvd_csr_pair, rsvd_dense, shift_invert_nonsym_eig_with_operator,
    shift_invert_sym_eig_with_operator,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn is_f64() -> bool;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn is_f64() -> bool {
        false
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn is_f64() -> bool {
        true
    }
}

fn median_secs(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn sync_device<R: Runtime>(client: &ComputeClient<R>) {
    cubecl::future::block_on(client.sync()).expect("device sync failed");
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

fn build_poisson_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.0));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_mass_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(0.1));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(0.1));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(1.0));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(0.1));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(0.1));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_poisson_3d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = (z * g + y) * g + x;
                if z > 0 {
                    ci.push((u - g * g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                ci.push(u as i32);
                vals.push(F::from_f64_lossy(6.0));
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if z + 1 < g {
                    ci.push((u + g * g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    beta_x: f64,
    beta_y: f64,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(-1.0 - beta_y));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 - beta_x));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.0));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 + beta_x));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0 + beta_y));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

/// Deterministic sparse rectangular matrix `m × n` with `nnz_per_row` sorted entries per row
/// and a decaying low-rank spectral structure so power iteration captures strong singular values.
fn build_sparse_rsvd_matrix<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
    nnz_per_row: usize,
) -> CsrMatrix<R, F> {
    let mut rp = Vec::with_capacity(m + 1);
    let mut ci = Vec::with_capacity(m * nnz_per_row);
    let mut vals = Vec::with_capacity(m * nnz_per_row);
    rp.push(0i32);
    let mut row_cols = Vec::with_capacity(nnz_per_row);
    for i in 0..m {
        row_cols.clear();
        let mut s = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(17);
        while row_cols.len() < nnz_per_row {
            s = splitmix64(s);
            let c = (s as usize) % n;
            if !row_cols.contains(&c) {
                row_cols.push(c);
            }
        }
        row_cols.sort_unstable();
        let phase_i = (i as f64) * 0.0013;
        for (idx, &c) in row_cols.iter().enumerate() {
            // Smooth low-rank sinusoidal component + sparse perturbation
            let phase_c = (c as f64) * 0.0029;
            let low_rank = (phase_i).sin() * (phase_c).cos()
                + 0.6 * (2.0 * phase_i).cos() * (2.0 * phase_c).sin()
                + 0.35 * (3.0 * phase_i).sin() * (3.0 * phase_c).sin()
                + 0.2 * (5.0 * phase_i).cos() * (5.0 * phase_c).cos();
            let noise = 0.05 * det_val(((i * nnz_per_row + idx) as u64).wrapping_add(101));
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(low_rank + noise));
        }
        rp.push(ci.len() as i32);
    }
    CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap()
}

/// Deterministic dense matrix `m × n` with planted rank-40 decaying singular spectrum.
fn build_dense_rsvd_matrix<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
) -> DenseMatrix<R, F> {
    let mut data = vec![F::from_f64_lossy(0.0); m * n];
    // Fast deterministic low-rank + noise generation (rank 12 outer sum + small perturbation)
    let r = 12usize;
    let mut u_fac = vec![0.0f64; m * r];
    let mut v_fac = vec![0.0f64; n * r];
    for p in 0..r {
        let sigma = 20.0 * (0.75f64).powi(p as i32);
        let scale = sigma / ((m * n) as f64).powf(0.25);
        for i in 0..m {
            u_fac[i + p * m] = scale * det_val(((p * m + i) as u64).wrapping_add(1));
        }
        for j in 0..n {
            v_fac[j + p * n] = det_val(((p * n + j) as u64).wrapping_add(500_000));
        }
    }
    for j in 0..n {
        let col_off = j * m;
        for i in 0..m {
            let mut acc = 0.0f64;
            for p in 0..r {
                acc += u_fac[i + p * m] * v_fac[j + p * n];
            }
            acc += 1.0e-3 * det_val(((col_off + i) as u64).wrapping_add(9_000_001));
            data[col_off + i] = F::from_f64_lossy(acc);
        }
    }
    DenseMatrix::from_col_major(client, m, n, &data).unwrap()
}

fn bench_lobpcg_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== Tier 9.1: LOBPCG Preconditioned Block Eigensolver [{backend} / {}] ===",
        F::NAME
    );
    let tol = if F::is_f64() { 1.0e-7 } else { 1.0e-3 };
    let k = 8usize;

    // 1. 2D Poisson 256^2: AMG vs Jacobi
    {
        let g = 256usize;
        let n = g * g;
        let a = build_poisson_2d::<R, F>(client, g);
        sync_device(client);

        // Warm up JIT kernels before timing AMG setup.
        let _ = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let t0 = Instant::now();
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let cfg = LobpcgConfig {
            num_eigenvalues: k,
            block_size: Some(k + 2),
            target: EigenTarget::SmallestAlgebraic,
            tol,
            max_iter: 150,
            seed: 42,
            locking: true,
        };
        let _ = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
        sync_device(client);

        let mut samples = Vec::with_capacity(3);
        let mut iters = 0usize;
        let mut lam0 = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
            sync_device(client);
            assert!(res.converged, "LOBPCG AMG 2D 256^2 did not converge");
            iters = res.iterations;
            lam0 = res.eigenvalues[0];
            samples.push(t.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(samples) * 1e3;
        println!(
            "  LOBPCG+AMG    2D 256^2 (n={n:<6}, k={k}): setup={setup_ms:6.2} ms | solve={solve_ms:7.2} ms ({iters:3} iters, lam0={lam0:.6e})"
        );

        // Jacobi comparison (capped at 150 iters to show preconditioning speedup)
        let jac = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let cfg_jac = LobpcgConfig {
            num_eigenvalues: k,
            block_size: Some(k + 2),
            target: EigenTarget::SmallestAlgebraic,
            tol,
            max_iter: 300,
            seed: 42,
            locking: true,
        };
        let _ = lobpcg_solve(client, &a, &jac, &cfg_jac, None, None).unwrap();
        sync_device(client);
        let t = Instant::now();
        let res_j = lobpcg_solve(client, &a, &jac, &cfg_jac, None, None).unwrap();
        sync_device(client);
        let jac_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "  LOBPCG+Jacobi 2D 256^2 (n={n:<6}, k={k}): solve={jac_ms:7.2} ms ({:3} iters, conv={}, lam0={:.6e})",
            res_j.iterations, res_j.converged, res_j.eigenvalues[0]
        );

        // Generalized FEM (A x = lam B x) on 2D 256^2 with AMG
        let b = build_mass_2d::<R, F>(client, g);
        let _ = lobpcg_solve_generalized(client, &a, Some(&b), &amg, &cfg, None, None).unwrap();
        sync_device(client);
        let mut gsamples = Vec::with_capacity(3);
        let mut giters = 0usize;
        let mut glam0 = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res =
                lobpcg_solve_generalized(client, &a, Some(&b), &amg, &cfg, None, None).unwrap();
            sync_device(client);
            assert!(res.converged, "LOBPCG Gen+AMG 2D 256^2 did not converge");
            giters = res.iterations;
            glam0 = res.eigenvalues[0];
            gsamples.push(t.elapsed().as_secs_f64());
        }
        let gsolve_ms = median_secs(gsamples) * 1e3;
        println!(
            "  LOBPCG-Gen+AMG 2D 256^2 (n={n:<6}, k={k}): solve={gsolve_ms:7.2} ms ({giters:3} iters, lam0={glam0:.6e})"
        );
    }

    // 2. 2D Poisson 512^2 with AMG
    {
        let g = 512usize;
        let n = g * g;
        let a = build_poisson_2d::<R, F>(client, g);
        let _ = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let t0 = Instant::now();
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let cfg = LobpcgConfig {
            num_eigenvalues: k,
            block_size: Some(k + 2),
            target: EigenTarget::SmallestAlgebraic,
            tol,
            max_iter: 150,
            seed: 42,
            locking: true,
        };
        let _ = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
        sync_device(client);

        let mut samples = Vec::with_capacity(3);
        let mut iters = 0usize;
        let mut lam0 = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
            sync_device(client);
            assert!(res.converged, "LOBPCG AMG 2D 512^2 did not converge");
            iters = res.iterations;
            lam0 = res.eigenvalues[0];
            samples.push(t.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(samples) * 1e3;
        println!(
            "  LOBPCG+AMG    2D 512^2 (n={n:<6}, k={k}): setup={setup_ms:6.2} ms | solve={solve_ms:7.2} ms ({iters:3} iters, lam0={lam0:.6e})"
        );
    }

    // 3. 3D Poisson 48^3 with AMG
    {
        let g = 48usize;
        let n = g * g * g;
        let a = build_poisson_3d::<R, F>(client, g);
        let _ = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let t0 = Instant::now();
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let cfg = LobpcgConfig {
            num_eigenvalues: k,
            block_size: Some(k + 2),
            target: EigenTarget::SmallestAlgebraic,
            tol,
            max_iter: 150,
            seed: 42,
            locking: true,
        };
        let _ = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
        sync_device(client);

        let mut samples = Vec::with_capacity(3);
        let mut iters = 0usize;
        let mut lam0 = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = lobpcg_solve(client, &a, &amg, &cfg, None, None).unwrap();
            sync_device(client);
            assert!(res.converged, "LOBPCG AMG 3D 48^3 did not converge");
            iters = res.iterations;
            lam0 = res.eigenvalues[0];
            samples.push(t.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(samples) * 1e3;
        println!(
            "  LOBPCG+AMG    3D 48^3  (n={n:<6}, k={k}): setup={setup_ms:6.2} ms | solve={solve_ms:7.2} ms ({iters:3} iters, lam0={lam0:.6e})"
        );
    }
    client.memory_cleanup();
}

fn bench_lanczos_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== Tier 9.2: Thick-Restart Lanczos [{backend} / {}] ===",
        F::NAME
    );
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let k = 8usize;
    let ncv = 48usize;

    // 2D 256^2 (LA & SA)
    {
        let g = 256usize;
        let n = g * g;
        let a = build_poisson_2d::<R, F>(client, g);
        for (tname, target) in [
            ("LA", EigenTarget::LargestAlgebraic),
            ("SA", EigenTarget::SmallestAlgebraic),
        ] {
            let cfg = LanczosConfig {
                num_eigenvalues: k,
                target,
                ncv: Some(ncv),
                tol,
                max_restarts: 250,
                seed: 7,
            };
            let _ = lanczos_eig(client, &a, &cfg).unwrap();
            sync_device(client);
            let mut samples = Vec::with_capacity(3);
            let mut restarts = 0usize;
            let mut mv = 0usize;
            let mut lam0 = 0.0f64;
            let mut conv = false;
            for _ in 0..3 {
                sync_device(client);
                let t = Instant::now();
                let res = lanczos_eig(client, &a, &cfg).unwrap();
                sync_device(client);
                restarts = res.iterations;
                mv = res.matvecs;
                lam0 = res.eigenvalues[0];
                conv = res.converged;
                samples.push(t.elapsed().as_secs_f64());
            }
            let ms = median_secs(samples) * 1e3;
            println!(
                "  Lanczos({tname}) 2D 256^2 (n={n:<6}, k={k}, m={ncv}): {ms:7.2} ms ({restarts:3} restarts, {mv:4} mv, conv={conv}, lam0={lam0:.6})"
            );
        }
    }

    // 2D 512^2 (LA)
    {
        let g = 512usize;
        let n = g * g;
        let a = build_poisson_2d::<R, F>(client, g);
        let cfg = LanczosConfig {
            num_eigenvalues: k,
            target: EigenTarget::LargestAlgebraic,
            ncv: Some(ncv),
            tol,
            max_restarts: 250,
            seed: 7,
        };
        let _ = lanczos_eig(client, &a, &cfg).unwrap();
        sync_device(client);
        let mut samples = Vec::with_capacity(3);
        let mut restarts = 0usize;
        let mut mv = 0usize;
        let mut lam0 = 0.0f64;
        let mut conv = false;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = lanczos_eig(client, &a, &cfg).unwrap();
            sync_device(client);
            restarts = res.iterations;
            mv = res.matvecs;
            lam0 = res.eigenvalues[0];
            conv = res.converged;
            samples.push(t.elapsed().as_secs_f64());
        }
        let ms = median_secs(samples) * 1e3;
        println!(
            "  Lanczos(LA) 2D 512^2 (n={n:<6}, k={k}, m={ncv}): {ms:7.2} ms ({restarts:3} restarts, {mv:4} mv, conv={conv}, lam0={lam0:.6})"
        );
    }

    // 3D 48^3 (LA & SA)
    {
        let g = 48usize;
        let n = g * g * g;
        let a = build_poisson_3d::<R, F>(client, g);
        for (tname, target) in [
            ("LA", EigenTarget::LargestAlgebraic),
            ("SA", EigenTarget::SmallestAlgebraic),
        ] {
            let cfg = LanczosConfig {
                num_eigenvalues: k,
                target,
                ncv: Some(ncv),
                tol,
                max_restarts: 250,
                seed: 7,
            };
            let _ = lanczos_eig(client, &a, &cfg).unwrap();
            sync_device(client);
            let mut samples = Vec::with_capacity(3);
            let mut restarts = 0usize;
            let mut mv = 0usize;
            let mut lam0 = 0.0f64;
            let mut conv = false;
            for _ in 0..3 {
                sync_device(client);
                let t = Instant::now();
                let res = lanczos_eig(client, &a, &cfg).unwrap();
                sync_device(client);
                restarts = res.iterations;
                mv = res.matvecs;
                lam0 = res.eigenvalues[0];
                conv = res.converged;
                samples.push(t.elapsed().as_secs_f64());
            }
            let ms = median_secs(samples) * 1e3;
            println!(
                "  Lanczos({tname}) 3D 48^3  (n={n:<6}, k={k}, m={ncv}): {ms:7.2} ms ({restarts:3} restarts, {mv:4} mv, conv={conv}, lam0={lam0:.6})"
            );
        }
    }
    client.memory_cleanup();
}

fn bench_arnoldi_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== Tier 9.3: Krylov-Schur / Arnoldi [{backend} / {}] ===",
        F::NAME
    );
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let k = 8usize;
    let ncv = 36usize;

    for (g, targets) in [
        (
            128usize,
            vec![
                ("LM", NonSymEigenTarget::LargestMagnitude),
                ("LR", NonSymEigenTarget::LargestReal),
            ],
        ),
        (256usize, vec![("LM", NonSymEigenTarget::LargestMagnitude)]),
    ] {
        let n = g * g;
        let a = build_conv_diff_2d::<R, F>(client, g, 0.35, 0.25);
        for (tname, target) in targets {
            let cfg = ArnoldiConfig {
                num_eigenvalues: k,
                target,
                ncv: Some(ncv),
                tol,
                max_restarts: 200,
                seed: 13,
            };
            let _ = arnoldi_eig(client, &a, &cfg).unwrap();
            sync_device(client);
            let mut samples = Vec::with_capacity(3);
            let mut restarts = 0usize;
            let mut mv = 0usize;
            let mut l0_re = 0.0f64;
            let mut l0_im = 0.0f64;
            for _ in 0..3 {
                sync_device(client);
                let t = Instant::now();
                let res = arnoldi_eig(client, &a, &cfg).unwrap();
                sync_device(client);
                assert!(res.converged, "Arnoldi {tname} 2D {g}^2 did not converge");
                restarts = res.iterations;
                mv = res.matvecs;
                l0_re = res.eigenvalues_re[0];
                l0_im = res.eigenvalues_im[0];
                samples.push(t.elapsed().as_secs_f64());
            }
            let ms = median_secs(samples) * 1e3;
            println!(
                "  Arnoldi({tname}) 2D {g}^2 (n={n:<6}, k={k}, m={ncv}): {ms:7.2} ms ({restarts:3} restarts, {mv:4} mv, lam0={l0_re:.5}+{l0_im:.5}i)"
            );
        }
    }
    client.memory_cleanup();
}

fn bench_shift_invert_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== Tier 9.4: Shift-and-Invert Spectral Transformation [{backend} / {}] ===",
        F::NAME
    );
    let tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let sigma = 0.5f64;
    let k = 8usize;
    let ncv = 28usize;

    // Symmetric interior: 2D 128^2, 2D 256^2, 3D 24^3
    for (label, a) in [
        ("2D 128^2", build_poisson_2d::<R, F>(client, 128)),
        ("2D 256^2", build_poisson_2d::<R, F>(client, 256)),
        ("3D 24^3 ", build_poisson_3d::<R, F>(client, 24)),
    ] {
        let n = a.nrows();
        // Warm up JIT shaders on this exact supernode geometry before timing steady-state factor.
        let _ =
            ShiftInvertSymOperator::new(client, &a, None, sigma, Ordering::Amd, Default::default())
                .unwrap();
        sync_device(client);
        let t0 = Instant::now();
        let op =
            ShiftInvertSymOperator::new(client, &a, None, sigma, Ordering::Amd, Default::default())
                .unwrap();
        sync_device(client);
        let factor_ms = t0.elapsed().as_secs_f64() * 1e3;

        let cfg = ShiftInvertSymConfig {
            num_eigenvalues: k,
            sigma,
            ncv: Some(ncv),
            tol,
            max_restarts: 50,
            ordering: Ordering::Amd,
            ..Default::default()
        };
        let _ = shift_invert_sym_eig_with_operator(client, &a, None, &op, &cfg).unwrap();
        sync_device(client);

        let mut samples = Vec::with_capacity(3);
        let mut mv = 0usize;
        let mut nearest = 0.0f64;
        let mut nconv = 0usize;
        let mut max_res = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = shift_invert_sym_eig_with_operator(client, &a, None, &op, &cfg).unwrap();
            sync_device(client);
            if F::is_f64() {
                assert!(res.converged, "ShiftInvertSym {label} did not converge");
            }
            mv = res.matvecs;
            nconv = res.num_converged;
            max_res = res.residual_norms.iter().copied().fold(0.0f64, f64::max);
            nearest = res.eigenvalues[0];
            samples.push(t.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(samples) * 1e3;
        println!(
            "  ShiftInv-Sym    {label} (n={n:<5}, k={k}, neg={:4}): factor={factor_ms:7.2} ms | eig={solve_ms:7.2} ms ({mv:3} solves, conv={nconv}/{k}, max_res={max_res:.1e}, nearest={nearest:.6})",
            op.inertia().negative
        );
    }

    // Non-symmetric interior: 2D Convection-Diffusion 128^2 (moderate physical Peclet number)
    {
        let g = 128usize;
        let n = g * g;
        let a = build_conv_diff_2d::<R, F>(client, g, 0.06, 0.04);
        let lu_cfg = SparseLuConfig {
            ordering: Ordering::Amd,
            ..Default::default()
        };
        let _ = ShiftInvertNonSymOperator::new(client, &a, None, sigma, &lu_cfg).unwrap();
        sync_device(client);
        let t0 = Instant::now();
        let op = ShiftInvertNonSymOperator::new(client, &a, None, sigma, &lu_cfg).unwrap();
        sync_device(client);
        let factor_ms = t0.elapsed().as_secs_f64() * 1e3;

        let cfg = ShiftInvertNonSymConfig {
            num_eigenvalues: k,
            sigma,
            ncv: Some(ncv),
            tol,
            max_restarts: 50,
            lu_config: lu_cfg,
            ..Default::default()
        };
        let _ = shift_invert_nonsym_eig_with_operator(client, &a, None, &op, &cfg).unwrap();
        sync_device(client);

        let mut samples = Vec::with_capacity(3);
        let mut mv = 0usize;
        let mut n_re = 0.0f64;
        let mut n_im = 0.0f64;
        let mut nconv = 0usize;
        let mut kret = 0usize;
        let mut max_res = 0.0f64;
        for _ in 0..3 {
            sync_device(client);
            let t = Instant::now();
            let res = shift_invert_nonsym_eig_with_operator(client, &a, None, &op, &cfg).unwrap();
            sync_device(client);
            mv = res.matvecs;
            nconv = res.num_converged;
            kret = res.eigenvalues_re.len();
            max_res = res.residual_norms.iter().copied().fold(0.0f64, f64::max);
            n_re = res.eigenvalues_re[0];
            n_im = res.eigenvalues_im[0];
            samples.push(t.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(samples) * 1e3;
        println!(
            "  ShiftInv-NonSym 2D 128^2 (n={n:<5}, k={k}):           factor={factor_ms:7.2} ms | eig={solve_ms:7.2} ms ({mv:3} solves, conv={nconv}/{kret}, max_res={max_res:.1e}, nearest={n_re:.5}+{n_im:.5}i)"
        );
    }
    client.memory_cleanup();
}

fn bench_rsvd_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== Tier 9.5: Randomized & Truncated SVD (HMT) [{backend} / {}] ===",
        F::NAME
    );

    // 1. Sparse 100K x 40K (nnz = 1.6M)
    {
        let m = 100_000usize;
        let n = 40_000usize;
        let a = build_sparse_rsvd_matrix::<R, F>(client, m, n, 16);
        let pair = CsrTransposePair::new(client, a).unwrap();
        sync_device(client);

        for k in [16usize, 32usize] {
            let cfg = RsvdConfig {
                rank: k,
                oversampling: 10,
                power_iters: 2,
                seed: 99,
            };
            let _ = rsvd_csr_pair(client, &pair, &cfg).unwrap();
            sync_device(client);

            let mut samples = Vec::with_capacity(5);
            let mut s0 = 0.0f64;
            for _ in 0..5 {
                sync_device(client);
                let t = Instant::now();
                let res = rsvd_csr_pair(client, &pair, &cfg).unwrap();
                sync_device(client);
                let sv = res.singular_values.to_vec(client).unwrap();
                s0 = sv[0].to_f64().unwrap();
                samples.push(t.elapsed().as_secs_f64());
            }
            let ms = median_secs(samples) * 1e3;
            println!(
                "  rsvd_csr_pair {m}x{n} (nnz=1.60M, k={k:2}, p=10, q=2): {ms:7.2} ms (sigma0={s0:.3})"
            );
        }
    }

    // 2. Dense 4096 x 2048
    {
        let m = 4096usize;
        let n = 2048usize;
        let a = build_dense_rsvd_matrix::<R, F>(client, m, n);
        sync_device(client);

        for k in [16usize, 32usize] {
            let cfg = RsvdConfig {
                rank: k,
                oversampling: 10,
                power_iters: 2,
                seed: 99,
            };
            let _ = rsvd_dense(client, &a, &cfg).unwrap();
            sync_device(client);

            let mut samples = Vec::with_capacity(5);
            let mut s0 = 0.0f64;
            for _ in 0..5 {
                sync_device(client);
                let t = Instant::now();
                let res = rsvd_dense(client, &a, &cfg).unwrap();
                sync_device(client);
                let sv = res.singular_values.to_vec(client).unwrap();
                s0 = sv[0].to_f64().unwrap();
                samples.push(t.elapsed().as_secs_f64());
            }
            let ms = median_secs(samples) * 1e3;
            // Effective FLOPs for HMT dense rSVD: (2q + 2) * 2*m*n*l
            let l = k + 10;
            let flops = (2 * 2 + 2) as f64 * 2.0 * (m as f64) * (n as f64) * (l as f64);
            let gflops = flops / (ms * 1e-3) / 1e9;
            println!(
                "  rsvd_dense    {m}x{n} (k={k:2}, p=10, q=2):              {ms:7.2} ms ({gflops:6.1} GFLOP/s, sigma0={s0:.3})"
            );
        }
    }
    client.memory_cleanup();
}

fn run_all<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    let filter = std::env::var("TIER9_FILTER").ok();
    let want = |name: &str| {
        filter
            .as_deref()
            .is_none_or(|f| f.split(',').any(|p| p.eq_ignore_ascii_case(name)))
    };
    if want("lobpcg") {
        bench_lobpcg_suite::<R, F>(client, backend);
    }
    if want("lanczos") {
        bench_lanczos_suite::<R, F>(client, backend);
    }
    if want("arnoldi") {
        bench_arnoldi_suite::<R, F>(client, backend);
    }
    if want("shift_invert") {
        bench_shift_invert_suite::<R, F>(client, backend);
    }
    if want("rsvd") {
        bench_rsvd_suite::<R, F>(client, backend);
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_all::<cubecl::cuda::CudaRuntime, f64>(&client, "cuda");
        client.memory_cleanup();
        run_all::<cubecl::cuda::CudaRuntime, f32>(&client, "cuda");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default());
        run_all::<cubecl::wgpu::WgpuRuntime, f64>(&client, "wgpu-spirv");
        client.memory_cleanup();
        run_all::<cubecl::wgpu::WgpuRuntime, f32>(&client, "wgpu-spirv");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default());
        run_all::<cubecl::wgpu::WgpuRuntime, f32>(&client, "wgpu");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable --features cuda, --features wgpu-spirv, or --features wgpu");
    }
}
