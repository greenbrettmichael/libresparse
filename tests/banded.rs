//! Integration tests for GPU tridiagonal and pentadiagonal banded solvers (`banded`:
//! `gtsv2`, `gtsv2_nopivot`, strided-batched tridiagonal, `gpsv_strided_batch`, and complex variants).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod suite {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, BsrMatrix,
        BsrTriangularAnalysis, Complex, ComplexBsrMatrix, ComplexCscMatrix, ComplexCsrMatrix,
        ComplexCsrMatrix64, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp,
        ComplexSparseCholesky64, ComplexSparseLdlt64, ComplexSparseLu64, ComplexSparseQr64,
        ComplexSymmetry, CooMatrix, CscMatrix, CsrMatrix, CsrMatrix64, CsrTriangularAnalysis,
        CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, HybridMemoryConfig,
        HybridSparseCholesky, IrConfig, LdltConfig, Ordering, SchurFactorKind, SparseCholesky,
        SparseLdlt, SparseLu, SparseLuConfig, SparseSchurSolver, SparseVec, Transpose, Uplo,
        bsr_spsm, coo_spmv, coo_to_csr_i64, csc_spmm, csc_spmv, csc_spmv_op, csc_to_csr, csr_prune,
        csr_sddmm, csr_sort_indices, csr_spmm, csr_spmv, csr_spsm, csr_spsm_i64, csr_spsm_op,
        csr_to_coo, csr_to_csc, csr_to_dense, dense_to_csr, gather_vec, gpsv_strided_batch, gtsv2,
        gtsv2_nopivot, gtsv2_nopivot_strided_batch, gtsv2_strided_batch, lu_solve, scatter_vec,
        spvec_axpby, spvec_rot, spvv, zbsr_spmm, zbsr_spmv, zcoo_to_csr, zcsc_spmm, zcsc_spmv,
        zcsr_geam, zcsr_sddmm, zcsr_spgemm, zcsr_spmm_i64, zcsr_spmv, zcsr_spmv_i64, zcsr_spsm,
        zcsr_spsm_i64, zcsr_sptrsv_i64, zcsr_to_dense, zcsr_transpose, zdense_to_csr,
        zgpsv_strided_batch, zgtsv2, zgtsv2_nopivot, zgtsv2_nopivot_strided_batch,
        zgtsv2_strided_batch,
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

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn rel_err_slice(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let mut num = 0.0;
        let mut den = 0.0;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            num += (g - e) * (g - e);
            den += e * e;
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    fn max_abs_diff(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        got.iter()
            .zip(expected.iter())
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0_f64, f64::max)
    }

    fn vec_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        v: &DeviceVec<R, F>,
    ) -> Vec<f64> {
        v.to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    fn dense_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        m: &DenseMatrix<R, F>,
    ) -> Vec<f64> {
        m.to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    /// Build a 2D 5-point SPD grid Laplacian of size `(gx * gy)` with diagonal shift `shift`.
    fn build_2d_spd_grid(
        gx: usize,
        gy: usize,
        shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
        let n = gx * gy;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0);
        for y in 0..gy {
            for x in 0..gx {
                let id = y * gx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((id - gx, -1.0));
                }
                if x > 0 {
                    entries.push((id - 1, -1.0));
                }
                entries.push((id, 4.0 + shift));
                if x + 1 < gx {
                    entries.push((id + 1, -1.0));
                }
                if y + 1 < gy {
                    entries.push((id + gx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(v);
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Build a host dense matrix from CSR (col-major, n x n) and compute exact dense `(sign, log_abs_det, inv_diag)`.
    fn dense_lu_reference(n: usize, rp: &[i32], ci: &[i32], vals: &[f64]) -> (f64, f64, Vec<f64>) {
        let mut a = vec![0.0f64; n * n]; // row-major for simplicity
        for i in 0..n {
            for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                a[i * n + ci[k] as usize] += vals[k];
            }
        }
        // Full Gaussian elimination with partial pivoting on augmented [A | I]
        let mut aug = vec![0.0f64; n * 2 * n];
        for i in 0..n {
            for j in 0..n {
                aug[i * 2 * n + j] = a[i * n + j];
            }
            aug[i * 2 * n + n + i] = 1.0;
        }
        let mut sign = 1.0f64;
        let mut log_abs = 0.0f64;
        for k in 0..n {
            let mut piv_row = k;
            let mut piv_abs = aug[k * 2 * n + k].abs();
            for i in (k + 1)..n {
                let v = aug[i * 2 * n + k].abs();
                if v > piv_abs {
                    piv_abs = v;
                    piv_row = i;
                }
            }
            assert!(piv_abs > 1e-14, "singular reference matrix at col {k}");
            if piv_row != k {
                sign = -sign;
                for j in k..(2 * n) {
                    aug.swap(k * 2 * n + j, piv_row * 2 * n + j);
                }
            }
            let piv = aug[k * 2 * n + k];
            if piv < 0.0 {
                sign = -sign;
            }
            log_abs += piv.abs().ln();
            let inv_p = 1.0 / piv;
            for j in k..(2 * n) {
                aug[k * 2 * n + j] *= inv_p;
            }
            for i in 0..n {
                if i == k {
                    continue;
                }
                let f = aug[i * 2 * n + k];
                if f != 0.0 {
                    for j in k..(2 * n) {
                        aug[i * 2 * n + j] -= f * aug[k * 2 * n + j];
                    }
                }
            }
        }
        let inv_diag: Vec<f64> = (0..n).map(|i| aug[i * 2 * n + n + i]).collect();
        (sign, log_abs, inv_diag)
    }

    fn csr_matvec_host(n: usize, rp: &[i32], ci: &[i32], vals: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = 0.0;
            for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                s += vals[k] * x[ci[k] as usize];
            }
            y[i] = s;
        }
        y
    }

    // ============================================================================
    // Pillar 3: GPU Banded Direct Solvers (Tridiagonal + Pentadiagonal)
    // ============================================================================

    fn check_pillar3_banded_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
        let mut seed = 0x1503_u64;

        // --- 3A. Real Tridiagonal No-Pivot: SMEM PCR (m=64, B=4), Global PCR (m=512, B=4), Batched Thomas (m=48, B=96) ---
        for &(m, batch) in &[(64usize, 4usize), (512usize, 4usize), (48usize, 96usize)] {
            let total = m * batch;
            let mut dl = vec![0.0f64; total];
            let mut d = vec![0.0f64; total];
            let mut du = vec![0.0f64; total];
            let mut x_true = vec![0.0f64; total];
            let mut rhs = vec![0.0f64; total];
            for b in 0..batch {
                let off = b * m;
                for i in 0..m {
                    dl[off + i] = if i > 0 { 0.3 * lcg(&mut seed) } else { 0.0 };
                    du[off + i] = if i + 1 < m { 0.3 * lcg(&mut seed) } else { 0.0 };
                    d[off + i] = 4.0 + 0.5 * lcg(&mut seed).abs();
                    x_true[off + i] = lcg(&mut seed);
                }
                for i in 0..m {
                    let mut s = d[off + i] * x_true[off + i];
                    if i > 0 {
                        s += dl[off + i] * x_true[off + i - 1];
                    }
                    if i + 1 < m {
                        s += du[off + i] * x_true[off + i + 1];
                    }
                    rhs[off + i] = s;
                }
            }
            let dl_v = DeviceVec::from_slice(
                client,
                &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let d_v = DeviceVec::from_slice(
                client,
                &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let du_v = DeviceVec::from_slice(
                client,
                &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut x_v = DeviceVec::from_slice(
                client,
                &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );

            gtsv2_nopivot_strided_batch(client, m, &dl_v, &d_v, &du_v, &mut x_v, batch, m).unwrap();
            let got = vec_to_f64(client, &x_v);
            assert!(
                rel_err_slice(&got, &x_true) < tol,
                "gtsv2_nopivot_strided_batch m={m} B={batch} failed: err={:.3e}",
                rel_err_slice(&got, &x_true)
            );
        }

        // Single-system gtsv2_nopivot
        {
            let m = 128usize;
            let dl: Vec<f64> = (0..m).map(|i| if i > 0 { -1.0 } else { 0.0 }).collect();
            let d: Vec<f64> = vec![3.5; m];
            let du: Vec<f64> = (0..m).map(|i| if i + 1 < m { -1.0 } else { 0.0 }).collect();
            let x_true: Vec<f64> = (0..m).map(|_| lcg(&mut seed)).collect();
            let rhs: Vec<f64> = (0..m)
                .map(|i| {
                    d[i] * x_true[i]
                        + if i > 0 { dl[i] * x_true[i - 1] } else { 0.0 }
                        + if i + 1 < m {
                            du[i] * x_true[i + 1]
                        } else {
                            0.0
                        }
                })
                .collect();
            let mut x_v = DeviceVec::from_slice(
                client,
                &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            gtsv2_nopivot(
                client,
                m,
                &DeviceVec::from_slice(
                    client,
                    &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &mut x_v,
            )
            .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol,
                "gtsv2_nopivot failed"
            );
        }

        // --- 3B. Pivoted Tridiagonal with ZERO diagonal entries ---
        {
            let m = 32usize;
            let batch = 6usize;
            let total = m * batch;
            let mut dl = vec![0.0f64; total];
            let mut d = vec![0.0f64; total];
            let mut du = vec![0.0f64; total];
            let mut x_true = vec![0.0f64; total];
            let mut rhs = vec![0.0f64; total];
            for b in 0..batch {
                let off = b * m;
                for i in 0..m {
                    dl[off + i] = if i > 0 { 1.5 } else { 0.0 };
                    du[off + i] = if i + 1 < m { -1.2 } else { 0.0 };
                    // Zero out every 4th diagonal entry (non-singular because off-diagonals are non-zero!)
                    d[off + i] = if i % 4 == 0 && i + 1 < m {
                        0.0
                    } else {
                        2.0 + 0.1 * (i as f64)
                    };
                    x_true[off + i] = lcg(&mut seed);
                }
                for i in 0..m {
                    let mut s = d[off + i] * x_true[off + i];
                    if i > 0 {
                        s += dl[off + i] * x_true[off + i - 1];
                    }
                    if i + 1 < m {
                        s += du[off + i] * x_true[off + i + 1];
                    }
                    rhs[off + i] = s;
                }
            }
            let dl_v = DeviceVec::from_slice(
                client,
                &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let d_v = DeviceVec::from_slice(
                client,
                &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let du_v = DeviceVec::from_slice(
                client,
                &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut x_v = DeviceVec::from_slice(
                client,
                &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );

            gtsv2_strided_batch(client, m, &dl_v, &d_v, &du_v, &mut x_v, batch, m).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol * 10.0,
                "gtsv2_strided_batch with zero diagonals failed"
            );

            // Single-system pivoted gtsv2
            let mut x1 = DeviceVec::from_slice(
                client,
                &rhs[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            gtsv2(
                client,
                m,
                &DeviceVec::from_slice(
                    client,
                    &dl[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &d[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &du[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &mut x1,
            )
            .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x1), &x_true[..m]) < tol * 10.0,
                "gtsv2 failed"
            );
        }

        // --- 3C. Complex Tridiagonal (No-Pivot & Pivoted with Zero Diagonals) ---
        {
            let m = 40usize;
            let batch = 5usize;
            let total = m * batch;
            let mut dlr = vec![0.0; total];
            let mut dli = vec![0.0; total];
            let mut dr = vec![0.0; total];
            let mut di = vec![0.0; total];
            let mut dur = vec![0.0; total];
            let mut dui = vec![0.0; total];
            let mut xr = vec![0.0; total];
            let mut xi = vec![0.0; total];
            let mut br = vec![0.0; total];
            let mut bi = vec![0.0; total];
            for b in 0..batch {
                let off = b * m;
                for i in 0..m {
                    if i > 0 {
                        dlr[off + i] = 0.25 * lcg(&mut seed);
                        dli[off + i] = 0.25 * lcg(&mut seed);
                    }
                    if i + 1 < m {
                        dur[off + i] = 0.25 * lcg(&mut seed);
                        dui[off + i] = 0.25 * lcg(&mut seed);
                    }
                    dr[off + i] = 4.5;
                    di[off + i] = 0.8 * lcg(&mut seed);
                    xr[off + i] = lcg(&mut seed);
                    xi[off + i] = lcg(&mut seed);
                }
                for i in 0..m {
                    let mut sr = dr[off + i] * xr[off + i] - di[off + i] * xi[off + i];
                    let mut si = dr[off + i] * xi[off + i] + di[off + i] * xr[off + i];
                    if i > 0 {
                        sr += dlr[off + i] * xr[off + i - 1] - dli[off + i] * xi[off + i - 1];
                        si += dlr[off + i] * xi[off + i - 1] + dli[off + i] * xr[off + i - 1];
                    }
                    if i + 1 < m {
                        sr += dur[off + i] * xr[off + i + 1] - dui[off + i] * xi[off + i + 1];
                        si += dur[off + i] * xi[off + i + 1] + dui[off + i] * xr[off + i + 1];
                    }
                    br[off + i] = sr;
                    bi[off + i] = si;
                }
            }
            let zdl = ComplexDeviceVec::from_real_imag(
                client,
                &dlr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &dli.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zd = ComplexDeviceVec::from_real_imag(
                client,
                &dr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &di.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zdu = ComplexDeviceVec::from_real_imag(
                client,
                &dur.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &dui.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut zx = ComplexDeviceVec::from_real_imag(
                client,
                &br.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &bi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            zgtsv2_nopivot_strided_batch(client, m, &zdl, &zd, &zdu, &mut zx, batch, m).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, zx.re()), &xr) < tol,
                "zgtsv2_nopivot_strided_batch re failed"
            );
            assert!(
                rel_err_slice(&vec_to_f64(client, zx.im()), &xi) < tol,
                "zgtsv2_nopivot_strided_batch im failed"
            );

            // Single-system zgtsv2_nopivot & zgtsv2
            let zdl1 = ComplexDeviceVec::from_real_imag(
                client,
                &dlr[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &dli[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zd1 = ComplexDeviceVec::from_real_imag(
                client,
                &dr[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &di[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zdu1 = ComplexDeviceVec::from_real_imag(
                client,
                &dur[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &dui[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut zx1 = ComplexDeviceVec::from_real_imag(
                client,
                &br[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &bi[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            zgtsv2_nopivot(client, m, &zdl1, &zd1, &zdu1, &mut zx1).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, zx1.re()), &xr[..m]) < tol,
                "zgtsv2_nopivot failed"
            );

            let mut zx_piv = ComplexDeviceVec::from_real_imag(
                client,
                &br.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &bi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            zgtsv2_strided_batch(client, m, &zdl, &zd, &zdu, &mut zx_piv, batch, m).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, zx_piv.re()), &xr) < tol,
                "zgtsv2_strided_batch failed"
            );

            let mut zx1_piv = ComplexDeviceVec::from_real_imag(
                client,
                &br[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &bi[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            zgtsv2(client, m, &zdl1, &zd1, &zdu1, &mut zx1_piv).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, zx1_piv.re()), &xr[..m]) < tol,
                "zgtsv2 failed"
            );
        }

        // --- 3D. Real & Complex Batched Pentadiagonal (`gpsv_strided_batch`, `zgpsv_strided_batch`) ---
        {
            let m = 48usize;
            let batch = 8usize;
            let total = m * batch;
            let mut ds = vec![0.0; total];
            let mut dl = vec![0.0; total];
            let mut d = vec![0.0; total];
            let mut du = vec![0.0; total];
            let mut dw = vec![0.0; total];
            let mut x_true = vec![0.0; total];
            let mut rhs = vec![0.0; total];
            for b in 0..batch {
                let off = b * m;
                for i in 0..m {
                    ds[off + i] = if i >= 2 { 0.15 * lcg(&mut seed) } else { 0.0 };
                    dl[off + i] = if i >= 1 { 0.3 * lcg(&mut seed) } else { 0.0 };
                    d[off + i] = 8.0 + 0.5 * lcg(&mut seed).abs();
                    du[off + i] = if i + 1 < m { 0.3 * lcg(&mut seed) } else { 0.0 };
                    dw[off + i] = if i + 2 < m {
                        0.15 * lcg(&mut seed)
                    } else {
                        0.0
                    };
                    x_true[off + i] = lcg(&mut seed);
                }
                for i in 0..m {
                    let mut s = d[off + i] * x_true[off + i];
                    if i >= 2 {
                        s += ds[off + i] * x_true[off + i - 2];
                    }
                    if i >= 1 {
                        s += dl[off + i] * x_true[off + i - 1];
                    }
                    if i + 1 < m {
                        s += du[off + i] * x_true[off + i + 1];
                    }
                    if i + 2 < m {
                        s += dw[off + i] * x_true[off + i + 2];
                    }
                    rhs[off + i] = s;
                }
            }
            let mut x_v = DeviceVec::from_slice(
                client,
                &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            gpsv_strided_batch(
                client,
                m,
                &DeviceVec::from_slice(
                    client,
                    &ds.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &DeviceVec::from_slice(
                    client,
                    &dw.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ),
                &mut x_v,
                batch,
                m,
            )
            .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol,
                "gpsv_strided_batch failed"
            );

            // Complex pentadiagonal
            let zero_im = vec![F::from_f64(0.0); total];
            let zds = ComplexDeviceVec::from_real_imag(
                client,
                &ds.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zero_im,
            )
            .unwrap();
            let zdl = ComplexDeviceVec::from_real_imag(
                client,
                &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zero_im,
            )
            .unwrap();
            let zd_im: Vec<f64> = (0..total).map(|_| 0.4 * lcg(&mut seed)).collect();
            let zd = ComplexDeviceVec::from_real_imag(
                client,
                &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zd_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zdu = ComplexDeviceVec::from_real_imag(
                client,
                &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zero_im,
            )
            .unwrap();
            let zdw = ComplexDeviceVec::from_real_imag(
                client,
                &dw.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zero_im,
            )
            .unwrap();
            let xi_true: Vec<f64> = (0..total).map(|_| lcg(&mut seed)).collect();
            let mut zbr = vec![0.0; total];
            let mut zbi = vec![0.0; total];
            for b in 0..batch {
                let off = b * m;
                for i in 0..m {
                    let mut sr = d[off + i] * x_true[off + i] - zd_im[off + i] * xi_true[off + i];
                    let mut si = d[off + i] * xi_true[off + i] + zd_im[off + i] * x_true[off + i];
                    if i >= 2 {
                        sr += ds[off + i] * x_true[off + i - 2];
                        si += ds[off + i] * xi_true[off + i - 2];
                    }
                    if i >= 1 {
                        sr += dl[off + i] * x_true[off + i - 1];
                        si += dl[off + i] * xi_true[off + i - 1];
                    }
                    if i + 1 < m {
                        sr += du[off + i] * x_true[off + i + 1];
                        si += du[off + i] * xi_true[off + i + 1];
                    }
                    if i + 2 < m {
                        sr += dw[off + i] * x_true[off + i + 2];
                        si += dw[off + i] * xi_true[off + i + 2];
                    }
                    zbr[off + i] = sr;
                    zbi[off + i] = si;
                }
            }
            let mut zx = ComplexDeviceVec::from_real_imag(
                client,
                &zbr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zbi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            zgpsv_strided_batch(client, m, &zds, &zdl, &zd, &zdu, &zdw, &mut zx, batch, m).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, zx.re()), &x_true) < tol,
                "zgpsv_strided_batch re failed"
            );
            assert!(
                rel_err_slice(&vec_to_f64(client, zx.im()), &xi_true) < tol,
                "zgpsv_strided_batch im failed"
            );
        }
    }

    pub fn check_banded<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar3_banded_solvers::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn banded_tridiagonal_and_pentadiagonal() {
                let client = $get_client;
                suite::check_banded::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f32
);

#[cfg(feature = "wgpu-spirv")]
backend_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
backend_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f32
);
