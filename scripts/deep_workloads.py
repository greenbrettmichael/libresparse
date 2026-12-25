#!/usr/bin/env python3
"""Metadata catalog for the 99 standardized Deep Cross-Hardware Benchmark workloads.

Every workload ID here matches `DEEP_WORKLOAD_IDS` in `benches/cross_hardware_mods/mod.rs`
1-for-1 and spans all solver domains in `libresparse` across NVIDIA CUDA, AMD ROCm/RADV,
Intel Mesa ANV, and Apple Metal / WebGPU.
"""

from __future__ import annotations

from typing import Any


def _w(
    wid: str,
    label: str,
    category: str,
    description: str,
    metric: str = "time_ms",
) -> dict[str, Any]:
    if metric == "gflops":
        unit, higher = "GFLOP/s", True
    elif metric == "gb_s":
        unit, higher = "GB/s", True
    else:
        unit, higher = "ms", False
    return {
        "id": wid,
        "label": label,
        "category": category,
        "metric": metric,
        "unit": unit,
        "higher_is_better": higher,
        "description": description,
    }


DEEP_WORKLOADS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------
    # Dense BLAS, Direct, Rank Updates, Spectral, Batched, IR & TC (27)
    # ------------------------------------------------------------------
    _w(
        "blas1_axpy_16m",
        "BLAS-1 AXPY (16M elems)",
        "Dense BLAS",
        "y = α·x + y over 16,777,216 elements (read x, read/write y)",
        metric="gb_s",
    ),
    _w(
        "blas1_nrm2_16m",
        "BLAS-1 NRM2 (16M elems)",
        "Dense BLAS",
        "Euclidean 2-norm ‖x‖₂ via nrm2_into over 16,777,216 elements",
        metric="gb_s",
    ),
    _w(
        "blas2_gemv_4096",
        "BLAS-2 GEMV (4096²)",
        "Dense BLAS",
        "y = A·x dense matrix-vector product (4096 × 4096)",
        metric="gb_s",
    ),
    _w(
        "blas3_trsm_2048",
        "BLAS-3 TRSM (2048²)",
        "Dense BLAS",
        "Left lower triangular solve L·X = B (2048 × 2048)",
        metric="gflops",
    ),
    _w(
        "blas3_gemm_view_1024",
        "BLAS-3 GEMM View (1024³)",
        "Dense BLAS",
        "Strided submatrix gemm_view (1024³ inside 1536² buffers)",
        metric="gflops",
    ),
    _w(
        "dense_ldlt_1024",
        "Dense Bunch-Kaufman LDLᵀ (1024²)",
        "Dense Direct",
        "Symmetric indefinite sytrf + sytrs (1024 × 1024, 16 RHS)",
    ),
    _w(
        "dense_geqp3_512",
        "Dense Column-Pivoted QR (512²)",
        "Dense Direct",
        "Rank-revealing QR geqp3 with column pivoting (512 × 512)",
    ),
    _w(
        "dense_gelsd_512",
        "Dense SVD Least Squares gelsd (512×256)",
        "Dense Direct",
        "Minimum-norm SVD least-squares solve gelsd (512 × 256, 8 RHS)",
    ),
    _w(
        "rank_cholupdate_1024",
        "Cholesky Rank-1 Update/Downdate (1024²)",
        "Rank Updates",
        "cholupdate (+1) + choldowndate (-1) on 1024 × 1024 Cholesky factor",
    ),
    _w(
        "rank_qrupdate_512",
        "QR Rank-1 Update (512²)",
        "Rank Updates",
        "qrupdate_rank1 Givens-rotation update on 512 × 512 QR factors",
    ),
    _w(
        "rank_qr_insert_delete_col_512",
        "QR Insert & Delete Column (512²)",
        "Rank Updates",
        "qr_insert_col + qr_delete_col column-space update on 512 × 512 QR",
    ),
    _w(
        "rank_qr_append_delete_row_512",
        "QR Append & Delete Row (512²)",
        "Rank Updates",
        "qr_append_row + qr_delete_row row-space update on 512 × 512 QR",
    ),
    _w(
        "dense_syevd_512",
        "Dense Symmetric Eigensolver syevd (512²)",
        "Dense Spectral",
        "Full symmetric eigendecomposition syevd (512 × 512)",
    ),
    _w(
        "dense_sygvd_512",
        "Dense Generalized Eigensolver sygvd (512²)",
        "Dense Spectral",
        "Symmetric-definite generalized eigensolver A·x = λ·B·x (512 × 512)",
    ),
    _w(
        "dense_gesvd_512",
        "Dense SVD gesvd (512²)",
        "Dense Spectral",
        "Singular value decomposition gesvd (512 × 512)",
    ),
    _w(
        "dense_gees_256",
        "Dense Real Schur gees (256²)",
        "Dense Spectral",
        "Nonsymmetric real Schur decomposition gees (256 × 256)",
    ),
    _w(
        "dense_geev_256",
        "Dense Nonsymmetric Eigen geev (256²)",
        "Dense Spectral",
        "Nonsymmetric eigenvalues & eigenvectors geev (256 × 256)",
    ),
    _w(
        "batched_cholesky_4096x16",
        "Batched Cholesky (4096 × 16²)",
        "Batched & Mixed-IR",
        "Strided-batched potrf + potrs over 4096 × (16 × 16) SPD systems",
    ),
    _w(
        "batched_lu_4096x16",
        "Batched LU (4096 × 16²)",
        "Batched & Mixed-IR",
        "Strided-batched getrf + getrs over 4096 × (16 × 16) systems",
    ),
    _w(
        "batched_qr_1024x16",
        "Batched QR (1024 × 16²)",
        "Batched & Mixed-IR",
        "Strided-batched geqrf Householder QR over 1024 × (16 × 16)",
    ),
    _w(
        "batched_syevd_256x32",
        "Batched SYEVD (256 × 32²)",
        "Batched & Mixed-IR",
        "Strided-batched symmetric eigensolver over 256 × (32 × 32)",
    ),
    _w(
        "vbatched_gemm_256",
        "Variable-Size Batched GEMM (256 mats)",
        "Batched & Mixed-IR",
        "gemm_vbatched over 256 variable-dimension matrices (16..48)",
    ),
    _w(
        "mixed_ir_dense_cholesky_1024",
        "Mixed-Precision IR Dense Cholesky (1024²)",
        "Batched & Mixed-IR",
        "FP32-factor / FP64-residual iterative refinement Cholesky (f64 only)",
    ),
    _w(
        "mixed_ir_dense_lu_1024",
        "Mixed-Precision IR Dense LU (1024²)",
        "Batched & Mixed-IR",
        "FP32-factor / FP64-residual iterative refinement LU (f64 only)",
    ),
    _w(
        "tc_gemm_f16_2048",
        "Tensor Core GEMM f16→f32 (2048³)",
        "Tensor Cores",
        "Half-precision CMMA/cooperative GEMM gemm_f16 (2048³, f32 slot)",
        metric="gflops",
    ),
    _w(
        "tc_gemm_bf16_2048",
        "Tensor Core GEMM bf16→bf16 (2048³)",
        "Tensor Cores",
        "BFloat16 CMMA/cooperative GEMM gemm_bf16_out_bf16 (2048³, f32 slot)",
        metric="gflops",
    ),
    _w(
        "tc_spmm_sddmm_f16_2048",
        "Tensor Core Sparse SpMM + SDDMM f16",
        "Tensor Cores",
        "Mixed-precision csr_spmm_f16 + csr_sddmm_f16 (2D 64², k=32)",
    ),
    # ------------------------------------------------------------------
    # Sparse Ops, Formats, 64-Bit CSR64, Sparse Direct & Banded (24)
    # ------------------------------------------------------------------
    _w(
        "csr_geam_2d_256",
        "CSR GeAM A + B (2D 256²)",
        "Sparse Ops",
        "Sparse matrix addition csr_geam on 2D Poisson 256² (n=65,536)",
    ),
    _w(
        "csr_transpose_2d_256",
        "CSR Transpose Aᵀ (2D 256²)",
        "Sparse Ops",
        "Parallel csr_transpose on 2D Poisson 256² (n=65,536)",
    ),
    _w(
        "csr_sptrsv_2d_128",
        "CSR Level-Scheduled SpTRSV (2D 128²)",
        "Sparse Ops",
        "Lower-triangular sparse solve csr_sptrsv (n=16,384)",
    ),
    _w(
        "csr_spsm_2d_128_k16",
        "CSR Multi-RHS SpSM (2D 128² × 16)",
        "Sparse Ops",
        "Multi-RHS triangular sparse solve csr_spsm (n=16,384, k=16)",
    ),
    _w(
        "csr_sddmm_2d_128_k64",
        "CSR SDDMM (2D 128², k=64)",
        "Sparse Ops",
        "Sampled dense-dense matrix multiply csr_sddmm (n=16,384, k=64)",
    ),
    _w(
        "coo_to_csr_sort_2d_256",
        "COO→CSR + GPU Radix Sort (2D 256²)",
        "Sparse Formats",
        "coo_to_csr conversion with GPU radix sort (n=65,536, ~327k nnz)",
    ),
    _w(
        "coo_csc_spmv_2d_256",
        "COO/CSC SpMV + CSC SpMM + SpVV (2D 256²)",
        "Sparse Formats",
        "coo_spmv, csc_spmv, csc_spmm (k=8), and sparse-dense dot spvv",
    ),
    _w(
        "csr_prune_sort_2d_256",
        "CSR Prune + Sort Indices (2D 256²)",
        "Sparse Formats",
        "csr_prune threshold filtering + csr_sort_indices (n=65,536)",
    ),
    _w(
        "bsr_spmv_spmm_b4",
        "BSR(4×4) SpMV + SpMM",
        "Sparse Formats",
        "Block-sparse 4×4 bsr_spmv + bsr_spmm (k=16) on 2D 64² block grid",
    ),
    _w(
        "bsr_spgemm_sptrsv_b4",
        "BSR(4×4) SpGEMM + SpTRSV + SpSM",
        "Sparse Formats",
        "Block-sparse 4×4 bsr_spgemm + bsr_sptrsv + bsr_spsm (k=8)",
    ),
    _w(
        "vbsr_block_schur_256",
        "VBSR SpMV + Block Schur Eliminator",
        "Sparse Formats",
        "Variable-block vbsr_spmv + BlockSchurEliminator bundle-adjustment pass",
    ),
    _w(
        "sellcs_spmv_spmm_2d_256",
        "SELL-C-σ SpMV + SpMM (2D 256²)",
        "Sparse Formats",
        "Sliced ELLPACK sellcs_spmv + sellcs_spmm (C=32, σ=64, k=16)",
    ),
    _w(
        "blocked_ell_spmv_spmm_b4",
        "Blocked-ELL(4×4) SpMV + SpMM",
        "Sparse Formats",
        "blocked_ell_spmv + blocked_ell_spmm (4×4 blocks, k=16)",
    ),
    _w(
        "csr64_spmv_spmm_2d_256",
        "CSR64 (i64) SpMV + SpMM (2D 256²)",
        "64-Bit Sparse",
        "64-bit index csr_spmv_i64 + csr_spmm_i64 (k=16, n=65,536)",
    ),
    _w(
        "csr64_spgemm_geam_2d_128",
        "CSR64 (i64) SpGEMM + GeAM + Transpose",
        "64-Bit Sparse",
        "64-bit csr_spgemm_i64 + csr_geam_i64 + csr_transpose_i64 (2D 128²)",
    ),
    _w(
        "csr64_sptrsv_spsm_2d_128",
        "CSR64 (i64) SpTRSV + SpSM + SDDMM",
        "64-Bit Sparse",
        "64-bit csr_sptrsv_i64 + csr_spsm_i64 + csr_sddmm_i64 (2D 128²)",
    ),
    _w(
        "csr64_sparse_direct_2d_64",
        "CSR64 (i64) Sparse Direct (Chol/LDLT/LU/QR)",
        "64-Bit Sparse",
        "All 4 64-bit sparse direct solvers on 2D 64² (n=4,096)",
    ),
    _w(
        "sparse_ldlt_2d_96",
        "Sparse Direct LDLᵀ (2D 96²)",
        "Sparse Direct",
        "Symmetric indefinite supernodal SparseLdlt factorize + solve (n=9,216)",
    ),
    _w(
        "sparse_lu_2d_96",
        "Sparse Direct LU (2D 96²)",
        "Sparse Direct",
        "Nonsymmetric left-looking/supernodal SparseLu factorize + solve (n=9,216)",
    ),
    _w(
        "sparse_qr_2d_64",
        "Sparse Direct QR (2D 64²)",
        "Sparse Direct",
        "Multifrontal SparseQr factorize + least-squares solve (n=4,096)",
    ),
    _w(
        "batched_sparse_direct_32x32",
        "Batched Sparse Direct (Chol/LDLT/LU, 16×)",
        "Sparse Direct",
        "BatchedSparseCholesky + BatchedSparseLdlt + BatchedSparseLu (16× 2D 32²)",
    ),
    _w(
        "sparse_schur_hybrid_2d_64",
        "Sparse Schur + Hybrid CPU/GPU Cholesky",
        "Sparse Direct",
        "SparseSchurSolver + HybridSparseCholesky factorize + solve (2D 64²)",
    ),
    _w(
        "mixed_ir_sparse_cholesky_2d_128",
        "Mixed-Precision IR Sparse Cholesky (2D 128²)",
        "Sparse Direct",
        "FP32-factor / FP64-refinement MixedPrecisionSparseCholesky (f64 only)",
    ),
    _w(
        "banded_gtsv2_gpsv_64k",
        "Banded Tridiagonal + Pentadiagonal (64k)",
        "Banded Solvers",
        "gtsv2 (64k) + gtsv2_strided_batch (256×256) + gpsv_strided_batch (256×256)",
    ),
    # ------------------------------------------------------------------
    # Iterative Krylov, Preconditioners, AMG, Smoothers & Ordering (18)
    # ------------------------------------------------------------------
    _w(
        "krylov_gmres_2d_128",
        "GMRES(30) (2D 128²)",
        "Iterative Krylov",
        "Restarted GMRES(30) on convection-diffusion 2D 128² (n=16,384)",
    ),
    _w(
        "krylov_fgmres_2d_128",
        "Flexible GMRES FGMRES(30) (2D 128²)",
        "Iterative Krylov",
        "FgmresSolver with flexible right preconditioning (2D 128²)",
    ),
    _w(
        "krylov_bicgstab_2d_128",
        "BiCGSTAB (2D 128²)",
        "Iterative Krylov",
        "Stabilized Bi-Conjugate Gradient on nonsymmetric 2D 128²",
    ),
    _w(
        "krylov_minres_2d_128",
        "MINRES (2D 128²)",
        "Iterative Krylov",
        "Minimum Residual solver for symmetric indefinite 2D 128²",
    ),
    _w(
        "krylov_fcg_2d_128",
        "Flexible CG FCG (2D 128²)",
        "Iterative Krylov",
        "FcgSolver truncated flexible conjugate gradient on SPD 2D 128²",
    ),
    _w(
        "krylov_lsqr_lsmr_2d_64",
        "LSQR + LSMR + CGNR (2D 64²)",
        "Iterative Krylov",
        "Normal-equations & Golub-Kahan least-squares Krylov solvers",
    ),
    _w(
        "krylov_idrs_2d_128",
        "IDR(s=4) (2D 128²)",
        "Iterative Krylov",
        "Induced Dimension Reduction IdrsSolver(s=4) on nonsymmetric 2D 128²",
    ),
    _w(
        "precond_amg_pcg_2d_256",
        "Algebraic Multigrid AMG-PCG (2D 256²)",
        "Preconditioners & AMG",
        "Smoothed-aggregation AmgPreconditioner V-cycle + PCG (n=65,536)",
    ),
    _w(
        "precond_schwarz_ras_2d_128",
        "Additive Schwarz RAS + GMRES (2D 128²)",
        "Preconditioners & AMG",
        "Restricted Additive Schwarz domain-decomposition preconditioner",
    ),
    _w(
        "precond_ic0_pcg_2d_128",
        "IC(0)-PCG (2D 128²)",
        "Preconditioners & AMG",
        "Zero-fill Incomplete Cholesky Ic0Preconditioner + PCG (n=16,384)",
    ),
    _w(
        "precond_ilu0_gmres_2d_128",
        "ILU(0)-GMRES (2D 128²)",
        "Preconditioners & AMG",
        "Zero-fill Incomplete LU Ilu0Preconditioner + GMRES (n=16,384)",
    ),
    _w(
        "precond_par_ic0_ilu0_2d_128",
        "Fine-Grained Parallel ParIC(0) + ParILU(0)",
        "Preconditioners & AMG",
        "Chow-Patel asynchronous GPU ParIc0 + ParIlu0 build & apply (2D 128²)",
    ),
    _w(
        "precond_ick_iluk_ilut_2d_64",
        "Level/Threshold IC(k) + ILU(k) + ILUT",
        "Preconditioners & AMG",
        "IckPreconditioner + IlukPreconditioner + IlutPreconditioner (2D 64²)",
    ),
    _w(
        "precond_spai_ainv_2d_64",
        "Sparse Approximate Inverse SPAI + AINV",
        "Preconditioners & AMG",
        "SpaiPreconditioner + AinvPreconditioner factorized inverse (2D 64²)",
    ),
    _w(
        "precond_block_jacobi_bsr_2d_64",
        "Block-Jacobi + BSR IC(0) + BSR ILU(0)",
        "Preconditioners & AMG",
        "BlockJacobiPreconditioner + BsrIc0 + BsrIlu0 (4×4 blocks)",
    ),
    _w(
        "smoothers_cheb_l1_mcgs_2d_128",
        "Smoothers: Chebyshev + L1-Jacobi + MC-GS",
        "Preconditioners & AMG",
        "ChebyshevSmoother + L1JacobiSmoother + MulticolorGsSmoother + gpu_graph_coloring",
    ),
    _w(
        "ordering_rcm_mc_kway_2d_128",
        "Graph Ordering: RCM + Multicolor + k-Way",
        "Ordering & Scaling",
        "rcm_ordering + multicolor_ordering + k_way_partition (2D 128²)",
    ),
    _w(
        "equilibration_ruiz_mc64_2d_64",
        "Matrix Scaling: Ruiz + MC64 Matching",
        "Ordering & Scaling",
        "equilibrate_csr (Ruiz) + mc64_matching_csr bipartite matching (2D 64²)",
    ),
    # ------------------------------------------------------------------
    # Spectral, Randomized, Tensors, Trace, MatFun, Control & Opt (19)
    # ------------------------------------------------------------------
    _w(
        "sparse_lobpcg_2d_64",
        "Sparse LOBPCG (2D 64², k=6)",
        "Sparse Spectral",
        "Locally Optimal Block Preconditioned CG eigensolver (n=4,096, k=6)",
    ),
    _w(
        "sparse_lanczos_2d_64",
        "Sparse Implicitly-Restarted Lanczos (2D 64²)",
        "Sparse Spectral",
        "lanczos_eig symmetric extremal eigensolver (n=4,096, k=6)",
    ),
    _w(
        "sparse_arnoldi_2d_64",
        "Sparse IRAM Arnoldi (2D 64², k=6)",
        "Sparse Spectral",
        "arnoldi_eig nonsymmetric eigensolver (n=4,096, k=6)",
    ),
    _w(
        "sparse_shift_invert_2d_48",
        "Shift-Invert Sym & Nonsym Eigensolvers",
        "Sparse Spectral",
        "shift_invert_sym_eig + shift_invert_nonsym_eig interior spectra (2D 48²)",
    ),
    _w(
        "rand_rsvd_dense_csr_1024",
        "Randomized SVD (Dense 1024² + CSR)",
        "Randomized & Tensors",
        "rsvd_dense (1024², rank=32) + rsvd_csr (2D 64², rank=16)",
    ),
    _w(
        "rand_nystrom_dense_csr_512",
        "Randomized Nyström Approx (Dense + CSR)",
        "Randomized & Tensors",
        "nystrom_approx_dense (512², rank=32) + nystrom_approx_csr",
    ),
    _w(
        "rand_nystrom_pcg_512",
        "Randomized Nyström Preconditioned CG",
        "Randomized & Tensors",
        "NystromPreconditioner build + PCG solve on SPD 512²",
    ),
    _w(
        "rand_id_cur_512",
        "Interpolative (ID) + CUR Decomposition",
        "Randomized & Tensors",
        "interpolative_decomp + cur_decomp low-rank skeleton factorizations (512²)",
    ),
    _w(
        "tensor_hosvd_hooi_64",
        "Tensor HOSVD + Tucker HOOI (64³)",
        "Randomized & Tensors",
        "Higher-order SVD hosvd + alternating Tucker tucker_hooi (64×64×64)",
    ),
    _w(
        "tensor_cp_als_tt_64",
        "Tensor CP-ALS + MTTKRP + TT-SVD/Round",
        "Randomized & Tensors",
        "cp_als + mttkrp + tt_svd + tt_round tensor-train compression",
    ),
    _w(
        "trace_hutchpp_slq_2d_64",
        "Stochastic Trace: Hutch++ + SLQ LogDet",
        "Randomized & Tensors",
        "hutchpp_trace + slq_logdet + slq_trace_func (2D 64²)",
    ),
    _w(
        "trace_xtrace_xdiag_2d_64",
        "Exchangeable Trace: XTrace + XDiag",
        "Randomized & Tensors",
        "xtrace + xtrace_diag + xtrace_diag_nonsym diagonal/trace estimators",
    ),
    _w(
        "matfun_expm_expmv_256",
        "Matrix Exponential: expm + Fréchet + expmv",
        "Matrix Functions & Control",
        "Dense Padé expm (256²) + expm_frechet + sparse Krylov expmv",
    ),
    _w(
        "matfun_sqrtm_polar_logm_powm_128",
        "Matrix Functions: sqrtm + polar + logm + powm",
        "Matrix Functions & Control",
        "All 4 Schur/Newton matrix functions on 128 × 128 SPD/general matrices",
    ),
    _w(
        "control_sylv_lyap_riccati_128",
        "Dense Control: Sylv + Lyap + CARE + DARE",
        "Matrix Functions & Control",
        "sylvester, dsylvester, lyap, lyap_chol, dlyap, care, dare (64..128)",
    ),
    _w(
        "control_sparse_lyap_2d_32",
        "Sparse Low-Rank Lyapunov & Sylvester (EKSM/ADI)",
        "Matrix Functions & Control",
        "sparse_lyap_eksm + sparse_lyap_adi + sparse_sylvester_eksm (2D 32²)",
    ),
    _w(
        "opt_lm_dogleg_nlls_256",
        "Nonlinear Least Squares: LM + Dogleg + Huber",
        "Optimization",
        "LevenbergMarquardtSolver + DoglegSolver with robust Huber loss (256 vars)",
    ),
    _w(
        "opt_jfnk_anderson_2d_32",
        "Nonlinear Systems: JFNK + Anderson Accel",
        "Optimization",
        "JfnkSolver Newton-Krylov + AndersonAccelerator fixed-point (2D 32²)",
    ),
    _w(
        "opt_admm_qp_256",
        "Convex Quadratic Programming: ADMM-QP (256)",
        "Optimization",
        "AdmmQpSolver box-constrained quadratic program (n=256)",
    ),
    # ------------------------------------------------------------------
    # Complex Arithmetic & Single-Rank Distributed (11)
    # ------------------------------------------------------------------
    _w(
        "complex_blas12_gemm_1024",
        "Complex BLAS-1/2/3 (zdotc/zgemv/zgemm/zherk/ztrsm)",
        "Complex & Distributed",
        "Full Hermitian/complex BLAS suite up to 1024 × 1024",
    ),
    _w(
        "complex_dense_direct_1024",
        "Complex Dense Direct (zpotrf/zgetrf/zgeqrf)",
        "Complex & Distributed",
        "Complex Cholesky, LU, and Householder QR (512..1024)",
    ),
    _w(
        "complex_dense_spectral_256",
        "Complex Spectral (zheevd/zhegvd/zgesvd)",
        "Complex & Distributed",
        "Hermitian eigensolvers zheevd/zhegvd + complex SVD zgesvd (256²)",
    ),
    _w(
        "complex_csr_spmv_spmm_2d_128",
        "Complex CSR Ops (SpMV/SpMM/SpGEMM/GeAM/SpTRSV)",
        "Complex & Distributed",
        "Full complex CSR SpBLAS suite on 2D 128² (n=16,384)",
    ),
    _w(
        "complex_formats_bsr_csc_i64",
        "Complex Formats: BSR + CSC + CSR64(i64)",
        "Complex & Distributed",
        "zbsr_spmv + zcsc_spmv + zcsr_spmv_i64 on 2D 64²",
    ),
    _w(
        "complex_sparse_direct_2d_48",
        "Complex Sparse Direct (Chol/LDLT/LU/QR)",
        "Complex & Distributed",
        "ComplexSparse{Cholesky,Ldlt,Lu,Qr} on 2D 48² (n=2,304)",
    ),
    _w(
        "complex_sparse_direct_64_2d_32",
        "Complex 64-Bit Sparse Direct (i64)",
        "Complex & Distributed",
        "ComplexSparse{Cholesky,Ldlt,Lu,Qr}64 on 2D 32² (n=1,024)",
    ),
    _w(
        "complex_krylov_2d_64",
        "Complex Krylov (zPCG/zGMRES/zBiCGSTAB/zMINRES/zCOCG/zCSYM)",
        "Complex & Distributed",
        "All 6 complex Krylov solvers on 2D 64² (n=4,096)",
    ),
    _w(
        "complex_banded_zgtsv2_zgpsv",
        "Complex Banded (zgtsv2 + zgpsv Strided Batch)",
        "Complex & Distributed",
        "Complex tridiagonal & pentadiagonal solvers (32k + 128×128 batch)",
    ),
    _w(
        "complex_matfun_128",
        "Complex Matrix Functions (zexpm/zexpmv/zsqrtm/zlogm/zpowm)",
        "Complex & Distributed",
        "Full complex matrix function suite on 128 × 128",
    ),
    _w(
        "distributed_single_rank_2d_128",
        "Distributed Single-Rank (SpMV + PCG + BiCGSTAB)",
        "Complex & Distributed",
        "SingleRankComm dist_csr_spmv + dist_pcg_solve + dist_bicgstab_solve (2D 128²)",
    ),
]

DEEP_WORKLOAD_IDS: list[str] = [w["id"] for w in DEEP_WORKLOADS]
