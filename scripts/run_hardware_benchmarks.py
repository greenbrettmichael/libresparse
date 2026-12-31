#!/usr/bin/env python3
"""Run unified cross-hardware benchmarks (libresparse + native baselines) and emit JSON.

Supports all four hardware platforms:
  - nvidia : NVIDIA CUDA discrete GPU (libresparse CUDA / Vulkan SPIR-V / WebGPU + Native CUDA/cuDSS)
  - amd    : AMD GPU / APU (libresparse ROCm HIP / Mesa RADV SPIR-V / WebGPU + Native ROCm + SuiteSparse CPU)
  - intel  : Intel GPU / iGPU (libresparse Mesa ANV SPIR-V / WebGPU + Native oneMKL SYCL GPU if installed)
  - apple  : Apple Silicon (libresparse Metal Native / wgpu-msl / WebGPU + Native MPSMatrix GPU + Accelerate AMX/CPU)

Every workload x precision x contender cell is explicitly recorded in the output JSON
with status "ok", "unsupported", "unavailable", or "error" (with a clear reason when
not "ok"), so missing native libraries or hardware/API gaps are never silently omitted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform as py_platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from deep_workloads import DEEP_WORKLOADS, DEEP_WORKLOAD_IDS

ROOT = Path(__file__).resolve().parent.parent

WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "dense_gemm_2048",
        "label": "Dense GEMM (2048³)",
        "category": "Dense BLAS",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "C = A · B (2048 × 2048 × 2048, column-major)",
    },
    {
        "id": "dense_syrk_2048",
        "label": "Dense SYRK (2048²)",
        "category": "Dense BLAS",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "C = A · Aᵀ lower triangle (2048 × 2048)",
    },
    {
        "id": "dense_cholesky_2048",
        "label": "Dense Cholesky (2048², 32 RHS)",
        "category": "Dense Direct",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "potrf(L) + potrs(32 RHS) on SPD 2048 × 2048",
    },
    {
        "id": "dense_lu_2048",
        "label": "Dense LU (2048², 32 RHS)",
        "category": "Dense Direct",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "getrf + getrs(32 RHS) with partial pivoting on 2048 × 2048",
    },
    {
        "id": "dense_qr_2048",
        "label": "Dense Householder QR (2048²)",
        "category": "Dense Direct",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "geqrf Householder QR factorization on 2048 × 2048",
    },
    {
        "id": "blas1_dot_16m",
        "label": "BLAS-1 Dot (16M elems)",
        "category": "Bandwidth",
        "metric": "gb_s",
        "unit": "GB/s",
        "higher_is_better": True,
        "description": "Out-of-L2 dot(x, y) over 16,777,216 elements",
    },
    {
        "id": "csr_spmv_3d_80",
        "label": "CSR SpMV (3D 80³, 3.55M nnz)",
        "category": "Sparse Ops",
        "metric": "gb_s",
        "unit": "GB/s",
        "higher_is_better": True,
        "description": "y = A · x on 3D 7-point Poisson 80³ (n=512,000, nnz=3,545,600)",
    },
    {
        "id": "csr_spmm_2d_256_k32",
        "label": "CSR SpMM (2D 256² × 32)",
        "category": "Sparse Ops",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "C = A · B on 2D 5-pt Poisson 256² (n=65,536) × 32 RHS",
    },
    {
        "id": "csr_spgemm_2d_128",
        "label": "CSR SpGEMM (2D 128², A·A)",
        "category": "Sparse Ops",
        "metric": "time_ms",
        "unit": "ms",
        "higher_is_better": False,
        "description": "C = A · A symbolic + numeric sparse matrix product (n=16,384)",
    },
    {
        "id": "sparse_cholesky_2d_128",
        "label": "Sparse Direct Cholesky (2D 128²)",
        "category": "Sparse Direct",
        "metric": "time_ms",
        "unit": "ms",
        "higher_is_better": False,
        "description": "Supernodal SPD Cholesky numeric factorize + solve (AMD ordering, n=16,384)",
    },
    {
        "id": "pcg_jacobi_2d_256",
        "label": "Jacobi-PCG (2D 256²)",
        "category": "Iterative",
        "metric": "time_ms",
        "unit": "ms",
        "higher_is_better": False,
        "description": "Jacobi-preconditioned Conjugate Gradient (n=65,536, shift=1e-2, tol=1e-5/1e-6)",
    },
    {
        "id": "batched_gemm_4096x16",
        "label": "Batched GEMM (4096 × 16²)",
        "category": "Batched",
        "metric": "gflops",
        "unit": "GFLOP/s",
        "higher_is_better": True,
        "description": "Strided-batched 4096 × (16 × 16 × 16) dense matrix multiply",
    },
]

WORKLOAD_IDS = [w["id"] for w in WORKLOADS]

PLATFORM_META: dict[str, dict[str, str]] = {
    "nvidia": {
        "id": "nvidia",
        "label": "NVIDIA CUDA (Discrete GPU)",
        "short_label": "NVIDIA CUDA",
        "gpu_class": "discrete",
    },
    "amd": {
        "id": "amd",
        "label": "AMD Integrated (ROCm / Mesa RADV)",
        "short_label": "AMD Integrated",
        "gpu_class": "integrated",
    },
    "intel": {
        "id": "intel",
        "label": "Intel Integrated (Mesa ANV)",
        "short_label": "Intel Integrated",
        "gpu_class": "integrated",
    },
    "apple": {
        "id": "apple",
        "label": "Apple Silicon (Metal / Accelerate)",
        "short_label": "Apple Metal",
        "gpu_class": "unified",
    },
}

CONTENDER_COLORS: dict[str, str] = {
    "libresparse_cuda": "#2563eb",
    "libresparse_hip": "#dc2626",
    "libresparse_metal_native": "#0f766e",
    "libresparse_wgpu_msl": "#0891b2",
    "libresparse_wgpu_spirv": "#ea580c",
    "libresparse_wgpu_wgsl": "#9333ea",
    "native_cuda": "#76b900",
    "native_rocm": "#b91c1c",
    "native_suitesparse_cpu": "#64748b",
    "native_onemkl_gpu": "#0284c7",
    "native_mps": "#16a34a",
    "native_accelerate": "#475569",
}


def run_capture(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return -1, "", f"command not found: {cmd[0]}"


def git_sha() -> str:
    override = os.environ.get("LIBRESPARSE_GIT_SHA", "").strip()
    if override:
        return override
    rc, out, _ = run_capture(["git", "rev-parse", "--short", "HEAD"])
    return out.strip() if rc == 0 else "unknown"


def find_vulkan_icd(pattern: str) -> str | None:
    matches = sorted(glob.glob(f"/usr/share/vulkan/icd.d/{pattern}"))
    return matches[0] if matches else None


def detect_hardware(platform_id: str) -> dict[str, str]:
    gpu = "unknown"
    driver = "unknown"

    if platform_id == "nvidia":
        rc, out, _ = run_capture(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        )
        if rc == 0 and out.strip():
            parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
            if parts:
                gpu = parts[0]
            if len(parts) > 1:
                driver = f"NVIDIA {parts[1]}"
    elif platform_id == "amd":
        rc, out, _ = run_capture(["rocminfo"])
        if rc == 0:
            marketing = None
            gfx = None
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("Marketing Name:") and "Radeon" in s:
                    marketing = s.split(":", 1)[1].strip()
                elif s.startswith("Name:"):
                    val = s.split(":", 1)[1].strip()
                    if val.startswith("gfx") and gfx is None:
                        gfx = val
            if marketing and gfx:
                gpu = f"{marketing} ({gfx})"
            elif marketing or gfx:
                gpu = marketing or gfx or "AMD GPU"
        rc2, out2, _ = run_capture(["dpkg-query", "-W", "-f=${Version}", "libamdhip64-dev"])
        if rc2 == 0 and out2.strip():
            driver = f"ROCm {out2.strip()}"
        else:
            driver = "ROCm / Mesa RADV"
    elif platform_id == "intel":
        icd = find_vulkan_icd("intel_icd*.json")
        env = os.environ.copy()
        if icd:
            env["VK_DRIVER_FILES"] = icd
            env["VK_ICD_FILENAMES"] = icd
        rc, out, _ = run_capture(["vulkaninfo", "--summary"], env=env)
        if rc == 0:
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("deviceName") and "=" in s:
                    gpu = s.split("=", 1)[1].strip()
                elif s.startswith("driverInfo") and "=" in s:
                    driver = s.split("=", 1)[1].strip()
        if gpu == "unknown":
            rc_pci, out_pci, _ = run_capture(["lspci"])
            if rc_pci == 0:
                for line in out_pci.splitlines():
                    low = line.lower()
                    if "intel" in low and any(k in low for k in ("vga", "display", "3d")):
                        gpu = line.split(":", 2)[-1].strip()
                        break
        if gpu == "unknown":
            gpu = "Intel Integrated Graphics"
        if driver == "unknown":
            rc_mesa, out_mesa, _ = run_capture(
                ["dpkg-query", "-W", "-f=${Version}", "mesa-vulkan-drivers"]
            )
            driver = f"Mesa ANV {out_mesa.strip()}" if rc_mesa == 0 and out_mesa.strip() else "Mesa ANV"
    elif platform_id == "apple":
        rc, out, _ = run_capture(["system_profiler", "SPDisplaysDataType"])
        if rc == 0:
            chip = None
            cores = None
            metal_v = None
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("Chipset Model:"):
                    chip = s.split(":", 1)[1].strip()
                elif s.startswith("Total Number of Cores:"):
                    cores = s.split(":", 1)[1].strip()
                elif s.startswith("Metal Support:"):
                    metal_v = s.split(":", 1)[1].strip()
            if chip:
                gpu = f"{chip} ({cores}-core GPU)" if cores else chip
            if metal_v:
                driver = f"macOS {py_platform.mac_ver()[0]} / {metal_v}"
        if gpu == "unknown":
            gpu = "Apple Silicon GPU"

    return {
        "host": socket.gethostname(),
        "gpu": gpu,
        "os": f"{py_platform.system()} {py_platform.release()}",
        "arch": py_platform.machine(),
        "driver": driver,
        "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(),
    }


def make_uniform_table(
    workload_ids: list[str], status: str, reason: str, precisions: tuple[str, ...] = ("f32", "f64")
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        wid: {prec: {"status": status, "reason": reason} for prec in precisions}
        for wid in workload_ids
    }


def run_rust_contender(
    contender_id: str,
    label: str,
    features: str,
    extra_env: dict[str, str],
    only: list[str] | None,
    tmp_dir: Path,
    suite: str = "core",
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    out_file = tmp_dir / f"{contender_id}_{suite}.json"
    env = os.environ.copy()
    env.update(extra_env)
    env["LIBRESPARSE_BENCH_JSON"] = str(out_file)
    env["LIBRESPARSE_BENCH_CONTENDER"] = contender_id
    env["CROSS_HW_SUITE"] = suite
    if only:
        env["CROSS_HW_ONLY"] = ",".join(only)
    else:
        env.pop("CROSS_HW_ONLY", None)

    cmd = ["cargo", "bench", "--bench", "cross_hardware", "--features", features]
    meta = {
        "id": contender_id,
        "label": label,
        "kind": "libresparse",
        "execution": "gpu",
        "backend": features,
        "color": CONTENDER_COLORS.get(contender_id, "#2563eb"),
    }

    default_wids = DEEP_WORKLOAD_IDS if suite == "deep" else WORKLOAD_IDS
    wids = only if only else default_wids

    best_results: dict[str, dict[str, dict[str, Any]]] | None = None
    best_err_count = 10**9
    last_rc = -1

    for attempt in range(2):
        run_env = env.copy()
        if attempt == 1 and contender_id == "libresparse_hip" and "HSA_OVERRIDE_GFX_VERSION" in run_env:
            # CubeCL HIP uses hiprtc and can target the native APU ISA (e.g. gfx1103) directly;
            # HSA_OVERRIDE_GFX_VERSION=11.0.0 is only needed for prebuilt rocBLAS Tensile kernels.
            print(
                ">>> Retrying libresparse_hip without HSA_OVERRIDE_GFX_VERSION (native hiprtc target)...",
                flush=True,
            )
            run_env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        if out_file.exists():
            out_file.unlink()
        print(
            f"\n>>> Running {label} (suite={suite}, attempt {attempt + 1}/2): {' '.join(cmd)}",
            flush=True,
        )
        proc = subprocess.run(cmd, cwd=str(ROOT), env=run_env, check=False)
        last_rc = proc.returncode
        if out_file.exists():
            parsed = json.loads(out_file.read_text(encoding="utf-8"))["results"]
            err_count = sum(
                1
                for precs in parsed.values()
                for cell in precs.values()
                if cell.get("status") == "error"
            )
            missing = sum(
                1
                for wid in wids
                for prec in ("f32", "f64")
                if prec not in parsed.get(wid, {})
            )
            score = err_count + missing
            if score < best_err_count:
                best_err_count = score
                best_results = parsed
            if proc.returncode == 0 and score == 0:
                return meta, parsed
        if attempt == 0:
            print(
                f">>> {contender_id} (suite={suite}) exited with code {proc.returncode} or errors; "
                "retrying once after 2s cooldown...",
                flush=True,
            )
            time.sleep(2.0)

    if best_results is not None:
        reason = f"cargo bench --features {features} (suite={suite}) exited with code {last_rc}"
        for wid in wids:
            row = best_results.setdefault(wid, {})
            for prec in ("f32", "f64"):
                row.setdefault(prec, {"status": "error", "reason": reason})
        return meta, best_results

    reason = f"cargo bench --features {features} (suite={suite}) exited with code {last_rc}"
    return meta, make_uniform_table(wids, "error", reason)


def _suite_wids(only: list[str] | None, suite: str) -> list[str]:
    if only:
        return only
    return DEEP_WORKLOAD_IDS if suite == "deep" else WORKLOAD_IDS


def discover_oneapi_env() -> tuple[str | None, dict[str, str]]:
    """Locate Intel oneAPI `icpx` and capture the sourced `setvars.sh` environment if available."""
    env = os.environ.copy()
    direct = shutil.which("icpx", path=env.get("PATH", ""))
    if direct:
        return direct, env

    candidates: list[Path] = []
    if env.get("ONEAPI_ROOT"):
        candidates.append(Path(env["ONEAPI_ROOT"]) / "setvars.sh")
    candidates.extend(
        [
            Path("/opt/intel/oneapi/setvars.sh"),
            Path.home() / "intel" / "oneapi" / "setvars.sh",
            Path("/usr/local/intel/oneapi/setvars.sh"),
        ]
    )
    for setvars in candidates:
        if not setvars.is_file():
            continue
        proc = subprocess.run(
            ["bash", "-c", f'source "{setvars}" --force >/dev/null 2>&1 && env -0'],
            env=env,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            captured: dict[str, str] = {}
            for item in proc.stdout.decode("utf-8", errors="replace").split("\0"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    captured[k] = v
            icpx = shutil.which("icpx", path=captured.get("PATH", ""))
            if icpx:
                print(f">>> Discovered Intel oneAPI via {setvars} (icpx={icpx})", flush=True)
                return icpx, captured

    for fallback in (
        Path("/opt/intel/oneapi/compiler/latest/bin/icpx"),
        Path.home() / "intel" / "oneapi" / "compiler" / "latest" / "bin" / "icpx",
    ):
        if fallback.is_file():
            return str(fallback), env

    return None, env


_COMPILER_VERSION_CACHE: dict[str, str] = {}


def _compiler_version_fingerprint(compiler: str, env: dict[str, str] | None = None) -> str:
    if compiler in _COMPILER_VERSION_CACHE:
        return _COMPILER_VERSION_CACHE[compiler]
    rc, out, err = run_capture([compiler, "--version"], env=env)
    ver = (out or err).strip() if rc == 0 else "unknown"
    _COMPILER_VERSION_CACHE[compiler] = ver
    return ver


def build_cached_native_exe(
    label: str,
    exe_name: str,
    build_cmd_no_out: list[str],
    source_files: list[Path],
    tmp_dir: Path,
    env: dict[str, str] | None = None,
) -> tuple[Path | None, str | None]:
    """Compile a native C++/ObjC++ baseline binary, reusing LIBRESPARSE_NATIVE_CACHE_DIR when set."""
    cache_dir_env = os.environ.get("LIBRESPARSE_NATIVE_CACHE_DIR", "").strip()
    if cache_dir_env:
        cache_dir = Path(cache_dir_env)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        h.update(exe_name.encode("utf-8"))
        h.update(b"\0")
        h.update(_compiler_version_fingerprint(build_cmd_no_out[0], env=env).encode("utf-8"))
        for arg in build_cmd_no_out:
            h.update(b"\0")
            h.update(arg.encode("utf-8"))
        for src in source_files:
            h.update(b"\0")
            h.update(str(src.name).encode("utf-8"))
            h.update(b"\0")
            if src.exists():
                h.update(src.read_bytes())
        cached_exe = cache_dir / f"{exe_name}-{h.hexdigest()[:16]}"
        if cached_exe.is_file() and os.access(cached_exe, os.X_OK):
            print(f"\n>>> Reusing cached {label}: {cached_exe}", flush=True)
            return cached_exe, None

        tmp_exe = cache_dir / f".{cached_exe.name}.{os.getpid()}.tmp"
        build_cmd = [*build_cmd_no_out, "-o", str(tmp_exe)]
        print(f"\n>>> Building {label} (cache miss): {' '.join(build_cmd)}", flush=True)
        rc, _, err = run_capture(build_cmd, env=env)
        if rc != 0:
            tmp_exe.unlink(missing_ok=True)
            if err.strip():
                print(err, file=sys.stderr, flush=True)
            return None, err.strip().splitlines()[-1] if err.strip() else str(rc)
        os.replace(tmp_exe, cached_exe)
        return cached_exe, None

    exe = tmp_dir / exe_name
    build_cmd = [*build_cmd_no_out, "-o", str(exe)]
    print(f"\n>>> Building {label}: {' '.join(build_cmd)}", flush=True)
    rc, _, err = run_capture(build_cmd, env=env)
    if rc != 0:
        if err.strip():
            print(err, file=sys.stderr, flush=True)
        return None, err.strip().splitlines()[-1] if err.strip() else str(rc)
    return exe, None


def run_native_nvidia(
    only: list[str] | None, tmp_dir: Path, suite: str = "core"
) -> list[tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]]:
    wids = _suite_wids(only, suite)
    meta = {
        "id": "native_cuda",
        "label": "Native NVIDIA CUDA (cuBLAS/cuSPARSE/cuSOLVER/cuDSS)",
        "kind": "native",
        "execution": "gpu",
        "backend": "cuda",
        "color": CONTENDER_COLORS["native_cuda"],
    }

    cuda_roots = [
        os.environ.get("CUDA_PATH", ""),
        os.environ.get("CUDA_HOME", ""),
        str(Path.home() / ".local" / "cuda-nvvm"),
        str(Path.home() / ".local" / "cuda"),
        "/usr/local/cuda",
        "/usr",
    ]
    inc_dir = None
    lib_dir = None
    for root in cuda_roots:
        if not root:
            continue
        cand_inc = Path(root) / "include"
        if (cand_inc / "cublas_v2.h").exists() and (cand_inc / "cusparse.h").exists():
            inc_dir = str(cand_inc)
            for ld in (Path(root) / "lib64", Path(root) / "lib", Path("/usr/lib/x86_64-linux-gnu")):
                if (ld / "libcublas.so").exists() or (ld / "libcublas.so.12").exists():
                    lib_dir = str(ld)
                    break
            break

    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx or not inc_dir or not lib_dir:
        reason = (
            "NVIDIA CUDA toolkit C++ dev headers/libraries (cublas_v2.h, cusparse.h, cusolverDn.h) "
            "not installed on this host (driver-only runtime)"
        )
        print(f"\n>>> Skipping native_cuda: {reason}", flush=True)
        return [(meta, make_uniform_table(wids, "unavailable", reason))]

    has_cudss = Path("/usr/local/include/cudss.h").exists() or Path(f"{inc_dir}/cudss.h").exists()
    src_file = ROOT / "benches" / "cross_hardware_cuda_baseline.cpp"
    build_cmd_no_out = [
        cxx,
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        f"-I{inc_dir}",
        f"-L{lib_dir}",
        f"-Wl,-rpath,{lib_dir}",
        str(src_file),
        "-lcudart",
        "-lcublas",
        "-lcusparse",
        "-lcusolver",
    ]
    if has_cudss:
        build_cmd_no_out.extend(
            ["-DHAVE_CUDSS", "-I/usr/local/include", "-L/usr/local/lib", "-Wl,-rpath,/usr/local/lib", "-lcudss"]
        )

    exe, err_msg = build_cached_native_exe(
        "native_cuda",
        "cross_hardware_cuda_baseline",
        build_cmd_no_out,
        [src_file, ROOT / "benches" / "cross_hardware_common.hpp"],
        tmp_dir,
    )
    if exe is None:
        return [(meta, make_uniform_table(wids, "error", f"Failed to compile native CUDA baseline: {err_msg}"))]

    out_file = tmp_dir / f"native_cuda_{suite}.json"
    run_cmd = [str(exe), "--suite", suite, "--json", str(out_file)]
    if only:
        run_cmd.extend(["--only", ",".join(only)])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:/usr/local/lib:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    proc = subprocess.run(run_cmd, cwd=str(ROOT), env=env, check=False)
    if proc.returncode == 0 and out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        return [(meta, data["results"])]
    return [(meta, make_uniform_table(wids, "error", f"native_cuda exited with code {proc.returncode}"))]


def run_native_amd(
    only: list[str] | None, tmp_dir: Path, gpu_name: str, suite: str = "core"
) -> list[tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]]:
    wids = _suite_wids(only, suite)
    rocm_meta = {
        "id": "native_rocm",
        "label": "Native AMD ROCm (rocBLAS/rocSPARSE/rocSOLVER)",
        "kind": "native",
        "execution": "gpu",
        "backend": "rocm",
        "color": CONTENDER_COLORS["native_rocm"],
    }

    cxx = shutil.which("g++") or shutil.which("clang++")
    rocm_inc_candidates = [Path("/usr/include"), Path("/opt/rocm/include")]
    rocm_inc = next(
        (
            p
            for p in rocm_inc_candidates
            if (p / "rocblas" / "rocblas.h").exists()
            and (p / "rocsparse" / "rocsparse.h").exists()
            and (p / "rocsolver" / "rocsolver.h").exists()
        ),
        None,
    )
    if not cxx or rocm_inc is None:
        reason = "AMD ROCm C++ math dev libraries (rocBLAS, rocSPARSE, rocSOLVER) not installed on this host"
        print(f"\n>>> Skipping native_rocm: {reason}", flush=True)
        return [(rocm_meta, make_uniform_table(wids, "unavailable", reason))]

    src_file = ROOT / "benches" / "cross_hardware_rocm_baseline.cpp"
    build_cmd_no_out = [
        cxx,
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-D__HIP_PLATFORM_AMD__",
        f"-I{rocm_inc}",
        *(["-L/opt/rocm/lib"] if rocm_inc == Path("/opt/rocm/include") else []),
        str(src_file),
        "-lamdhip64",
        "-lrocblas",
        "-lrocsparse",
        "-lrocsolver",
    ]

    exe, err_msg = build_cached_native_exe(
        "native_rocm",
        "cross_hardware_rocm_baseline",
        build_cmd_no_out,
        [src_file, ROOT / "benches" / "cross_hardware_common.hpp"],
        tmp_dir,
    )
    if exe is None:
        return [(rocm_meta, make_uniform_table(wids, "error", f"Failed to compile native ROCm baseline: {err_msg}"))]

    env = os.environ.copy()
    # RDNA3 APUs (gfx1103: Radeon 760M/780M) use gfx1100 Tensile kernels in Ubuntu ROCm rocBLAS packages.
    if (
        any(tok in gpu_name for tok in ("gfx1103", "760M", "780M"))
        and "HSA_OVERRIDE_GFX_VERSION" not in env
    ):
        env["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"

    out_rocm = tmp_dir / f"native_rocm_{suite}.json"
    cmd_rocm = [str(exe), "--mode", "rocm", "--suite", suite, "--json", str(out_rocm)]
    if only:
        cmd_rocm.extend(["--only", ",".join(only)])

    last_rc = -1
    last_results: dict[str, dict[str, dict[str, Any]]] | None = None
    for attempt in range(2):
        if out_rocm.exists():
            out_rocm.unlink()
        print(f"\n>>> Running native_rocm (attempt {attempt + 1}/2): {' '.join(cmd_rocm)}", flush=True)
        proc = subprocess.run(cmd_rocm, cwd=str(ROOT), env=env, check=False)
        last_rc = proc.returncode
        if out_rocm.exists():
            parsed = json.loads(out_rocm.read_text(encoding="utf-8"))["results"]
            last_results = parsed
            has_errors = any(
                cell.get("status") == "error"
                for precs in parsed.values()
                for cell in precs.values()
            )
            if proc.returncode == 0 and not has_errors:
                return [(rocm_meta, parsed)]
        if attempt == 0:
            print(">>> native_rocm encountered a runtime error; retrying once after 2s cooldown...", flush=True)
            time.sleep(2.0)

    if last_results is not None:
        return [(rocm_meta, last_results)]
    return [
        (
            rocm_meta,
            make_uniform_table(wids, "error", f"native_rocm exited with code {last_rc}"),
        )
    ]


def run_native_intel(
    only: list[str] | None, tmp_dir: Path, suite: str = "core"
) -> list[tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]]:
    wids = _suite_wids(only, suite)
    meta = {
        "id": "native_onemkl_gpu",
        "label": "Native Intel oneMKL (SYCL / Level-Zero GPU)",
        "kind": "native",
        "execution": "gpu",
        "backend": "onemkl",
        "color": CONTENDER_COLORS["native_onemkl_gpu"],
    }

    icpx, oneapi_env = discover_oneapi_env()
    if not icpx:
        reason = (
            "Intel oneAPI Base Toolkit / oneMKL SYCL (icpx + Level-Zero) not installed on this host; "
            "note also that Intel oneMKL GPU has no GPU sparse direct solver (PARDISO is CPU-only)"
        )
        print(f"\n>>> Skipping native_onemkl_gpu: {reason}", flush=True)
        table = make_uniform_table(wids, "unavailable", reason)
        for sp_wid in ("sparse_cholesky_2d_128", "sparse_ldlt_2d_96", "sparse_lu_2d_96", "sparse_qr_2d_64"):
            if sp_wid in table:
                for prec in ("f32", "f64"):
                    table[sp_wid][prec] = {
                        "status": "unsupported",
                        "reason": "Intel oneMKL GPU (SYCL/Level-Zero) has no GPU sparse direct solver (PARDISO is CPU-only)",
                    }
        return [(meta, table)]

    src_file = ROOT / "benches" / "cross_hardware_intel_baseline.cpp"
    build_cmd_no_out = [
        icpx,
        "-fsycl",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-qmkl",
        str(src_file),
    ]
    exe, err_msg = build_cached_native_exe(
        "native_onemkl_gpu",
        "cross_hardware_intel_baseline",
        build_cmd_no_out,
        [src_file, ROOT / "benches" / "cross_hardware_common.hpp"],
        tmp_dir,
        env=oneapi_env,
    )
    if exe is None:
        return [(meta, make_uniform_table(wids, "error", f"Failed to compile Intel oneMKL SYCL baseline: {err_msg}"))]

    out_file = tmp_dir / f"native_onemkl_{suite}.json"
    run_cmd = [str(exe), "--suite", suite, "--json", str(out_file)]
    if only:
        run_cmd.extend(["--only", ",".join(only)])
    print(f"\n>>> Running native_onemkl_gpu: {' '.join(run_cmd)}", flush=True)
    proc = subprocess.run(run_cmd, cwd=str(ROOT), env=oneapi_env, check=False)
    if proc.returncode == 0 and out_file.exists():
        return [(meta, json.loads(out_file.read_text(encoding="utf-8"))["results"])]
    return [
        (
            meta,
            make_uniform_table(wids, "error", f"native_onemkl_gpu exited with code {proc.returncode}"),
        )
    ]


def run_native_apple(
    only: list[str] | None, tmp_dir: Path, suite: str = "core"
) -> list[tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]]:
    wids = _suite_wids(only, suite)
    mps_meta = {
        "id": "native_mps",
        "label": "Native Apple MPSMatrix (Metal GPU)",
        "kind": "native",
        "execution": "gpu",
        "backend": "mps",
        "color": CONTENDER_COLORS["native_mps"],
    }
    acc_meta = {
        "id": "native_accelerate",
        "label": "Native Apple Accelerate (AMX/CPU BLAS/LAPACK/Sparse)",
        "kind": "native",
        "execution": "cpu",
        "backend": "accelerate",
        "color": CONTENDER_COLORS["native_accelerate"],
    }

    clangxx = shutil.which("clang++")
    if sys.platform != "darwin" or not clangxx:
        reason = "Apple MetalPerformanceShaders and Accelerate frameworks are only available on macOS"
        return [
            (mps_meta, make_uniform_table(wids, "unavailable", reason)),
            (acc_meta, make_uniform_table(wids, "unavailable", reason)),
        ]

    src_file = ROOT / "benches" / "cross_hardware_metal_baseline.mm"
    build_cmd_no_out = [
        clangxx,
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-fobjc-arc",
        "-framework",
        "Metal",
        "-framework",
        "MetalPerformanceShaders",
        "-framework",
        "Foundation",
        "-framework",
        "Accelerate",
        str(src_file),
    ]
    exe, err_msg = build_cached_native_exe(
        "Apple Metal/Accelerate baseline",
        "cross_hardware_metal_baseline",
        build_cmd_no_out,
        [src_file, ROOT / "benches" / "cross_hardware_common.hpp"],
        tmp_dir,
    )
    if exe is None:
        reason = f"Failed to compile Apple baseline: {err_msg}"
        return [
            (mps_meta, make_uniform_table(wids, "error", reason)),
            (acc_meta, make_uniform_table(wids, "error", reason)),
        ]

    outputs: list[tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]] = []
    for mode, meta in (("mps", mps_meta), ("accelerate", acc_meta)):
        out_file = tmp_dir / f"native_{mode}_{suite}.json"
        cmd = [str(exe), "--mode", mode, "--suite", suite, "--json", str(out_file)]
        if only:
            cmd.extend(["--only", ",".join(only)])
        print(f"\n>>> Running {meta['id']}: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode == 0 and out_file.exists():
            outputs.append((meta, json.loads(out_file.read_text(encoding="utf-8"))["results"]))
        else:
            outputs.append(
                (
                    meta,
                    make_uniform_table(wids, "error", f"{meta['id']} exited with code {proc.returncode}"),
                )
            )
    return outputs


def run_suite_capture(
    platform_id: str,
    suite_name: str,
    out_path: Path,
    hw: dict[str, str],
    only: list[str] | None,
    skip_rust: bool,
    skip_native: bool,
) -> None:
    catalog = DEEP_WORKLOADS if suite_name == "deep" else WORKLOADS
    catalog_ids = DEEP_WORKLOAD_IDS if suite_name == "deep" else WORKLOAD_IDS
    wids = [w for w in only if w in catalog_ids] if only else list(catalog_ids)
    if not wids:
        print(f"Skipping suite={suite_name}: no matching workloads in --only filter", flush=True)
        return

    contenders: list[dict[str, Any]] = []
    combined_results: dict[str, dict[str, dict[str, Any]]] = {
        wid: {"f32": {}, "f64": {}} for wid in wids
    }

    def merge_contender(meta: dict[str, Any], res: dict[str, dict[str, dict[str, Any]]]) -> None:
        contenders.append(meta)
        cid = meta["id"]
        for wid in wids:
            for prec in ("f32", "f64"):
                cell = res.get(wid, {}).get(prec)
                if cell is None:
                    cell = {
                        "status": "error",
                        "reason": f"No result recorded for {cid} ({wid}, {prec})",
                    }
                combined_results[wid][prec][cid] = cell

    with tempfile.TemporaryDirectory(prefix=f"libresparse_hw_{platform_id}_{suite_name}_") as tmp:
        tmp_dir = Path(tmp)

        if not skip_rust:
            if platform_id == "nvidia":
                nv_icd = find_vulkan_icd("nvidia_icd*.json")
                vk_env = {"VK_DRIVER_FILES": nv_icd, "VK_ICD_FILENAMES": nv_icd} if nv_icd else {}
                for cid, lbl, feat, env_ext in (
                    ("libresparse_cuda", "libresparse (CUDA)", "cuda", {}),
                    ("libresparse_wgpu_spirv", "libresparse (Vulkan SPIR-V)", "wgpu-spirv", vk_env),
                    ("libresparse_wgpu_wgsl", "libresparse (WebGPU WGSL)", "wgpu", vk_env),
                ):
                    merge_contender(
                        *run_rust_contender(cid, lbl, feat, env_ext, wids if only else None, tmp_dir, suite=suite_name)
                    )
            elif platform_id == "amd":
                radv_icd = find_vulkan_icd("radeon_icd*.json")
                vk_env = (
                    {"VK_DRIVER_FILES": radv_icd, "VK_ICD_FILENAMES": radv_icd}
                    if radv_icd
                    else {}
                )
                hip_env: dict[str, str] = {}
                if "CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE" not in os.environ:
                    # cubecl-hip-sys 7.14 ships bindings up to hip_60850 (ABI-compatible with ROCm 7.x).
                    rc_hc, out_hc, _ = run_capture(["hipconfig", "--version"])
                    if rc_hc == 0 and out_hc.strip():
                        patch = out_hc.strip().split("-")[0].split(".")[-1]
                        supported_patches = {
                            "41134",
                            "42131",
                            "42133",
                            "42134",
                            "43482",
                            "43483",
                            "43484",
                            "51831",
                            "52802",
                            "53211",
                            "60850",
                        }
                        if patch not in supported_patches:
                            hip_env["CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE"] = "60850"
                if (
                    any(tok in hw["gpu"] for tok in ("gfx1103", "760M", "780M"))
                    and "HSA_OVERRIDE_GFX_VERSION" not in os.environ
                ):
                    hip_env["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
                for cid, lbl, feat, env_ext in (
                    ("libresparse_hip", "libresparse (ROCm / HIP)", "hip", hip_env),
                    ("libresparse_wgpu_spirv", "libresparse (Vulkan SPIR-V / RADV)", "wgpu-spirv", vk_env),
                    ("libresparse_wgpu_wgsl", "libresparse (WebGPU WGSL / RADV)", "wgpu", vk_env),
                ):
                    merge_contender(
                        *run_rust_contender(cid, lbl, feat, env_ext, wids if only else None, tmp_dir, suite=suite_name)
                    )
            elif platform_id == "intel":
                anv_icd = find_vulkan_icd("intel_icd*.json")
                vk_env = (
                    {"VK_DRIVER_FILES": anv_icd, "VK_ICD_FILENAMES": anv_icd} if anv_icd else {}
                )
                for cid, lbl, feat, env_ext in (
                    ("libresparse_wgpu_spirv", "libresparse (Vulkan SPIR-V / ANV)", "wgpu-spirv", vk_env),
                    ("libresparse_wgpu_wgsl", "libresparse (WebGPU WGSL / ANV)", "wgpu", vk_env),
                ):
                    merge_contender(
                        *run_rust_contender(cid, lbl, feat, env_ext, wids if only else None, tmp_dir, suite=suite_name)
                    )
            elif platform_id == "apple":
                for cid, lbl, feat in (
                    ("libresparse_metal_native", "libresparse (Metal Native)", "metal-native"),
                    ("libresparse_wgpu_msl", "libresparse (Metal wgpu-msl)", "metal"),
                    ("libresparse_wgpu_wgsl", "libresparse (WebGPU WGSL)", "webgpu"),
                ):
                    merge_contender(
                        *run_rust_contender(cid, lbl, feat, {}, wids if only else None, tmp_dir, suite=suite_name)
                    )

        # Native vendor baselines (cuBLAS/cuSPARSE/cuSOLVER/cuDSS, rocBLAS/rocSPARSE/rocSOLVER,
        # oneMKL SYCL, MPS/Accelerate) run on both core (12 workloads) and deep (99 workloads,
        # timing native-comparable BLAS/LAPACK/SpBLAS/Batched/Sparse Direct workloads and marking
        # libresparse-exclusive algorithms explicitly as unsupported).
        if suite_name in ("core", "deep") and not skip_native:
            if platform_id == "nvidia":
                for pair in run_native_nvidia(wids if only else None, tmp_dir, suite=suite_name):
                    merge_contender(*pair)
            elif platform_id == "amd":
                for pair in run_native_amd(wids if only else None, tmp_dir, hw["gpu"], suite=suite_name):
                    merge_contender(*pair)
            elif platform_id == "intel":
                for pair in run_native_intel(wids if only else None, tmp_dir, suite=suite_name):
                    merge_contender(*pair)
            elif platform_id == "apple":
                for pair in run_native_apple(wids if only else None, tmp_dir, suite=suite_name):
                    merge_contender(*pair)

    payload = {
        "schema_version": 1,
        "suite": suite_name,
        "platform": PLATFORM_META[platform_id],
        "hardware": hw,
        "workloads": [w for w in catalog if w["id"] in wids],
        "contenders": contenders,
        "results": combined_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {suite_name} platform benchmark JSON to {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        required=True,
        choices=["nvidia", "amd", "intel", "apple"],
        help="Target hardware platform profile to run",
    )
    parser.add_argument(
        "--suite",
        choices=["core", "deep", "all"],
        default="core",
        help="Benchmark suite to run: core (12 workloads + native baselines), deep (99 workloads), or all",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (for core or deep; default: benches/data/hw_<platform>[_deep].json)",
    )
    parser.add_argument(
        "--deep-output",
        type=Path,
        default=None,
        help="Output JSON path for deep suite when --suite all (default: <output_stem>_deep.json or benches/data/hw_<platform>_deep.json)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of workload IDs to run",
    )
    parser.add_argument(
        "--skip-rust",
        action="store_true",
        help="Skip libresparse Rust benchmarks (native baselines only)",
    )
    parser.add_argument(
        "--skip-native",
        action="store_true",
        help="Skip native vendor baselines (libresparse only)",
    )
    args = parser.parse_args()

    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None

    hw = detect_hardware(args.platform)
    print(f"Platform: {PLATFORM_META[args.platform]['label']} (suite={args.suite})")
    print(f"Hardware: {hw['gpu']} | {hw['driver']} | {hw['os']} ({hw['arch']}) | host={hw['host']}")

    if args.suite in ("core", "all"):
        core_out = args.output or (ROOT / "benches" / "data" / f"hw_{args.platform}.json")
        run_suite_capture(
            args.platform, "core", core_out, hw, only, args.skip_rust, args.skip_native
        )

    if args.suite in ("deep", "all"):
        if args.suite == "deep":
            deep_out = args.deep_output or args.output or (
                ROOT / "benches" / "data" / f"hw_{args.platform}_deep.json"
            )
        else:
            if args.deep_output is not None:
                deep_out = args.deep_output
            elif args.output is not None:
                deep_out = args.output.with_name(f"{args.output.stem}_deep{args.output.suffix}")
            else:
                deep_out = ROOT / "benches" / "data" / f"hw_{args.platform}_deep.json"
        run_suite_capture(
            args.platform, "deep", deep_out, hw, only, args.skip_rust, args.skip_native
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
