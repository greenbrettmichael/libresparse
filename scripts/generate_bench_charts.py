#!/usr/bin/env python3
"""Generate publication-grade static SVG benchmark figures from benches/data/*.json.

Zero external Python dependencies (stdlib only). Outputs crisp SVGs into
docs/public/figures/ for embedding in README.md and the VitePress docs site.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benches" / "data"
OUT_DIR = ROOT / "docs" / "public" / "figures"

FONT = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace'

C_BG = "#ffffff"
C_BORDER = "#e2e8f0"
C_GRID = "#e2e8f0"
C_AXIS = "#94a3b8"
C_TEXT = "#0f172a"
C_MUTED = "#475569"
C_SUB = "#64748b"

C_NATIVE = "#76b900"  # Native NVIDIA CUDA
C_CUDA = "#2563eb"  # libresparse CUDA
C_SPIRV = "#ea580c"  # libresparse Vulkan SPIR-V
C_WGSL = "#9333ea"  # libresparse WebGPU (WGSL)
C_CPU = "#64748b"  # CPU Reference
C_TEAL = "#0891b2"  # Tensor Core f16 / optimized
C_PINK = "#db2777"  # Tensor Core bf16
C_AMBER = "#d97706"  # Tensor Core tf32
C_GRAY_BAR = "#cbd5e1"  # Baseline pre-opt


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def load_json(name: str) -> dict:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(title)}">',
        f"  <title>{esc(title)}</title>",
        "  <style>",
        f"    .title {{ font: 700 16px {FONT}; fill: {C_TEXT}; }}",
        f"    .subtitle {{ font: 400 11.5px {FONT}; fill: {C_MUTED}; }}",
        f"    .panel-title {{ font: 600 13px {FONT}; fill: {C_TEXT}; }}",
        f"    .label {{ font: 500 11px {FONT}; fill: {C_TEXT}; }}",
        f"    .label-muted {{ font: 400 10.5px {FONT}; fill: {C_MUTED}; }}",
        f"    .tick {{ font: 400 10px {MONO}; fill: {C_SUB}; }}",
        f"    .val {{ font: 600 10px {MONO}; fill: {C_TEXT}; }}",
        f"    .legend {{ font: 500 11px {FONT}; fill: {C_TEXT}; }}",
        f"    .footnote {{ font: 400 10px {FONT}; fill: {C_SUB}; }}",
        "  </style>",
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{C_BG}" stroke="{C_BORDER}"/>',
        f'  <text x="24" y="30" class="title">{esc(title)}</text>',
        f'  <text x="24" y="48" class="subtitle">{esc(subtitle)}</text>',
    ]


def draw_legend(parts: list[str], x: float, y: float, items: list[tuple[str, str]]) -> None:
    cx = x
    for label, color in items:
        parts.append(f'  <rect x="{cx:.1f}" y="{y - 9:.1f}" width="11" height="11" rx="2.5" fill="{color}"/>')
        parts.append(f'  <text x="{cx + 16:.1f}" y="{y:.1f}" class="legend">{esc(label)}</text>')
        cx += 26 + len(label) * 6.5


def write_svg(name: str, parts: list[str]) -> None:
    import xml.etree.ElementTree as ET

    parts.append("</svg>")
    content = "\n".join(parts) + "\n"
    ET.fromstring(content)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    out.write_text(content, encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# 1. Headline Speedup vs Native NVIDIA Libraries
# ---------------------------------------------------------------------------
def gen_headline_speedup(bc: dict) -> None:
    rows = bc["headline_speedups"]
    w = 960
    row_h = 31
    top = 92
    bottom = 52
    h = top + len(rows) * row_h + bottom
    left = 250
    right = 900
    plot_w = right - left
    max_val = 15.0

    parts = svg_header(
        w,
        h,
        "libresparse Speedup vs Native NVIDIA CUDA Libraries (RTX 4090 Laptop)",
        "Higher is better (>1.0× beats native cuBLAS / cuSPARSE / cuSOLVER / cuDSS 0.7.0 on identical workloads)",
    )
    draw_legend(
        parts,
        24,
        74,
        [
            ("libresparse CUDA", C_CUDA),
            ("libresparse Vulkan SPIR-V", C_SPIRV),
            ("libresparse WebGPU (WGSL)", C_WGSL),
        ],
    )

    # Grid lines
    for tick in [0, 1, 2, 4, 6, 8, 10, 12, 14]:
        tx = left + (tick / max_val) * plot_w
        if tick == 1:
            parts.append(
                f'  <line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" y2="{h - bottom + 4}" stroke="{C_NATIVE}" stroke-width="1.6" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'  <text x="{tx:.1f}" y="{top - 10}" text-anchor="middle" class="tick" fill="{C_NATIVE}" style="fill:{C_NATIVE};font-weight:700">1.0× parity</text>'
            )
        else:
            parts.append(
                f'  <line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{h - bottom}" stroke="{C_GRID}" stroke-width="1"/>'
            )
        parts.append(f'  <text x="{tx:.1f}" y="{h - bottom + 16}" text-anchor="middle" class="tick">{tick}×</text>')

    for idx, r in enumerate(rows):
        ry = top + idx * row_h
        if idx % 2 == 1:
            parts.append(f'  <rect x="16" y="{ry}" width="{w - 32}" height="{row_h}" rx="4" fill="#f8fafc"/>')
        parts.append(f'  <text x="{left - 10}" y="{ry + 14}" text-anchor="end" class="label">{esc(r["label"])}</text>')
        parts.append(
            f'  <text x="{left - 10}" y="{ry + 25}" text-anchor="end" class="label-muted">{esc(r["precision"])} · vs {esc(r["native_ref"])}</text>'
        )

        series = [("cuda", C_CUDA)]
        if r.get("wgpu_spirv") is not None:
            series.append(("wgpu_spirv", C_SPIRV))
        if r.get("wgpu_wgsl") is not None:
            series.append(("wgpu_wgsl", C_WGSL))

        bar_h = 8 if len(series) <= 2 else 6.5
        gap = 2.0
        total_bh = len(series) * bar_h + (len(series) - 1) * gap
        y0 = ry + (row_h - total_bh) / 2.0
        for s_idx, (key, color) in enumerate(series):
            val = r[key]
            bw = max(2.0, (min(val, max_val) / max_val) * plot_w)
            by = y0 + s_idx * (bar_h + gap)
            parts.append(f'  <rect x="{left:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2.5" fill="{color}"/>')
            parts.append(f'  <text x="{left + bw + 5:.1f}" y="{by + bar_h - 0.5:.1f}" class="val">{val:.2f}×</text>')

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/backend_comparisons.json · NVIDIA GeForce RTX 4090 Laptop GPU (CUDA 12.8, cuDSS 0.7.0, Vulkan SPIR-V, WebGPU WGSL)</text>'
    )
    write_svg("headline_speedup_vs_cuda.svg", parts)


# ---------------------------------------------------------------------------
# 2. Dense BLAS-3 Scaling (f64) & Tensor Core GEMM (f16 / bf16 / tf32)
# ---------------------------------------------------------------------------
def gen_dense_and_tensor_core(bd: dict, tc: dict) -> None:
    w, h = 960, 420
    parts = svg_header(
        w,
        h,
        "Dense GEMM Throughput Scaling & Tensor Core Acceleration",
        "Left: f64 GEMM scaling vs native cuBLAS (256–8192) · Right: SM 8.9 CMMA Tensor Core GEMM (f32 vs TF32 / BF16 / F16)",
    )

    # --- Left panel: f64 GEMM line chart ---
    lx0, ly0, lw, lh = 68, 108, 395, 240
    parts.append(f'  <text x="{lx0}" y="82" class="panel-title">f64 GEMM Scaling (GFLOP/s, higher is better)</text>')
    draw_legend(
        parts,
        lx0,
        98,
        [("CUDA", C_CUDA), ("Vulkan SPIR-V", C_SPIRV), ("Native cuBLAS", C_NATIVE)],
    )

    gemm_f64 = next(b for b in bd["benchmarks"] if b["name"] == "gemm_scaling_f64")["series"]
    ymax_l = 800.0
    for tick in [0, 200, 400, 600, 800]:
        ty = ly0 + lh - (tick / ymax_l) * lh
        parts.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{lx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick}</text>')

    xs = [lx0 + (i / (len(gemm_f64) - 1)) * lw for i in range(len(gemm_f64))]
    for i, row in enumerate(gemm_f64):
        parts.append(f'  <text x="{xs[i]:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" class="tick">{row["n"]}</text>')
    parts.append(f'  <text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 34}" text-anchor="middle" class="label-muted">Matrix size N (N × N × N)</text>')

    for key, color, dash in [("native_cuda", C_NATIVE, "5 3"), ("wgpu_spirv", C_SPIRV, ""), ("cuda", C_CUDA, "")]:
        pts = [(xs[i], ly0 + lh - (row[key] / ymax_l) * lh) for i, row in enumerate(gemm_f64)]
        d_str = " ".join(f"{'M' if j == 0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        for px, py in pts:
            parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}" stroke="#fff" stroke-width="1"/>')

    # Endpoint callouts at N=8192
    last = gemm_f64[-1]
    gemm_sp = last["cuda"] / last["native_cuda"]
    parts.append(
        f'  <text x="{xs[-1] - 4:.1f}" y="{ly0 + lh - (last["cuda"] / ymax_l) * lh - 9:.1f}" text-anchor="end" class="val" style="fill:{C_CUDA}">{last["cuda"]:.0f} GF/s ({gemm_sp:.2f}×)</text>'
    )
    parts.append(
        f'  <text x="{xs[-1] - 4:.1f}" y="{ly0 + lh - (last["native_cuda"] / ymax_l) * lh + 14:.1f}" text-anchor="end" class="val" style="fill:{C_NATIVE}">{last["native_cuda"]:.0f} GF/s cuBLAS</text>'
    )

    # --- Right panel: Tensor Core GEMM grouped bar chart ---
    rx0, ry0, rw, rh = 540, 108, 395, 240
    parts.append(f'  <text x="{rx0}" y="82" class="panel-title">Tensor Core GEMM Throughput (TFLOP/s, SM 8.9)</text>')
    draw_legend(
        parts,
        rx0,
        98,
        [("f32", C_CUDA), ("TF32", C_AMBER), ("BF16→f32", C_PINK), ("F16→f32", C_TEAL)],
    )

    tc_names = [("dense_gemm_1024", "1024³"), ("dense_gemm_2048", "2048³"), ("dense_gemm_4096", "4096³")]
    tc_map = {b["name"]: b["metrics"] for b in tc["benchmarks"]}
    ymax_r = 100.0
    for tick in [0, 20, 40, 60, 80, 100]:
        ty = ry0 + rh - (tick / ymax_r) * rh
        parts.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0 + rw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{rx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick}</text>')

    grp_w = rw / len(tc_names)
    bar_specs = [
        ("cuda_f32_gemm_tflops", C_CUDA),
        ("cuda_tf32_gemm_mixed_tflops", C_AMBER),
        ("cuda_bf16_gemm_to_f32_tflops", C_PINK),
        ("cuda_f16_gemm_to_f32_tflops", C_TEAL),
    ]
    bw = 22
    gap = 4
    total_gw = len(bar_specs) * bw + (len(bar_specs) - 1) * gap
    for gi, (bname, label) in enumerate(tc_names):
        m = tc_map[bname]
        gx = rx0 + gi * grp_w + (grp_w - total_gw) / 2.0
        parts.append(f'  <text x="{rx0 + (gi + 0.5) * grp_w:.1f}" y="{ry0 + rh + 18}" text-anchor="middle" class="tick">{label}</text>')
        for bi, (mkey, color) in enumerate(bar_specs):
            v = m[mkey]
            bh = (v / ymax_r) * rh
            bx = gx + bi * (bw + gap)
            by = ry0 + rh - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
    m4096 = tc_map["dense_gemm_4096"]
    best_tc = max(m4096["cuda_bf16_gemm_to_f32_tflops"], m4096["cuda_f16_gemm_to_f32_tflops"])
    tc_sp = best_tc / m4096["cuda_f32_gemm_tflops"]
    parts.append(
        f'  <text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 34}" text-anchor="middle" class="label-muted">Dense GEMM shape (up to {best_tc:.1f} TFLOP/s, {tc_sp:.2f}× vs f32 at 4096³)</text>'
    )

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/blas_and_dense.json &amp; benches/data/tensor_core.json · RTX 4090 Laptop GPU (CUDA 12.8, CubeCL 0.11)</text>'
    )
    write_svg("dense_blas_and_tensor_core.svg", parts)


# ---------------------------------------------------------------------------
# 3. Out-of-L2 Memory Bandwidth (BLAS-1 & Sparse SpMV)
# ---------------------------------------------------------------------------
def gen_memory_bandwidth(bd: dict, bc: dict) -> None:
    w, h = 960, 420
    parts = svg_header(
        w,
        h,
        "Out-of-L2 Memory Bandwidth Across GPU Backends (GB/s)",
        "Left: BLAS-1 (134 MB/vector, f32) across all 4 GPU backends · Right: Out-of-L2 Sparse SpMV (20M–38M nnz, f64)",
    )
    draw_legend(
        parts,
        24,
        74,
        [
            ("Native CUDA", C_NATIVE),
            ("libresparse CUDA", C_CUDA),
            ("Vulkan SPIR-V", C_SPIRV),
            ("WebGPU (WGSL)", C_WGSL),
        ],
    )

    # Left panel: BLAS-1 f32 (has all 4 backends)
    lx0, ly0, lw, lh = 64, 118, 400, 225
    parts.append(f'  <text x="{lx0}" y="102" class="panel-title">Out-of-L2 BLAS-1 (33.55M f32, GB/s)</text>')
    blas1_f32 = next(b for b in bd["benchmarks"] if b["name"] == "blas1_out_of_l2_bandwidth")["f32"]
    ymax_l = 600.0
    for tick in [0, 150, 300, 450, 600]:
        ty = ly0 + lh - (tick / ymax_l) * lh
        parts.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{lx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick}</text>')

    keys_l = [("native_cuda", C_NATIVE), ("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV), ("wgpu_wgsl", C_WGSL)]
    gw = lw / len(blas1_f32)
    bw = 13
    gap = 2.5
    tot = len(keys_l) * bw + (len(keys_l) - 1) * gap
    for i, row in enumerate(blas1_f32):
        gx = lx0 + i * gw + (gw - tot) / 2.0
        short = row["op"].split()[0]
        parts.append(f'  <text x="{lx0 + (i + 0.5) * gw:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" class="label">{esc(short)}</text>')
        for j, (k, c) in enumerate(keys_l):
            v = row[k]
            bh = (v / ymax_l) * lh
            bx = gx + j * (bw + gap)
            parts.append(f'  <rect x="{bx:.1f}" y="{ly0 + lh - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{c}"/>')
            if j == 1:
                parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{ly0 + lh - bh - 4:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')

    # Right panel: Sparse SpMV f64 bandwidth
    rx0, ry0, rw, rh = 536, 118, 400, 225
    parts.append(f'  <text x="{rx0}" y="102" class="panel-title">Out-of-L2 Sparse SpMV (f64, GB/s)</text>')
    spmv_f64 = bc["sparse_ops_and_formats"]["spmv_bandwidth_gb_s"]["f64"]
    ymax_r = 900.0
    for tick in [0, 200, 400, 600, 800]:
        ty = ry0 + rh - (tick / ymax_r) * rh
        parts.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0 + rw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{rx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick}</text>')

    keys_r = [("native_cuda", C_NATIVE), ("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV)]
    gw = rw / len(spmv_f64)
    bw = 17
    gap = 3
    tot = len(keys_r) * bw + (len(keys_r) - 1) * gap
    short_labels = ["CSR 2D\n20M", "CSR i64\n20M", "CSR 3D\n23.5M", "BSR b=3\n18.9M", "Complex\n512²"]
    for i, row in enumerate(spmv_f64):
        gx = rx0 + i * gw + (gw - tot) / 2.0
        for li, ln in enumerate(short_labels[i].split("\n")):
            parts.append(f'  <text x="{rx0 + (i + 0.5) * gw:.1f}" y="{ry0 + rh + 16 + li * 12}" text-anchor="middle" class="label-muted">{esc(ln)}</text>')
        for j, (k, c) in enumerate(keys_r):
            v = row[k]
            bh = (v / ymax_r) * rh
            bx = gx + j * (bw + gap)
            parts.append(f'  <rect x="{bx:.1f}" y="{ry0 + rh - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{c}"/>')
            if j == 1:
                parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{ry0 + rh - bh - 4:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')

    cx_spmv_bw = next(r["cuda"] for r in spmv_f64 if "Complex" in r["op"])
    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/ · RTX 4090 Laptop VRAM bandwidth ~576 GB/s (L2-cached Complex 512² hits {cx_spmv_bw:.0f} GB/s)</text>'
    )
    write_svg("memory_bandwidth_blas1_spmv.svg", parts)


# ---------------------------------------------------------------------------
# 4. Sparse Formats SpMM Speedup vs Native cuSPARSE
# ---------------------------------------------------------------------------
def gen_sparse_formats(bc: dict) -> None:
    rows_f64 = bc["sparse_ops_and_formats"]["spmm_latency_ms"]["f64"]
    rows_f32 = bc["sparse_ops_and_formats"]["spmm_latency_ms"]["f32"]
    w, h = 960, 420
    parts = svg_header(
        w,
        h,
        "Sparse Matrix-Matrix Multiplication (SpMM) Speedup vs Native cuSPARSE 12.8",
        "CSR, BSR, SELL-C-σ, and Blocked-ELL SpMM speedup (higher is better, >1.0× beats cuSPARSE)",
    )
    draw_legend(
        parts,
        24,
        74,
        [("libresparse CUDA", C_CUDA), ("Vulkan SPIR-V", C_SPIRV), ("WebGPU (WGSL)", C_WGSL)],
    )

    def draw_panel(x0: float, title: str, rows: list[dict], max_s: float, has_wgsl: bool) -> None:
        y0, pw, ph = 112, 240, 250
        parts.append(f'  <text x="{x0}" y="98" class="panel-title">{esc(title)}</text>')
        bar_x = x0 + 160
        rh = ph / len(rows)
        for tick in ([0, 1, 2, 4, 6, 8] if max_s > 5 else [0, 1, 2, 3, 4]):
            tx = bar_x + (tick / max_s) * pw
            if tick == 1:
                parts.append(
                    f'  <line x1="{tx:.1f}" y1="{y0 - 4}" x2="{tx:.1f}" y2="{y0 + ph + 4}" stroke="{C_NATIVE}" stroke-width="1.5" stroke-dasharray="4 3"/>'
                )
            else:
                parts.append(f'  <line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0 + ph}" stroke="{C_GRID}"/>')
            parts.append(f'  <text x="{tx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="tick">{tick}×</text>')

        for i, r in enumerate(rows):
            ry = y0 + i * rh
            parts.append(f'  <text x="{bar_x - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{esc(r["op"])}</text>')
            series = [("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV)]
            if has_wgsl and r.get("wgpu_wgsl") is not None:
                series.append(("wgpu_wgsl", C_WGSL))
            bh = 10 if len(series) == 2 else 7.5
            gap = 2.0
            tot = len(series) * bh + (len(series) - 1) * gap
            sy0 = ry + (rh - tot) / 2.0
            for j, (k, c) in enumerate(series):
                sp = r["native_cuda"] / r[k]
                bw = max(2.0, (min(sp, max_s) / max_s) * pw)
                by = sy0 + j * (bh + gap)
                parts.append(f'  <rect x="{bar_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{c}"/>')
                parts.append(f'  <text x="{bar_x + bw + 4:.1f}" y="{by + bh - 0.5:.1f}" class="val">{sp:.2f}×</text>')

    draw_panel(24, "Double Precision (f64)", rows_f64, 9.0, False)
    draw_panel(496, "Single Precision (f32)", rows_f32, 4.2, True)

    bell = next(r for r in rows_f64 if r["op"] == "Blocked-ELL b=16 x 32")
    bell_cuda_sp = bell["native_cuda"] / bell["cuda"]
    bell_spirv_sp = bell["native_cuda"] / bell["wgpu_spirv"]
    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/backend_comparisons.json · Blocked-ELL b=16 K=32 reaches {bell_cuda_sp:.2f}× vs cuSPARSE BLOCKED_ELL ({bell_spirv_sp:.2f}× on Vulkan SPIR-V)</text>'
    )
    write_svg("sparse_formats_and_spmm.svg", parts)


# ---------------------------------------------------------------------------
# 5. Sparse Direct (vs cuDSS) & 1M-DOF SA-AMG / Preconditioners
# ---------------------------------------------------------------------------
def gen_sparse_direct_and_amg(bc: dict) -> None:
    w, h = 960, 430
    parts = svg_header(
        w,
        h,
        "Sparse Direct Solvers (vs cuDSS 0.7.0) & 1M-DOF AMG / Preconditioned Solves",
        "Left: SparseCholesky & SparseLdlt factorization speedup vs cuDSS · Right: Total iterative solve time (ms, log scale, lower is better)",
    )
    draw_legend(
        parts,
        24,
        74,
        [
            ("Native cuDSS / cuSPARSE", C_NATIVE),
            ("libresparse CUDA", C_CUDA),
            ("Vulkan SPIR-V", C_SPIRV),
            ("WebGPU (WGSL)", C_WGSL),
        ],
    )

    # Left panel: f32 Sparse Direct speedup vs cuDSS 0.7.0
    sd_f32 = bc["sparse_direct_and_preconditioners"]["sparse_direct_factor_ms"]["f32"]
    lx0, ly0, lw, lh = 178, 114, 245, 250
    parts.append(f'  <text x="24" y="100" class="panel-title">Sparse Direct Factor Speedup vs cuDSS (f32)</text>')
    max_s = 1.75
    for tick in [0.0, 0.5, 1.0, 1.5]:
        tx = lx0 + (tick / max_s) * lw
        if tick == 1.0:
            parts.append(
                f'  <line x1="{tx:.1f}" y1="{ly0 - 4}" x2="{tx:.1f}" y2="{ly0 + lh + 4}" stroke="{C_NATIVE}" stroke-width="1.6" stroke-dasharray="4 3"/>'
            )
        else:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ly0}" x2="{tx:.1f}" y2="{ly0 + lh}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" class="tick">{tick:.1f}×</text>')

    rh = lh / len(sd_f32)
    short_sd = ["Cholesky 2D 500²", "Cholesky 3D 32³", "Cholesky 3D 40³", "LDL^T 2D 200²", "LDL^T 3D 24³"]
    for i, r in enumerate(sd_f32):
        ry = ly0 + i * rh
        parts.append(f'  <text x="{lx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{short_sd[i]}</text>')
        for j, (k, c) in enumerate([("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV), ("wgpu_wgsl", C_WGSL)]):
            sp = r["native_cuda"] / r[k]
            bw = (min(sp, max_s) / max_s) * lw
            by = ry + 6 + j * 11
            parts.append(f'  <rect x="{lx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="2.5" fill="{c}"/>')
            parts.append(f'  <text x="{lx0 + bw + 4:.1f}" y="{by + 8:.1f}" class="val">{sp:.2f}×</text>')

    # Right panel: 1M-DOF SA-AMG & Preconditioners (f64, log10 ms, lower is better)
    amg_f64 = bc["sparse_direct_and_preconditioners"]["amg_and_precond_solve_ms"]["f64"]
    rx0, ry0, rw, rh_tot = 656, 114, 260, 250
    parts.append(f'  <text x="488" y="100" class="panel-title">Large-Scale Preconditioned Solve Time (f64, ms, log)</text>')
    min_log, max_log = 1.0, 4.3  # 10 ms .. 20,000 ms
    for val, lbl in [(10, "10"), (100, "100"), (1000, "1,000"), (10000, "10,000 ms")]:
        t = (math.log10(val) - min_log) / (max_log - min_log)
        tx = rx0 + t * rw
        parts.append(f'  <line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh_tot}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ry0 + rh_tot + 16}" text-anchor="middle" class="tick">{lbl}</text>')

    rh = rh_tot / len(amg_f64)
    short_amg = ["SA-AMG 2D 1024²", "SA-AMG 3D 80³", "ParIC(0) 2D 512²", "SPAI 2D 1024²", "AINV 2D CD 512²"]
    for i, r in enumerate(amg_f64):
        ry = ry0 + i * rh
        parts.append(f'  <text x="{rx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{short_amg[i]}</text>')
        entries = [
            (r["native_cusparse_ic0_pcg"], C_NATIVE),
            (r["cuda"], C_CUDA),
            (r["wgpu_spirv"], C_SPIRV),
        ]
        for j, (ms, c) in enumerate(entries):
            t = max(0.03, (math.log10(max(ms, 10.0)) - min_log) / (max_log - min_log))
            bw = min(1.0, t) * rw
            by = ry + 6 + j * 11
            parts.append(f'  <rect x="{rx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="2.5" fill="{c}"/>')
            lbl = f"{ms:.0f} ms" if ms >= 100 else f"{ms:.1f} ms"
            parts.append(f'  <text x="{rx0 + bw + 4:.1f}" y="{by + 8:.1f}" class="val">{lbl}</text>')

    amg_2d_sp = amg_f64[0]["native_cusparse_ic0_pcg"] / amg_f64[0]["cuda"]
    amg_3d_sp = amg_f64[1]["native_cudss_fac_slv"] / amg_f64[1]["cuda"]
    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/ · SA-AMG beats cuSPARSE IC(0)-PCG by {amg_2d_sp:.0f}× on 2D 1024² (1.05M DOFs) &amp; cuDSS by {amg_3d_sp:.1f}× on 3D 80³</text>'
    )
    write_svg("sparse_direct_and_amg.svg", parts)


# ---------------------------------------------------------------------------
# 6. Complex Arithmetic & Strided-Batched Speedup
# ---------------------------------------------------------------------------
def gen_complex_and_batched(bc: dict, bd: dict) -> None:
    w, h = 960, 420
    parts = svg_header(
        w,
        h,
        "Complex Arithmetic (4096²) & Strided-Batched (Bundle Adjustment) Speedup vs Native CUDA",
        "Left: Split-SoA Complex<f64> ops vs cuBLAS / cuSPARSE / cuSOLVER · Right: Strided-Batched f64 ops vs cuBLAS / cuSOLVER",
    )
    draw_legend(parts, 24, 74, [("libresparse CUDA", C_CUDA), ("libresparse Vulkan SPIR-V", C_SPIRV)])

    # Left panel: Complex f64
    cx_rows = bc["complex_scaled_ms"]["f64"]
    lx0, ly0, lw, lh = 166, 114, 250, 250
    parts.append(f'  <text x="24" y="100" class="panel-title">Complex&lt;f64&gt; Speedup vs Native CUDA</text>')
    max_l = 3.2
    for tick in [0, 1, 2, 3]:
        tx = lx0 + (tick / max_l) * lw
        if tick == 1:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ly0 - 4}" x2="{tx:.1f}" y2="{ly0 + lh + 4}" stroke="{C_NATIVE}" stroke-width="1.6" stroke-dasharray="4 3"/>')
        else:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ly0}" x2="{tx:.1f}" y2="{ly0 + lh}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" class="tick">{tick}×</text>')

    rh = lh / len(cx_rows)
    for i, r in enumerate(cx_rows):
        ry = ly0 + i * rh
        parts.append(f'  <text x="{lx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{esc(r["op"])}</text>')
        for j, (k, c) in enumerate([("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV)]):
            sp = r["native_cuda"] / r[k]
            bw = (min(sp, max_l) / max_l) * lw
            by = ry + 6 + j * 11
            parts.append(f'  <rect x="{lx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="2.5" fill="{c}"/>')
            parts.append(f'  <text x="{lx0 + bw + 4:.1f}" y="{by + 8:.1f}" class="val">{sp:.2f}×</text>')

    # Right panel: Strided-Batched f64
    bat_rows = next(b for b in bd["benchmarks"] if b["name"] == "strided_batched_bundle_adjustment")["f64"]
    rx0, ry0, rw, rh_tot = 640, 114, 265, 250
    parts.append(f'  <text x="492" y="100" class="panel-title">Strided-Batched f64 Speedup vs cuBLAS/cuSOLVER</text>')
    max_r = 9.0
    for tick in [0, 1, 2, 4, 6, 8]:
        tx = rx0 + (tick / max_r) * rw
        if tick == 1:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ry0 - 4}" x2="{tx:.1f}" y2="{ry0 + rh_tot + 4}" stroke="{C_NATIVE}" stroke-width="1.6" stroke-dasharray="4 3"/>')
        else:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh_tot}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ry0 + rh_tot + 16}" text-anchor="middle" class="tick">{tick}×</text>')

    rh = rh_tot / len(bat_rows)
    for i, r in enumerate(bat_rows):
        ry = ry0 + i * rh
        parts.append(f'  <text x="{rx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{esc(r["op"])}</text>')
        for j, (k, c) in enumerate([("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV)]):
            sp = r["native_cuda"] / r[k]
            bw = (min(sp, max_r) / max_r) * rw
            by = ry + 6 + j * 11
            parts.append(f'  <rect x="{rx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="2.5" fill="{c}"/>')
            parts.append(f'  <text x="{rx0 + bw + 4:.1f}" y="{by + 8:.1f}" class="val">{sp:.2f}×</text>')

    zgemm_sp = cx_rows[0]["native_cuda"] / cx_rows[0]["cuda"]
    zspmm_sp = cx_rows[-1]["native_cuda"] / cx_rows[-1]["cuda"]
    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/ · Split-SoA Complex zgemm reaches {zgemm_sp:.2f}× cuBLAS &amp; zcsr_spmm hits {zspmm_sp:.2f}× cuSPARSE</text>'
    )
    write_svg("complex_and_batched.svg", parts)


# ---------------------------------------------------------------------------
# 7. Multi-GPU 4× A100-SXM4-80GB NVLink Scaling
# ---------------------------------------------------------------------------
def gen_multi_gpu_a100(dist: dict) -> None:
    w, h = 960, 420
    parts = svg_header(
        w,
        h,
        "Multi-GPU Scaling on 4× NVIDIA A100-SXM4-80GB (NV12 Full NVLink P2P Mesh)",
        "Left: 2D 512² Distributed PCG (BJ-IC0) strong scaling (P = 1, 2, 4) · Right: Async NVLink P2P + Forward-Only Schur speedup vs baseline",
    )

    # Left panel: PCG wall-clock time & strong scaling speedup
    pcg = next(b for b in dist["benchmarks"] if b["name"] == "dist_pcg_bj_ic0_2d_512")["scaling"]
    lx0, ly0, lw, lh = 72, 114, 385, 235
    parts.append(f'  <text x="{lx0}" y="86" class="panel-title">Distributed PCG (2D 512², N=262K, f64)</text>')
    draw_legend(parts, lx0, 102, [("Baseline (ms)", C_GRAY_BAR), ("Optimized Async P2P (ms)", C_CUDA)])

    ymax_l = 180.0
    for tick in [0, 40, 80, 120, 160]:
        ty = ly0 + lh - (tick / ymax_l) * lh
        parts.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{lx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick} ms</text>')

    gw = lw / len(pcg)
    bw = 36
    gap = 8
    tot = 2 * bw + gap
    for i, r in enumerate(pcg):
        gx = lx0 + i * gw + (gw - tot) / 2.0
        parts.append(f'  <text x="{lx0 + (i + 0.5) * gw:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" class="label">P = {r["ranks"]} A100{"s" if r["ranks"] > 1 else ""}</text>')
        parts.append(f'  <text x="{lx0 + (i + 0.5) * gw:.1f}" y="{ly0 + lh + 32}" text-anchor="middle" class="label-muted">{r["iters"]} it · {r["speedup_vs_p1"]:.2f}× ({r["per_iter_speedup"]:.2f}×/it)</text>')
        for j, (k, c) in enumerate([("baseline_ms", C_GRAY_BAR), ("optimized_ms", C_CUDA)]):
            v = r[k]
            bh = (v / ymax_l) * lh
            bx = gx + j * (bw + gap)
            parts.append(f'  <rect x="{bx:.1f}" y="{ly0 + lh - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{c}"/>')
            parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{ly0 + lh - bh - 5:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')

    # Right panel: Optimization speedups on P=2 and P=4 workloads
    rx0, ry0, rw, rh_tot = 678, 114, 245, 235
    parts.append(f'  <text x="504" y="86" class="panel-title">NVLink P2P &amp; Schur Opt Gains (Speedup)</text>')
    draw_legend(parts, 504, 102, [("Optimized vs Baseline (higher is better)", C_TEAL)])

    opt_items = [
        ("2D 256² Chol Factor (P=2)", 288.3 / 61.0),
        ("3D 32³ Chol Factor (P=2)", 782.7 / 441.9),
        ("3D 32³ Chol Solve (P=4)", 75.25 / 44.55),
        ("2D 1024² SpMV (P=4)", 0.410 / 0.256),
        ("2D 512² PCG (P=4)", 103.53 / 82.04),
        ("2D 1024² SpMM K=16 (P=4)", 0.525 / 0.425),
    ]
    max_r = 5.2
    for tick in [0, 1, 2, 3, 4, 5]:
        tx = rx0 + (tick / max_r) * rw
        if tick == 1:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ry0 - 4}" x2="{tx:.1f}" y2="{ry0 + rh_tot + 4}" stroke="{C_AXIS}" stroke-width="1.3" stroke-dasharray="4 3"/>')
        else:
            parts.append(f'  <line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh_tot}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ry0 + rh_tot + 18}" text-anchor="middle" class="tick">{tick}×</text>')

    rh = rh_tot / len(opt_items)
    for i, (lbl, sp) in enumerate(opt_items):
        ry = ry0 + i * rh
        parts.append(f'  <text x="{rx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{esc(lbl)}</text>')
        bw = (sp / max_r) * rw
        by = ry + (rh - 16) / 2.0
        parts.append(f'  <rect x="{rx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="16" rx="3" fill="{C_TEAL}"/>')
        parts.append(f'  <text x="{rx0 + bw + 5:.1f}" y="{by + 12:.1f}" class="val">{sp:.2f}×</text>')

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/distributed.json · 4× NVIDIA A100-SXM4-80GB (NV12 P2P, CUDA 12.8.93) · Verified with mpirun -np 2 &amp; -np 4</text>'
    )
    write_svg("multi_gpu_a100_scaling.svg", parts)


# ---------------------------------------------------------------------------
# 8. Matrix Functions, Control & Optimization vs Native CUDA
# ---------------------------------------------------------------------------
def gen_matfun_and_opt(bc: dict) -> None:
    all_f64 = bc["matfun_control_and_opt_ms"]["f64"]
    rows = [r for r in all_f64 if "+AMG" not in r["op"]]
    amg_row = next(r for r in all_f64 if "+AMG" in r["op"])
    amg_sp = amg_row["native_cuda"] / amg_row["cuda"]
    amg_spirv_sp = amg_row["native_cuda"] / amg_row["wgpu_spirv"]
    w = 960
    row_h = 33
    top = 92
    bottom = 52
    h = top + len(rows) * row_h + bottom
    left = 232
    right = 900
    plot_w = right - left
    max_val = 4.5

    parts = svg_header(
        w,
        h,
        "Matrix Functions, Control & Optimization Speedup vs Native CUDA 12.8 (f64)",
        f"Higher is better (>1.0× beats native cuBLAS / cuSOLVER / cuDSS 0.7.0; JFNK+AMG reaches {amg_sp:.1f}× CUDA / {amg_spirv_sp:.1f}× SPIR-V)",
    )
    draw_legend(parts, 24, 74, [("libresparse CUDA", C_CUDA), ("libresparse Vulkan SPIR-V", C_SPIRV)])

    for tick in [0, 1, 2, 3, 4]:
        tx = left + (tick / max_val) * plot_w
        if tick == 1:
            parts.append(
                f'  <line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" y2="{h - bottom + 4}" stroke="{C_NATIVE}" stroke-width="1.6" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'  <text x="{tx:.1f}" y="{top - 10}" text-anchor="middle" class="tick" style="fill:{C_NATIVE};font-weight:700">1.0× parity</text>'
            )
        else:
            parts.append(f'  <line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{h - bottom}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{h - bottom + 16}" text-anchor="middle" class="tick">{tick}×</text>')

    for idx, r in enumerate(rows):
        ry = top + idx * row_h
        if idx % 2 == 1:
            parts.append(f'  <rect x="16" y="{ry}" width="{w - 32}" height="{row_h}" rx="4" fill="#f8fafc"/>')
        parts.append(f'  <text x="{left - 10}" y="{ry + 20}" text-anchor="end" class="label">{esc(r["op"])}</text>')
        for j, (k, c) in enumerate([("cuda", C_CUDA), ("wgpu_spirv", C_SPIRV)]):
            sp = r["native_cuda"] / r[k]
            bw = max(2.0, (min(sp, max_val) / max_val) * plot_w)
            by = ry + 6 + j * 11
            parts.append(f'  <rect x="{left:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="2.5" fill="{c}"/>')
            parts.append(f'  <text x="{left + bw + 5:.1f}" y="{by + 8:.1f}" class="val">{sp:.2f}×</text>')

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/backend_comparisons.json · NVIDIA GeForce RTX 4090 Laptop GPU (CUDA 12.8, cuDSS 0.7.0, Vulkan SPIR-V)</text>'
    )
    write_svg("matrix_functions_and_opt.svg", parts)


# ---------------------------------------------------------------------------
# 9. Deep Solvers Cross-Backend (Tensor Core, Nyström, ID/CUR, Tensor, Trace)
# ---------------------------------------------------------------------------
def gen_deep_solvers_cross_backend(tc: dict, nys: dict, idc: dict, ten: dict, trc: dict) -> None:
    w, h = 960, 440
    parts = svg_header(
        w,
        h,
        "Cross-Backend Deep Solvers: Tensor Cores, Nyström, ID/CUR, Tensors & Trace",
        "Left: 4096³ Tensor Core / Cooperative Matrix GEMM (TFLOP/s) · Right: Deep solver f32 latency across CUDA, Vulkan SPIR-V & WebGPU WGSL",
    )
    draw_legend(
        parts,
        24,
        74,
        [("libresparse CUDA", C_CUDA), ("Vulkan SPIR-V", C_SPIRV), ("WebGPU (WGSL)", C_WGSL)],
    )

    # Left panel: 4096^3 GEMM across CUDA / SPIR-V / WGSL
    g4096 = next(b for b in tc["benchmarks"] if b["name"] == "dense_gemm_4096")["metrics"]
    lx0, ly0, lw, lh = 64, 118, 385, 240
    parts.append(f'  <text x="{lx0}" y="102" class="panel-title">4096³ Tensor Core / CoopMat GEMM (TFLOP/s)</text>')
    ymax_l = 100.0
    for tick in [0, 20, 40, 60, 80, 100]:
        ty = ly0 + lh - (tick / ymax_l) * lh
        parts.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{lx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{tick}</text>')

    groups = [
        ("f32 SIMT", g4096["cuda_f32_gemm_tflops"], g4096["wgpu_spirv_f32_gemm_tflops"], g4096["wgpu_wgsl_f32_gemm_tflops"]),
        ("F16→f32", g4096["cuda_f16_gemm_to_f32_tflops"], g4096["wgpu_spirv_f16_gemm_to_f32_tflops"], g4096["wgpu_wgsl_f16_gemm_to_f32_tflops"]),
        ("F16→f16", g4096["cuda_f16_gemm_to_f16_tflops"], g4096["wgpu_spirv_f16_gemm_to_f16_tflops"], g4096["wgpu_wgsl_f16_gemm_to_f16_tflops"]),
        ("BF16→f32", g4096["cuda_bf16_gemm_to_f32_tflops"], g4096["wgpu_spirv_bf16_gemm_to_f32_tflops"], g4096["wgpu_wgsl_bf16_gemm_mixed_tflops"]),
    ]
    gw = lw / len(groups)
    bw = 22
    gap = 4
    tot = 3 * bw + 2 * gap
    for i, (lbl, vc, vs, vw) in enumerate(groups):
        gx = lx0 + i * gw + (gw - tot) / 2.0
        parts.append(f'  <text x="{lx0 + (i + 0.5) * gw:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" class="label">{esc(lbl)}</text>')
        for j, (v, c) in enumerate([(vc, C_CUDA), (vs, C_SPIRV), (vw, C_WGSL)]):
            bh = (v / ymax_l) * lh
            bx = gx + j * (bw + gap)
            by = ly0 + lh - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{c}"/>')
            parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')

    # Right panel: Deep Solvers f32 latency (ms, lower is better)
    nys4 = next(b for b in nys["benchmarks"] if b["name"] == "rbf_krr_n4096")["metrics"]
    id2 = next(b for b in idc["benchmarks"] if b["name"] == "rbf_2048x2048_k64")["metrics"]
    t128 = next(b for b in ten["benchmarks"] if b["name"] == "tensor_3d_128x128x128")["metrics"]
    tt32 = next(b for b in ten["benchmarks"] if b["name"] == "tt_smooth_4d_32x32x32x32")["metrics"]
    tr3d = next(b for b in trc["benchmarks"] if b["name"] == "laplacian_3d_24x24x24_csr")["metrics"]

    deep_rows = [
        ("Nyström-PCG 4096²", nys4["cuda_f32_gaussian_total_ms"], nys4["wgpu_spirv_f32_gaussian_total_ms"], nys4["wgpu_wgsl_f32_gaussian_total_ms"]),
        ("Rand ID 2048² (k=64)", id2["cuda_f32_id_rand_q2_col_ms"], id2["wgpu_spirv_f32_id_rand_q2_col_ms"], id2["wgpu_wgsl_f32_id_rand_q2_col_ms"]),
        ("Rand CUR 2048² (LS)", id2["cuda_f32_cur_rand_q2_ls_ms"], id2["wgpu_spirv_f32_cur_rand_q2_ls_ms"], id2["wgpu_wgsl_f32_cur_rand_q2_ls_ms"]),
        ("ST-HOSVD 128³ (rSVD)", t128["cuda_f32_hosvd_rsvd_r8_ms"], t128["wgpu_spirv_f32_hosvd_rsvd_r8_ms"], t128["wgpu_wgsl_f32_hosvd_rsvd_r8_ms"]),
        ("CP-ALS 128³ (20 swp)", t128["cuda_f32_cp_als_20sweeps_r8_ms"], t128["wgpu_spirv_f32_cp_als_20sweeps_r8_ms"], t128["wgpu_wgsl_f32_cp_als_20sweeps_r8_ms"]),
        ("4D 32⁴ TT-SVD", tt32["cuda_f32_tt_svd_tol1e4_ms"], tt32["wgpu_spirv_f32_tt_svd_tol1e4_ms"], tt32["wgpu_wgsl_f32_tt_svd_tol1e4_ms"]),
        ("SLQ logdet 3D 24³", tr3d["cuda_f32_hutchpp_slq_logdet_ms"], tr3d["wgpu_spirv_f32_hutchpp_slq_logdet_ms"], tr3d["wgpu_wgsl_f32_hutchpp_slq_logdet_ms"]),
    ]

    rx0, ry0, rw, rh_tot = 640, 118, 255, 255
    parts.append(f'  <text x="488" y="102" class="panel-title">Deep Solvers Cross-Backend Latency (f32, ms, lower is better)</text>')
    max_ms = 30.0
    for tick in [0, 5, 10, 15, 20, 25, 30]:
        tx = rx0 + (tick / max_ms) * rw
        parts.append(f'  <line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh_tot}" stroke="{C_GRID}"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{ry0 + rh_tot + 16}" text-anchor="middle" class="tick">{tick} ms</text>')

    rh = rh_tot / len(deep_rows)
    for i, (lbl, vc, vs, vw) in enumerate(deep_rows):
        ry = ry0 + i * rh
        parts.append(f'  <text x="{rx0 - 8}" y="{ry + rh / 2 + 4:.1f}" text-anchor="end" class="label">{esc(lbl)}</text>')
        for j, (v, c) in enumerate([(vc, C_CUDA), (vs, C_SPIRV), (vw, C_WGSL)]):
            bw_bar = max(2.0, (min(v, max_ms) / max_ms) * rw)
            by = ry + 4 + j * 9.5
            parts.append(f'  <rect x="{rx0:.1f}" y="{by:.1f}" width="{bw_bar:.1f}" height="7.5" rx="2" fill="{c}"/>')
            parts.append(f'  <text x="{rx0 + bw_bar + 4:.1f}" y="{by + 6.8:.1f}" class="val">{v:.1f}</text>')

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/{{tensor_core,nystrom,id_cur,tensor,trace}}.json · RTX 4090 Laptop GPU (CUDA 12.8 CMMA, Vulkan SPIR-V CoopMat, WebGPU WGSL)</text>'
    )
    write_svg("deep_solvers_cross_backend.svg", parts)


def gen_cross_hardware_overview() -> None:
    chw_path = DATA_DIR / "cross_hardware.json"
    if not chw_path.exists():
        return
    chw = load_json("cross_hardware.json")
    platforms = chw.get("platforms", {})
    order = [p for p in chw.get("platform_order", list(platforms.keys())) if p in platforms]
    if not order:
        return

    workloads = chw.get("workloads", [])
    total_w = max(1, len(workloads))

    w = 960
    h = 370
    parts = svg_header(
        w,
        h,
        "Cross-Hardware Workload Coverage & GPU Capability Matrix (12 Standardized Workloads)",
        "Left: f32 GPU workload coverage (libresparse vs native vendor GPU libraries) · Right: f64 GPU coverage & explicit capability gaps",
    )
    draw_legend(
        parts,
        24,
        74,
        [
            ("libresparse GPU (best backend)", C_CUDA),
            ("Native Vendor GPU Library", C_NATIVE),
            ("Unsupported / Unavailable gap", C_GRAY_BAR),
        ],
    )

    def count_gpu_ok(pid: str, kind: str, prec: str) -> tuple[int, str]:
        pdata = platforms[pid]
        contenders = [
            c for c in pdata.get("contenders", [])
            if c.get("kind") == kind and c.get("execution") == "gpu"
        ]
        ok = 0
        unavail = 0
        for wd in workloads:
            row = pdata.get("results", {}).get(wd["id"], {}).get(prec, {})
            if any(row.get(c["id"], {}).get("status") == "ok" for c in contenders):
                ok += 1
            elif contenders and all(
                row.get(c["id"], {}).get("status") == "unavailable" for c in contenders
            ):
                unavail += 1
        if ok == 0 and unavail == total_w:
            note = "SDK unavailable"
        elif ok == 0:
            note = "Unsupported"
        else:
            note = f"{ok}/{total_w}"
        return ok, note

    for panel_idx, (prec, x0) in enumerate((("f32", 165), ("f64", 625))):
        pw = 285
        y0 = 112
        panel_title = (
            "Single-Precision (f32) GPU Coverage"
            if prec == "f32"
            else "Double-Precision (f64) GPU Coverage"
        )
        parts.append(f'  <text x="{x0 - 135}" y="98" class="panel-title">{esc(panel_title)}</text>')
        for tick in (0, 3, 6, 9, 12):
            tx = x0 + (tick / total_w) * pw
            parts.append(f'  <line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0 + len(order) * 52}" stroke="{C_GRID}"/>')
            parts.append(f'  <text x="{tx:.1f}" y="{y0 + len(order) * 52 + 16}" text-anchor="middle" class="tick">{tick}/{total_w}</text>')

        for i, pid in enumerate(order):
            pdata = platforms[pid]
            ry = y0 + i * 52
            if i % 2 == 1:
                parts.append(f'  <rect x="{x0 - 140}" y="{ry}" width="{pw + 175}" height="46" rx="4" fill="#f8fafc"/>')
            parts.append(f'  <text x="{x0 - 8}" y="{ry + 18}" text-anchor="end" class="label">{esc(pdata.get("short_label", pid))}</text>')
            gpu_short = pdata.get("hardware", {}).get("gpu", "")
            if len(gpu_short) > 22:
                gpu_short = gpu_short[:21] + "…"
            parts.append(f'  <text x="{x0 - 8}" y="{ry + 32}" text-anchor="end" class="label-muted">{esc(gpu_short)}</text>')

            l_ok, l_note = count_gpu_ok(pid, "libresparse", prec)
            n_ok, n_note = count_gpu_ok(pid, "native", prec)

            for bar_i, (cnt, note, col) in enumerate(((l_ok, l_note, C_CUDA), (n_ok, n_note, C_NATIVE))):
                by = ry + 7 + bar_i * 18
                parts.append(f'  <rect x="{x0}" y="{by}" width="{pw}" height="12" rx="3" fill="#f1f5f9"/>')
                if cnt > 0:
                    bw = max(4.0, (cnt / total_w) * pw)
                    parts.append(f'  <rect x="{x0}" y="{by}" width="{bw:.1f}" height="12" rx="3" fill="{col}"/>')
                    parts.append(f'  <text x="{x0 + bw + 5:.1f}" y="{by + 10}" class="val">{esc(note)}</text>')
                else:
                    parts.append(f'  <text x="{x0 + 6}" y="{by + 10}" class="label-muted">{esc(note)}</text>')

    parts.append(
        f'  <text x="24" y="{h - 14}" class="footnote">Source: benches/data/cross_hardware.json · Generated {esc(chw.get("generated_at", ""))} · Unsupported &amp; unavailable native options explicitly recorded</text>'
    )
    write_svg("cross_hardware_overview.svg", parts)


TOP5_METHODS: list[dict] = [
    {
        "id": "dense_gemm_2048",
        "title": "Dense GEMM",
        "spec": "2048 × 2048 BLAS-3",
        "metric": "gflops",
        "unit": "GF/s",
        "higher_is_better": True,
    },
    {
        "id": "dense_cholesky_2048",
        "title": "Dense Cholesky",
        "spec": "2048 × 2048 SPD solve",
        "metric": "gflops",
        "unit": "GF/s",
        "higher_is_better": True,
    },
    {
        "id": "csr_spmv_3d_80",
        "title": "Sparse CSR SpMV",
        "spec": "3D 80³ Poisson (512k rows)",
        "metric": "gb_s",
        "unit": "GB/s",
        "higher_is_better": True,
    },
    {
        "id": "sparse_cholesky_2d_128",
        "title": "Sparse Direct Cholesky",
        "spec": "2D 128² SPD factor + solve",
        "metric": "time_ms",
        "unit": "ms",
        "higher_is_better": False,
    },
    {
        "id": "pcg_jacobi_2d_256",
        "title": "Iterative Jacobi-PCG",
        "spec": "2D 256² Poisson (65.5k DOFs)",
        "metric": "time_ms",
        "unit": "ms",
        "higher_is_better": False,
    },
]

SHORT_CONTENDER_LABELS: dict[str, str] = {
    "libresparse_cuda": "libresparse CUDA",
    "libresparse_hip": "libresparse ROCm/HIP",
    "libresparse_metal_native": "libresparse Metal Native",
    "libresparse_wgpu_msl": "libresparse Metal (wgpu-msl)",
    "libresparse_wgpu_spirv": "libresparse Vulkan SPIR-V",
    "libresparse_wgpu_wgsl": "libresparse WebGPU WGSL",
    "native_cuda": "Native CUDA",
    "native_rocm": "Native ROCm",
    "native_suitesparse_cpu": "SuiteSparse CHOLMOD (CPU)",
    "native_onemkl_gpu": "Native Intel oneMKL (GPU)",
    "native_mps": "Native Apple MPSMatrix (GPU)",
    "native_accelerate": "Native Apple Accelerate (CPU)",
}

PLATFORM_ACCENT: dict[str, str] = {
    "nvidia": "#76b900",
    "amd": "#dc2626",
    "intel": "#0071c5",
    "apple": "#111827",
}

PLATFORM_FILE_NAMES: dict[str, str] = {
    "nvidia": "device_nvidia.svg",
    "amd": "device_amd.svg",
    "intel": "device_intel.svg",
    "apple": "device_apple.svg",
}


def _short_reason(reason: str, max_len: int = 58) -> str:
    r = reason.strip()
    replacements = [
        ("NVIDIA CUDA toolkit C++ dev headers/libraries (cublas_v2.h, cusparse.h, cusolverDn.h) not installed on this host (driver-only runtime)",
         "CUDA C++ dev headers not installed (driver-only host)"),
        ("Intel oneAPI Base Toolkit / oneMKL SYCL (icpx + Level-Zero) not installed on this host; note also that Intel oneMKL GPU has no GPU sparse direct solver (PARDISO is CPU-only)",
         "Intel oneAPI SYCL (icpx) not installed on host"),
        ("Intel oneMKL GPU (SYCL/Level-Zero) has no GPU sparse direct Cholesky/LDLT solver (PARDISO is CPU-only)",
         "oneMKL GPU has no sparse direct solver (CPU-only PARDISO)"),
        ("AMD ROCm has no native GPU sparse direct Cholesky/LDLT solver (no cuDSS equivalent)",
         "ROCm has no native GPU sparse direct Cholesky solver"),
        ("SuiteSparse CHOLMOD is a CPU sparse direct Cholesky solver only",
         "SuiteSparse CHOLMOD is sparse Cholesky (CPU f64) only"),
        ("Apple Metal / MPSMatrix has no GPU sparse matrix (CSR/BSR) SpMV API",
         "MPSMatrix has no GPU sparse SpMV API"),
        ("Apple Metal / MPSMatrix has no GPU sparse direct solver (Accelerate Sparse is CPU-only)",
         "MPSMatrix has no GPU sparse direct solver (CPU-only)"),
        ("Apple Metal / MPSMatrix has no GPU sparse iterative Krylov solver API",
         "MPSMatrix has no GPU iterative Krylov solver API"),
    ]
    for src, dst in replacements:
        if r == src:
            r = dst
            break
    if len(r) > max_len:
        return r[: max_len - 1].rstrip() + "…"
    return r


def _fmt_metric(val: float, unit: str) -> str:
    if unit == "ms":
        if val >= 100.0:
            return f"{val:.1f} ms"
        if val >= 10.0:
            return f"{val:.2f} ms"
        return f"{val:.3f} ms"
    if val >= 1000.0:
        return f"{val:,.0f} {unit}"
    if val >= 100.0:
        return f"{val:.1f} {unit}"
    return f"{val:.2f} {unit}"


def gen_per_device_top5_charts() -> None:
    chw_path = DATA_DIR / "cross_hardware.json"
    if not chw_path.exists():
        return
    chw = load_json("cross_hardware.json")
    platforms = chw.get("platforms", {})
    order = [p for p in chw.get("platform_order", list(platforms.keys())) if p in platforms]

    for pid in order:
        pdata = platforms[pid]
        hw = pdata.get("hardware", {})
        contenders = pdata.get("contenders", [])
        results = pdata.get("results", {})
        if not contenders:
            continue

        accent = PLATFORM_ACCENT.get(pid, C_CUDA)
        gpu_name = hw.get("gpu", pdata.get("label", pid))
        driver = hw.get("driver", "")
        os_str = hw.get("os", "")
        arch = hw.get("arch", "")
        host = hw.get("host", "")

        # Compute wrapped legend layout so long contender lists stay inside 960px.
        legend_rows: list[list[tuple[str, str]]] = [[]]
        cur_w = 0.0
        max_leg_w = 910.0
        for c in contenders:
            lbl = SHORT_CONTENDER_LABELS.get(c["id"], c["label"])
            item_w = 24.0 + len(lbl) * 6.3
            if legend_rows[-1] and cur_w + item_w > max_leg_w:
                legend_rows.append([])
                cur_w = 0.0
            legend_rows[-1].append((lbl, c.get("color", C_CUDA)))
            cur_w += item_w

        legend_h = len(legend_rows) * 18
        header_h = 74 + legend_h + 12

        lane_h = 20
        n_c = len(contenders)
        row_h = max(76, n_c * lane_h + 18)
        footer_h = 34
        w = 960
        h = header_h + len(TOP5_METHODS) * row_h + footer_h

        has_any_f64 = any(
            results.get(m["id"], {}).get("f64", {}).get(c["id"], {}).get("status") == "ok"
            for m in TOP5_METHODS
            for c in contenders
        )
        prec_note = (
            "Bars show f32 (with f64 values annotated where supported)"
            if has_any_f64
            else "Bars show f32 (device/API has no native GPU f64 support)"
        )
        title = f"{pdata.get('short_label', pid)}: {gpu_name} — Top 5 Core Methods"
        subtitle = f"{driver} · {os_str} ({arch}) · host: {host} · {prec_note}"

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(title)}">',
            f"  <title>{esc(title)}</title>",
            "  <defs>",
            f'    <clipPath id="card-clip-{esc(pid)}"><rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12"/></clipPath>',
            "  </defs>",
            "  <style>",
            f"    .title {{ font: 700 15.5px {FONT}; fill: {C_TEXT}; }}",
            f"    .subtitle {{ font: 400 11px {FONT}; fill: {C_MUTED}; }}",
            f"    .method {{ font: 700 12.5px {FONT}; fill: {C_TEXT}; }}",
            f"    .num-badge {{ font: 700 10px {MONO}; fill: {accent}; }}",
            f"    .spec {{ font: 400 10.5px {FONT}; fill: {C_MUTED}; }}",
            f"    .dir-hi {{ font: 600 9.5px {FONT}; fill: #1d4ed8; }}",
            f"    .dir-lo {{ font: 600 9.5px {FONT}; fill: #047857; }}",
            f"    .val {{ font: 600 10.5px {MONO}; fill: {C_TEXT}; }}",
            f"    .val-win {{ font: 700 10.5px {MONO}; fill: #047857; }}",
            f"    .val-f64 {{ font: 400 9.5px {MONO}; fill: {C_SUB}; }}",
            f"    .pill-unsup {{ font: 600 9.5px {FONT}; fill: #92400e; }}",
            f"    .pill-unavail {{ font: 600 9.5px {FONT}; fill: #475569; }}",
            f"    .legend {{ font: 500 10.8px {FONT}; fill: {C_TEXT}; }}",
            f"    .footnote {{ font: 400 10px {FONT}; fill: {C_SUB}; }}",
            "  </style>",
            f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{C_BG}" stroke="{C_BORDER}"/>',
            f'  <rect x="0" y="0" width="{w}" height="6" fill="{accent}" clip-path="url(#card-clip-{esc(pid)})"/>',
            f'  <text x="24" y="32" class="title">{esc(title)}</text>',
            f'  <text x="24" y="50" class="subtitle">{esc(subtitle)}</text>',
        ]

        # Legend
        for li, lrow in enumerate(legend_rows):
            ly = 72 + li * 18
            cx = 24.0
            for lbl, col in lrow:
                parts.append(
                    f'  <rect x="{cx:.1f}" y="{ly - 9:.1f}" width="10" height="10" rx="2.5" fill="{col}"/>'
                )
                parts.append(f'  <text x="{cx + 14:.1f}" y="{ly:.1f}" class="legend">{esc(lbl)}</text>')
                cx += 24.0 + len(lbl) * 6.3

        parts.append(
            f'  <line x1="16" y1="{header_h - 4}" x2="{w - 16}" y2="{header_h - 4}" stroke="{C_BORDER}"/>'
        )

        bar_x = 234.0
        bar_w = 456.0
        val_x = bar_x + bar_w + 10.0

        for mi, m in enumerate(TOP5_METHODS):
            ry = header_h + mi * row_h
            if mi % 2 == 1:
                parts.append(
                    f'  <rect x="12" y="{ry}" width="{w - 24}" height="{row_h}" rx="6" fill="#f8fafc"/>'
                )
            if mi > 0:
                parts.append(
                    f'  <line x1="16" y1="{ry}" x2="{w - 16}" y2="{ry}" stroke="#eef2f6"/>'
                )

            # Left method label block
            ty = ry + 26
            parts.append(
                f'  <rect x="22" y="{ty - 12}" width="18" height="16" rx="4" fill="{accent}" opacity="0.14"/>'
            )
            parts.append(
                f'  <text x="31" y="{ty}" text-anchor="middle" class="num-badge">{mi + 1}</text>'
            )
            parts.append(f'  <text x="46" y="{ty}" class="method">{esc(m["title"])}</text>')
            parts.append(f'  <text x="46" y="{ty + 16}" class="spec">{esc(m["spec"])}</text>')
            if m["higher_is_better"]:
                parts.append(
                    f'  <rect x="46" y="{ty + 23}" width="118" height="15" rx="4" fill="#eff6ff"/>'
                )
                parts.append(
                    f'  <text x="52" y="{ty + 33.5}" class="dir-hi">↑ {esc(m["unit"])} · higher is better</text>'
                )
            else:
                parts.append(
                    f'  <rect x="46" y="{ty + 23}" width="112" height="15" rx="4" fill="#ecfdf5"/>'
                )
                parts.append(
                    f'  <text x="52" y="{ty + 33.5}" class="dir-lo">↓ {esc(m["unit"])} · lower is better</text>'
                )

            # Extract contender values for this method (primary f32, fallback to f64 if f32 unsupported & f64 ok)
            f32_row = results.get(m["id"], {}).get("f32", {})
            f64_row = results.get(m["id"], {}).get("f64", {})
            metric_key = m["metric"]

            entries: list[tuple[dict, str, float | None, float | None, bool, str]] = []
            for c in contenders:
                cid = c["id"]
                c32 = f32_row.get(cid, {"status": "unavailable", "reason": "No data"})
                c64 = f64_row.get(cid, {"status": "unavailable", "reason": "No data"})
                v32 = c32.get(metric_key) if c32.get("status") == "ok" else None
                v64 = c64.get(metric_key) if c64.get("status") == "ok" else None
                if v32 is not None:
                    entries.append((c, "ok", float(v32), float(v64) if v64 is not None else None, False, ""))
                elif v64 is not None:
                    # E.g. SuiteSparse CHOLMOD (f64-only CPU reference)
                    entries.append((c, "ok", float(v64), None, True, ""))
                else:
                    st = c32.get("status", "unavailable")
                    reason = c32.get("reason", "Not supported")
                    entries.append((c, st, None, None, False, reason))

            ok_vals = [v for _, st, v, _, _, _ in entries if st == "ok" and v is not None]
            row_max = max(ok_vals) if ok_vals else 1.0
            best_val = (
                (max(ok_vals) if m["higher_is_better"] else min(ok_vals))
                if len(ok_vals) >= 2
                else None
            )

            lanes_top = ry + (row_h - n_c * lane_h) / 2.0
            for ci, (c, st, prim_val, f64_val, is_f64_only, reason) in enumerate(entries):
                ly = lanes_top + ci * lane_h
                col = c.get("color", C_CUDA)
                if st == "ok" and prim_val is not None:
                    parts.append(
                        f'  <rect x="{bar_x:.1f}" y="{ly + 2:.1f}" width="{bar_w:.1f}" height="14" rx="3" fill="#eef2f6"/>'
                    )
                    frac = max(0.0, min(1.0, prim_val / row_max)) if row_max > 0 else 0.0
                    bw_px = max(7.0, frac * bar_w)
                    parts.append(
                        f'  <rect x="{bar_x:.1f}" y="{ly + 2:.1f}" width="{bw_px:.1f}" height="14" rx="3" fill="{col}"/>'
                    )
                    is_win = best_val is not None and abs(prim_val - best_val) <= 1e-9 * max(1.0, abs(best_val))
                    val_cls = "val-win" if is_win else "val"
                    prim_txt = _fmt_metric(prim_val, m["unit"])
                    if is_win:
                        prim_txt = "★ " + prim_txt
                    if is_f64_only:
                        prim_txt += " (f64)"
                    parts.append(
                        f'  <text x="{val_x:.1f}" y="{ly + 12.5:.1f}" class="{val_cls}">{esc(prim_txt)}</text>'
                    )
                    if f64_val is not None:
                        f64_x = val_x + len(prim_txt) * 6.4 + 6.0
                        f64_txt = f"f64: {_fmt_metric(f64_val, m['unit'])}"
                        if f64_x + len(f64_txt) * 5.8 <= w - 14:
                            parts.append(
                                f'  <text x="{f64_x:.1f}" y="{ly + 12.2:.1f}" class="val-f64">{esc(f64_txt)}</text>'
                            )
                else:
                    is_unsup = st == "unsupported"
                    bg = "#fef3c7" if is_unsup else "#f1f5f9"
                    bd = "#f59e0b" if is_unsup else "#cbd5e1"
                    cls = "pill-unsup" if is_unsup else "pill-unavail"
                    tag = "UNSUPPORTED" if is_unsup else "UNAVAILABLE" if st == "unavailable" else "ERROR"
                    short_r = _short_reason(reason)
                    parts.append(
                        f'  <rect x="{bar_x:.1f}" y="{ly + 2:.1f}" width="6" height="14" rx="2" fill="{col}"/>'
                    )
                    parts.append(
                        f'  <rect x="{bar_x + 10:.1f}" y="{ly + 1.5:.1f}" width="{bar_w - 10:.1f}" height="15" rx="3.5" fill="{bg}" stroke="{bd}" stroke-width="0.8"/>'
                    )
                    parts.append(
                        f'  <text x="{bar_x + 17:.1f}" y="{ly + 12.2:.1f}" class="{cls}">{esc(tag)} — {esc(short_r)}</text>'
                    )
                    parts.append(
                        f'  <text x="{val_x:.1f}" y="{ly + 12.2:.1f}" class="{cls}">{esc(tag.lower())}</text>'
                    )

        parts.append(
            f'  <text x="24" y="{h - 12}" class="footnote">Source: benches/data/cross_hardware.json ({esc(pid)}) · Generated {esc(chw.get("generated_at", ""))} · ★ = fastest measured option per workload</text>'
        )
        write_svg(PLATFORM_FILE_NAMES.get(pid, f"device_{pid}.svg"), parts)


def main() -> None:
    bc = load_json("backend_comparisons.json")
    bd = load_json("blas_and_dense.json")
    tc = load_json("tensor_core.json")
    dist = load_json("distributed.json")
    nys = load_json("nystrom.json")
    idc = load_json("id_cur.json")
    ten = load_json("tensor.json")
    trc = load_json("trace.json")

    gen_headline_speedup(bc)
    gen_dense_and_tensor_core(bd, tc)
    gen_memory_bandwidth(bd, bc)
    gen_sparse_formats(bc)
    gen_sparse_direct_and_amg(bc)
    gen_complex_and_batched(bc, bd)
    gen_multi_gpu_a100(dist)
    gen_matfun_and_opt(bc)
    gen_deep_solvers_cross_backend(tc, nys, idc, ten, trc)
    gen_cross_hardware_overview()
    gen_per_device_top5_charts()


if __name__ == "__main__":
    main()
