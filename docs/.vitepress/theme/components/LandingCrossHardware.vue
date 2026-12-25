<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import crossHwRaw from '@bench-data/cross_hardware.json'
import backendCmpRaw from '@bench-data/backend_comparisons.json'
import tensorCoreRaw from '@bench-data/tensor_core.json'
import distributedRaw from '@bench-data/distributed.json'

interface CellResult {
  status: 'ok' | 'unsupported' | 'unavailable' | 'error'
  time_ms?: number
  gflops?: number
  gb_s?: number
}

interface ContenderDef {
  id: string
  label: string
  kind: 'libresparse' | 'native'
  execution: 'gpu' | 'cpu'
  backend: string
  color: string
}

interface PlatformData {
  id: string
  label: string
  short_label: string
  gpu_class: string
  hardware: {
    host: string
    gpu: string
    os: string
    arch: string
    driver: string
    timestamp: string
    git_sha: string
  }
  contenders: ContenderDef[]
  results: Record<string, Record<'f32' | 'f64', Record<string, CellResult>>>
}

interface CrossHwDataset {
  generated_at: string
  git_sha: string
  platform_order: string[]
  platforms: Record<string, PlatformData>
}

interface HeadlineRow {
  label: string
  precision: string
  native_ref: string
  cuda: number
  wgpu_spirv?: number | null
}

interface TensorCoreBench {
  name: string
  metrics: Record<string, number>
}

interface DistScalingRow {
  ranks: number
  speedup_vs_p1: number
  per_iter_speedup: number
}

interface DistBench {
  name: string
  scaling?: DistScalingRow[]
}

const chw = crossHwRaw as unknown as CrossHwDataset
const backendCmp = backendCmpRaw as unknown as { headline_speedups: HeadlineRow[] }
const tensorCore = tensorCoreRaw as unknown as { benchmarks: TensorCoreBench[] }
const distributed = distributedRaw as unknown as { benchmarks: DistBench[] }

const DEVICE_META: Record<string, { file: string; accent: string; badge: string }> = {
  nvidia: { file: 'device_nvidia.svg', accent: '#76b900', badge: 'NVIDIA CUDA' },
  amd: { file: 'device_amd.svg', accent: '#dc2626', badge: 'AMD ROCm / RADV' },
  intel: { file: 'device_intel.svg', accent: '#0071c5', badge: 'Intel ANV' },
  apple: { file: 'device_apple.svg', accent: '#111827', badge: 'Apple Metal' },
}

function bestLibreCell(
  plat: PlatformData | undefined,
  workload: string,
  prec: 'f32' | 'f64',
  metric: 'gflops' | 'gb_s' | 'time_ms',
  higherIsBetter: boolean,
): number | null {
  if (!plat) return null
  const row = plat.results?.[workload]?.[prec]
  if (!row) return null
  let best: number | null = null
  for (const c of plat.contenders) {
    if (c.kind !== 'libresparse') continue
    const cell = row[c.id]
    if (!cell || cell.status !== 'ok') continue
    const v = metric === 'gflops' ? cell.gflops : metric === 'gb_s' ? cell.gb_s : cell.time_ms
    if (typeof v !== 'number' || !Number.isFinite(v)) continue
    if (best === null || (higherIsBetter ? v > best : v < best)) {
      best = v
    }
  }
  return best
}

function cellVal(
  plat: PlatformData | undefined,
  workload: string,
  prec: 'f32' | 'f64',
  contenderId: string,
  metric: 'gflops' | 'gb_s' | 'time_ms',
): number | null {
  const cell = plat?.results?.[workload]?.[prec]?.[contenderId]
  if (!cell || cell.status !== 'ok') return null
  const v = metric === 'gflops' ? cell.gflops : metric === 'gb_s' ? cell.gb_s : cell.time_ms
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

function fmtSpeedup(ratio: number | null, fallback: string): string {
  if (ratio === null || !Number.isFinite(ratio)) return fallback
  return ratio >= 10 ? `${ratio.toFixed(1)}×` : `${ratio.toFixed(2)}×`
}

const kpis = computed(() => {
  const gemmF64Row = backendCmp.headline_speedups.find(
    (r) => r.label.includes('Dense GEMM') && r.precision === 'f64',
  )
  const spCholRow = backendCmp.headline_speedups.find(
    (r) => r.label.includes('Sparse Cholesky') && r.precision === 'f32',
  )

  // AMD Cholesky vs rocSOLVER (live from cross_hardware.json)
  const amd = chw.platforms.amd
  const amdChol64Libre = bestLibreCell(amd, 'dense_cholesky_2048', 'f64', 'gflops', true)
  const amdChol64Native = cellVal(amd, 'dense_cholesky_2048', 'f64', 'native_rocm', 'gflops')
  const amdChol32Libre = bestLibreCell(amd, 'dense_cholesky_2048', 'f32', 'gflops', true)
  const amdChol32Native = cellVal(amd, 'dense_cholesky_2048', 'f32', 'native_rocm', 'gflops')
  const amdChol64Ratio =
    amdChol64Libre && amdChol64Native ? amdChol64Libre / amdChol64Native : null
  const amdChol32Ratio =
    amdChol32Libre && amdChol32Native ? amdChol32Libre / amdChol32Native : null

  // Apple M4 Max Cholesky vs MPSMatrix & SpMV vs Accelerate (live from cross_hardware.json)
  const apple = chw.platforms.apple
  const appleCholLibre = bestLibreCell(apple, 'dense_cholesky_2048', 'f32', 'time_ms', false)
  const appleCholMps = cellVal(apple, 'dense_cholesky_2048', 'f32', 'native_mps', 'time_ms')
  const appleCholRatio = appleCholLibre && appleCholMps ? appleCholMps / appleCholLibre : null

  const appleSpmvLibre = bestLibreCell(apple, 'csr_spmv_3d_80', 'f32', 'gb_s', true)
  const appleSpmvAccel = cellVal(apple, 'csr_spmv_3d_80', 'f32', 'native_accelerate', 'gb_s')
  const appleSpmvRatio = appleSpmvLibre && appleSpmvAccel ? appleSpmvLibre / appleSpmvAccel : null

  // Tensor Core peak TFLOP/s (live from tensor_core.json)
  const tc4096 = tensorCore.benchmarks.find((b) => b.name === 'dense_gemm_4096')?.metrics
  const tcCudaPeak = tc4096
    ? Math.max(
        tc4096.cuda_bf16_gemm_to_f32_tflops ?? 0,
        tc4096.cuda_f16_gemm_to_f16_tflops ?? 0,
        tc4096.cuda_f16_gemm_to_f32_tflops ?? 0,
      )
    : 80.29
  const tcSpirvPeak = tc4096
    ? Math.max(
        tc4096.wgpu_spirv_f16_gemm_to_f16_tflops ?? 0,
        tc4096.wgpu_spirv_f16_gemm_to_f32_tflops ?? 0,
      )
    : 49.27

  // Multi-GPU 4x A100 PCG scaling (live from distributed.json)
  const pcgDist = distributed.benchmarks.find((b) => b.name === 'dist_pcg_bj_ic0_2d_512')
  const p4 = pcgDist?.scaling?.find((s) => s.ranks === 4)

  return [
    {
      value: gemmF64Row ? `${gemmF64Row.cuda.toFixed(2)}×` : '1.14×',
      label: 'vs cuBLAS f64 GEMM (729–730 GF/s on CUDA & Vulkan SPIR-V)',
    },
    {
      value: fmtSpeedup(amdChol64Ratio, '2.13×'),
      label: `vs AMD rocSOLVER f64 Cholesky on Radeon 760M (${fmtSpeedup(amdChol32Ratio, '1.86×')} f32)`,
    },
    {
      value: fmtSpeedup(appleCholRatio, '60.5×'),
      label: `vs Apple MPSMatrix f32 Cholesky on M4 Max (${fmtSpeedup(appleSpmvRatio, '19.6×')} vs Accelerate SpMV)`,
    },
    {
      value: spCholRow ? `${spCholRow.cuda.toFixed(2)}×` : '1.34×',
      label: 'vs cuDSS 0.7.0 on 3D 40³ f32 Sparse Cholesky (GPU-portable on all 4 vendors)',
    },
    {
      value: `${tcCudaPeak.toFixed(2)} TF/s`,
      label: `SM 8.9 Tensor Core bf16/f16 GEMM (${tcSpirvPeak.toFixed(2)} TF/s Vulkan SPIR-V)`,
    },
    {
      value: p4 ? `${p4.speedup_vs_p1.toFixed(2)}×` : '1.90×',
      label: `4× A100-SXM4 NVLink PCG strong scaling (${p4 ? p4.per_iter_speedup.toFixed(2) : '2.22'}×/iter)`,
    },
  ]
})

const devices = computed(() => {
  const order = chw.platform_order || Object.keys(chw.platforms)
  return order
    .filter((pid) => pid in chw.platforms)
    .map((pid) => {
      const plat = chw.platforms[pid]
      const meta = DEVICE_META[pid] ?? {
        file: `device_${pid}.svg`,
        accent: '#2563eb',
        badge: plat.short_label,
      }
      return {
        id: pid,
        shortLabel: plat.short_label,
        badge: meta.badge,
        accent: meta.accent,
        gpu: plat.hardware.gpu,
        driver: plat.hardware.driver,
        os: plat.hardware.os,
        arch: plat.hardware.arch,
        host: plat.hardware.host,
        src: withBase(`/figures/${meta.file}`),
        alt: `${plat.hardware.gpu} benchmark results across top 5 core methods`,
      }
    })
})

const updatedLabel = computed(() => {
  const ts = chw.generated_at ? chw.generated_at.slice(0, 10) : ''
  const sha = chw.git_sha ? chw.git_sha.slice(0, 7) : ''
  if (ts && sha) return `Updated ${ts} · commit ${sha}`
  if (ts) return `Updated ${ts}`
  return ''
})
</script>

<template>
  <div class="landing-bench">
    <div class="kpi-grid">
      <div v-for="(item, idx) in kpis" :key="idx" class="kpi-card">
        <div class="kpi-value">{{ item.value }}</div>
        <div class="kpi-label">{{ item.label }}</div>
      </div>
    </div>

    <div class="landing-device-section">
      <div class="landing-section-head">
        <div>
          <h2 id="top-5-core-methods-across-4-gpu-devices">
            Top 5 Core Methods Across 4 GPU Devices
          </h2>
          <p class="landing-methods-line">
            <strong>1.</strong> Dense GEMM (<code>2048²</code> BLAS-3) ·
            <strong>2.</strong> Dense Cholesky (<code>2048²</code> SPD) ·
            <strong>3.</strong> Sparse CSR SpMV (3D <code>80³</code> Poisson) ·
            <strong>4.</strong> Sparse Direct Cholesky (2D <code>128²</code> SPD) ·
            <strong>5.</strong> Iterative Jacobi-PCG (2D <code>256²</code> Krylov)
          </p>
        </div>
        <div v-if="updatedLabel" class="landing-meta-pill">
          {{ updatedLabel }}
        </div>
      </div>

      <div class="landing-device-nav">
        <a
          v-for="dev in devices"
          :key="dev.id"
          :href="`#device-${dev.id}`"
          class="landing-device-pill"
          :style="{ '--dev-accent': dev.accent }"
        >
          <span class="landing-pill-dot" />
          {{ dev.shortLabel }}
        </a>
        <a :href="withBase('/benchmarks/cross-hardware')" class="landing-device-pill landing-explorer-pill">
          Interactive 12-Workload Explorer →
        </a>
      </div>

      <div v-for="dev in devices" :id="`device-${dev.id}`" :key="dev.id" class="landing-device-card">
        <div class="landing-device-bar">
          <div class="landing-device-title">
            <span class="landing-badge" :style="{ backgroundColor: dev.accent }">{{ dev.badge }}</span>
            <span class="landing-gpu-name">{{ dev.gpu }}</span>
          </div>
          <div class="landing-device-meta">
            <span>{{ dev.driver }} · {{ dev.os }} ({{ dev.arch }})</span>
          </div>
        </div>
        <div class="bench-figure landing-figure">
          <img :src="dev.src" :alt="dev.alt" loading="lazy" />
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.landing-bench {
  margin-top: 0.5rem;
}

.landing-device-section {
  margin-top: 2rem;
}

.landing-section-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.75rem;
}

.landing-section-head h2 {
  margin: 0;
  border-top: none;
  padding-top: 0;
}

.landing-methods-line {
  margin: 0.45rem 0 0;
  font-size: 0.92rem;
  color: var(--vp-c-text-2);
  line-height: 1.55;
}

.landing-meta-pill {
  font-size: 0.78rem;
  font-family: var(--vp-font-family-mono);
  color: var(--vp-c-text-2);
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 999px;
  padding: 0.25rem 0.7rem;
  white-space: nowrap;
}

.landing-device-nav {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 1rem 0 1.25rem;
}

.landing-device-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  font-size: 0.84rem;
  font-weight: 500;
  text-decoration: none;
  transition: border-color 0.18s ease, background-color 0.18s ease;
}

.landing-device-pill:hover {
  border-color: var(--dev-accent, var(--vp-c-brand-1));
  background: var(--vp-c-bg-mute);
}

.landing-pill-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--dev-accent, var(--vp-c-brand-1));
  flex-shrink: 0;
}

.landing-explorer-pill {
  margin-left: auto;
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  font-weight: 600;
}

.landing-device-card {
  margin: 1.35rem 0;
  scroll-margin-top: 84px;
}

.landing-device-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem 1rem;
  margin-bottom: 0.45rem;
}

.landing-device-title {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
}

.landing-badge {
  display: inline-block;
  color: #ffffff;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  padding: 0.16rem 0.55rem;
  border-radius: 999px;
}

.landing-gpu-name {
  font-size: 0.98rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.landing-device-meta {
  font-size: 0.8rem;
  color: var(--vp-c-text-2);
}

.landing-figure {
  margin: 0;
}

@media (max-width: 640px) {
  .landing-explorer-pill {
    margin-left: 0;
  }
}
</style>
