<script setup lang="ts">
import { computed, ref } from 'vue'
import backendComparisons from '@bench-data/backend_comparisons.json'
import blasAndDense from '@bench-data/blas_and_dense.json'
import tensorCore from '@bench-data/tensor_core.json'
import distributed from '@bench-data/distributed.json'

type DatasetId =
  | 'headline'
  | 'dense_large'
  | 'blas1_bw'
  | 'batched'
  | 'tensor_core'
  | 'spmv_bw'
  | 'spmm'
  | 'sparse_direct'
  | 'amg'
  | 'complex'
  | 'spectral'
  | 'matfun_opt'
  | 'distributed_pcg'

const props = defineProps<{
  dataset: DatasetId
  title?: string
  subtitle?: string
}>()

interface BarRow {
  label: string
  sub?: string
  values: Record<string, number | null>
  nativeRef?: string
}

const precision = ref<'f64' | 'f32'>('f64')
const viewMode = ref<'speedup' | 'raw'>('speedup')
const showTable = ref(false)
const hovered = ref<{ row: string; series: string; text: string } | null>(null)

const BACKEND_META: Record<string, { label: string; color: string }> = {
  native_cuda: { label: 'Native CUDA', color: '#76b900' },
  cuda: { label: 'libresparse CUDA', color: '#2563eb' },
  wgpu_spirv: { label: 'Vulkan SPIR-V', color: '#ea580c' },
  wgpu_wgsl: { label: 'WebGPU (WGSL)', color: '#9333ea' },
  cpu: { label: 'CPU', color: '#64748b' },
  f32: { label: 'f32 SIMT', color: '#2563eb' },
  tf32: { label: 'TF32 CMMA', color: '#d97706' },
  bf16: { label: 'BF16→f32 CMMA', color: '#db2777' },
  f16: { label: 'F16→f32 CMMA', color: '#0891b2' },
  baseline: { label: 'Baseline (ms)', color: '#94a3b8' },
  optimized: { label: 'Optimized Async P2P (ms)', color: '#2563eb' },
}

const enabledBackends = ref<Record<string, boolean>>({
  native_cuda: true,
  cuda: true,
  wgpu_spirv: true,
  wgpu_wgsl: true,
  cpu: false,
  f32: true,
  tf32: true,
  bf16: true,
  f16: true,
  baseline: true,
  optimized: true,
})

const supportsPrecision = computed(() =>
  [
    'dense_large',
    'blas1_bw',
    'batched',
    'spmv_bw',
    'spmm',
    'sparse_direct',
    'amg',
    'complex',
    'spectral',
    'matfun_opt',
  ].includes(props.dataset),
)

const isLatencyDataset = computed(() =>
  [
    'dense_large',
    'batched',
    'spmm',
    'sparse_direct',
    'amg',
    'complex',
    'spectral',
    'matfun_opt',
  ].includes(props.dataset),
)

const supportsSpeedupToggle = computed(() => isLatencyDataset.value)

const unitLabel = computed(() => {
  if (props.dataset === 'headline') return '× speedup vs native CUDA'
  if (props.dataset === 'tensor_core') return 'TFLOP/s'
  if (props.dataset === 'blas1_bw' || props.dataset === 'spmv_bw') return 'GB/s'
  if (props.dataset === 'distributed_pcg') return 'ms (lower is better)'
  if (supportsSpeedupToggle.value && viewMode.value === 'speedup') {
    return '× speedup vs native CUDA (>1.0× faster)'
  }
  return 'ms (lower is better)'
})

const parsedData = computed<{ rows: BarRow[]; keys: string[]; lowerIsBetter: boolean; parityAt?: number }>(() => {
  const p = precision.value

  if (props.dataset === 'headline') {
    return {
      rows: backendComparisons.headline_speedups.map((r) => ({
        label: r.label,
        sub: `${r.precision} · vs ${r.native_ref}`,
        values: { cuda: r.cuda, wgpu_spirv: r.wgpu_spirv, wgpu_wgsl: r.wgpu_wgsl },
      })),
      keys: ['cuda', 'wgpu_spirv', 'wgpu_wgsl'],
      lowerIsBetter: false,
      parityAt: 1.0,
    }
  }

  if (props.dataset === 'tensor_core') {
    const map = new Map(tensorCore.benchmarks.map((b: any) => [b.name, b]))
    const names = [
      ['dense_gemm_1024', 'GEMM 1024³'],
      ['dense_gemm_2048', 'GEMM 2048³'],
      ['dense_gemm_4096', 'GEMM 4096³'],
    ] as const
    return {
      rows: names.map(([id, label]) => {
        const m = (map.get(id) as any).metrics
        return {
          label,
          sub: `F16 vs F32: ${(m.cuda_f16_gemm_to_f32_tflops / m.cuda_f32_gemm_tflops).toFixed(2)}×`,
          values: {
            f32: m.cuda_f32_gemm_tflops,
            tf32: m.cuda_tf32_gemm_mixed_tflops,
            bf16: m.cuda_bf16_gemm_to_f32_tflops,
            f16: m.cuda_f16_gemm_to_f32_tflops,
          },
        }
      }),
      keys: ['f32', 'tf32', 'bf16', 'f16'],
      lowerIsBetter: false,
    }
  }

  if (props.dataset === 'distributed_pcg') {
    const pcg = (distributed.benchmarks.find((b: any) => b.name === 'dist_pcg_bj_ic0_2d_512') as any).scaling
    return {
      rows: pcg.map((r: any) => ({
        label: `P = ${r.ranks} A100${r.ranks > 1 ? 's' : ''}`,
        sub: `${r.iters} iters · ${r.speedup_vs_p1.toFixed(2)}× wall (${r.per_iter_speedup.toFixed(2)}×/it)`,
        values: { baseline: r.baseline_ms, optimized: r.optimized_ms },
      })),
      keys: ['baseline', 'optimized'],
      lowerIsBetter: true,
    }
  }

  if (props.dataset === 'blas1_bw') {
    const b = blasAndDense.benchmarks.find((x: any) => x.name === 'blas1_out_of_l2_bandwidth') as any
    const src = b[p] as any[]
    return {
      rows: src.map((r) => ({
        label: r.op,
        values: {
          native_cuda: r.native_cuda ?? null,
          cuda: r.cuda ?? null,
          wgpu_spirv: r.wgpu_spirv ?? null,
          wgpu_wgsl: r.wgpu_wgsl ?? null,
          cpu: r.cpu ?? null,
        },
      })),
      keys: p === 'f32' ? ['native_cuda', 'cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['native_cuda', 'cuda', 'wgpu_spirv', 'cpu'],
      lowerIsBetter: false,
    }
  }

  if (props.dataset === 'spmv_bw') {
    const src = (backendComparisons.sparse_ops_and_formats.spmv_bandwidth_gb_s as any)[p] as any[]
    return {
      rows: src.map((r) => ({
        label: r.op,
        values: {
          native_cuda: r.native_cuda ?? null,
          cuda: r.cuda ?? null,
          wgpu_spirv: r.wgpu_spirv ?? null,
          wgpu_wgsl: r.wgpu_wgsl ?? null,
        },
      })),
      keys: p === 'f32' ? ['native_cuda', 'cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['native_cuda', 'cuda', 'wgpu_spirv'],
      lowerIsBetter: false,
    }
  }

  // Latency datasets that support Speedup vs Raw toggle
  let src: any[] = []
  let nativeKey = 'native_cuda'
  if (props.dataset === 'dense_large') {
    const b = blasAndDense.benchmarks.find((x: any) => x.name === 'dense_direct_and_spectral_large') as any
    src = b[p]
  } else if (props.dataset === 'batched') {
    const b = blasAndDense.benchmarks.find((x: any) => x.name === 'strided_batched_bundle_adjustment') as any
    src = b[p]
  } else if (props.dataset === 'spmm') {
    src = (backendComparisons.sparse_ops_and_formats.spmm_latency_ms as any)[p]
  } else if (props.dataset === 'sparse_direct') {
    src = (backendComparisons.sparse_direct_and_preconditioners.sparse_direct_factor_ms as any)[p]
  } else if (props.dataset === 'amg') {
    src = (backendComparisons.sparse_direct_and_preconditioners.amg_and_precond_solve_ms as any)[p]
    nativeKey = 'native_cusparse_ic0_pcg'
  } else if (props.dataset === 'complex') {
    src = (backendComparisons.complex_scaled_ms as any)[p]
  } else if (props.dataset === 'spectral') {
    src = (backendComparisons.spectral_and_randomized_ms as any)[p]
  } else if (props.dataset === 'matfun_opt') {
    src = (backendComparisons.matfun_control_and_opt_ms as any)[p].filter((x: any) => !x.op.includes('+AMG'))
  }

  if (viewMode.value === 'speedup') {
    const keys = p === 'f32' ? ['cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['cuda', 'wgpu_spirv']
    return {
      rows: src.map((r) => {
        const nat = r[nativeKey]
        return {
          label: r.op,
          sub: nat ? `native: ${nat} ms` : undefined,
          values: {
            cuda: nat && r.cuda ? +(nat / r.cuda).toFixed(2) : null,
            wgpu_spirv: nat && r.wgpu_spirv ? +(nat / r.wgpu_spirv).toFixed(2) : null,
            wgpu_wgsl: nat && r.wgpu_wgsl ? +(nat / r.wgpu_wgsl).toFixed(2) : null,
          },
        }
      }),
      keys,
      lowerIsBetter: false,
      parityAt: 1.0,
    }
  }

  const rawKeys = p === 'f32' ? ['native_cuda', 'cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['native_cuda', 'cuda', 'wgpu_spirv']
  return {
    rows: src.map((r) => ({
      label: r.op,
      values: {
        native_cuda: r[nativeKey] ?? null,
        cuda: r.cuda ?? null,
        wgpu_spirv: r.wgpu_spirv ?? null,
        wgpu_wgsl: r.wgpu_wgsl ?? null,
      },
    })),
    keys: rawKeys,
    lowerIsBetter: true,
  }
})

const activeKeys = computed(() =>
  parsedData.value.keys.filter((k) => enabledBackends.value[k] !== false),
)

const maxVal = computed(() => {
  let m = 1.0
  for (const r of parsedData.value.rows) {
    for (const k of activeKeys.value) {
      const v = r.values[k]
      if (typeof v === 'number' && v > m) m = v
    }
  }
  return m * 1.12
})

function barWidthPct(val: number | null): number {
  if (val === null || val <= 0) return 0
  return Math.max(1.5, Math.min(100, (val / maxVal.value) * 100))
}

function formatVal(val: number | null): string {
  if (val === null) return '—'
  if (props.dataset === 'headline' || (supportsSpeedupToggle.value && viewMode.value === 'speedup')) {
    return `${val.toFixed(2)}×`
  }
  if (props.dataset === 'blas1_bw' || props.dataset === 'spmv_bw') return `${val.toFixed(0)} GB/s`
  if (props.dataset === 'tensor_core') return `${val.toFixed(1)} TF/s`
  return val >= 100 ? `${val.toFixed(1)} ms` : `${val.toFixed(2)} ms`
}

function toggleBackend(key: string) {
  enabledBackends.value[key] = !enabledBackends.value[key]
}
</script>

<template>
  <div class="bc-card">
    <div class="bc-header">
      <div>
        <div v-if="title" class="bc-title">{{ title }}</div>
        <div v-if="subtitle" class="bc-subtitle">{{ subtitle }}</div>
      </div>
      <div class="bc-controls">
        <div v-if="supportsPrecision" class="bc-seg">
          <button :class="{ active: precision === 'f64' }" @click="precision = 'f64'">f64</button>
          <button :class="{ active: precision === 'f32' }" @click="precision = 'f32'">f32</button>
        </div>
        <div v-if="supportsSpeedupToggle" class="bc-seg">
          <button :class="{ active: viewMode === 'speedup' }" @click="viewMode = 'speedup'">Speedup</button>
          <button :class="{ active: viewMode === 'raw' }" @click="viewMode = 'raw'">Latency (ms)</button>
        </div>
        <button class="bc-table-btn" @click="showTable = !showTable">
          {{ showTable ? 'Hide Table' : 'Data Table' }}
        </button>
      </div>
    </div>

    <div class="bc-legend">
      <button
        v-for="k in parsedData.keys"
        :key="k"
        class="bc-chip"
        :class="{ off: enabledBackends[k] === false }"
        @click="toggleBackend(k)"
      >
        <span class="bc-swatch" :style="{ background: BACKEND_META[k]?.color || '#64748b' }" />
        <span>{{ BACKEND_META[k]?.label || k }}</span>
      </button>
      <span class="bc-unit">{{ unitLabel }}</span>
    </div>

    <div class="bc-chart">
      <div
        v-if="parsedData.parityAt"
        class="bc-parity-line"
        :style="{ left: `calc(210px + (100% - 295px) * ${parsedData.parityAt / maxVal})` }"
      >
        <span class="bc-parity-tag">1.0×</span>
      </div>

      <div v-for="row in parsedData.rows" :key="row.label" class="bc-row">
        <div class="bc-row-label">
          <div class="bc-row-main">{{ row.label }}</div>
          <div v-if="row.sub" class="bc-row-sub">{{ row.sub }}</div>
        </div>
        <div class="bc-bars">
          <template v-for="k in activeKeys" :key="k">
            <div
              v-if="row.values[k] !== null && row.values[k] !== undefined"
              class="bc-bar-line"
              @mouseenter="
                hovered = {
                  row: row.label,
                  series: BACKEND_META[k]?.label || k,
                  text: formatVal(row.values[k]),
                }
              "
              @mouseleave="hovered = null"
            >
              <div class="bc-bar-track">
                <div
                  class="bc-bar-fill"
                  :style="{
                    width: `${barWidthPct(row.values[k])}%`,
                    background: BACKEND_META[k]?.color || '#2563eb',
                  }"
                />
              </div>
              <span class="bc-bar-val">{{ formatVal(row.values[k]) }}</span>
            </div>
          </template>
        </div>
      </div>
    </div>

    <div v-if="hovered" class="bc-tooltip">
      <strong>{{ hovered.row }}</strong> · {{ hovered.series }}: <code>{{ hovered.text }}</code>
    </div>

    <div v-if="showTable" class="bc-table-wrap">
      <table class="bc-table">
        <thead>
          <tr>
            <th>Workload</th>
            <th v-for="k in activeKeys" :key="k">{{ BACKEND_META[k]?.label || k }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in parsedData.rows" :key="row.label">
            <td>{{ row.label }}</td>
            <td v-for="k in activeKeys" :key="k">{{ formatVal(row.values[k]) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.bc-card {
  margin: 1.25rem 0;
  padding: 1.15rem 1.25rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
}
.bc-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.75rem;
  margin-bottom: 0.85rem;
}
.bc-title {
  font-size: 1.02rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}
.bc-subtitle {
  font-size: 0.84rem;
  color: var(--vp-c-text-2);
  margin-top: 0.15rem;
}
.bc-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}
.bc-seg {
  display: inline-flex;
  border: 1px solid var(--vp-c-divider);
  border-radius: 7px;
  overflow: hidden;
  background: var(--vp-c-bg);
}
.bc-seg button {
  padding: 0.25rem 0.65rem;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--vp-c-text-2);
  transition: background 0.15s, color 0.15s;
}
.bc-seg button.active {
  background: var(--vp-c-brand-1);
  color: #ffffff;
}
.bc-table-btn {
  padding: 0.26rem 0.65rem;
  font-size: 0.8rem;
  font-weight: 600;
  border: 1px solid var(--vp-c-divider);
  border-radius: 7px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
.bc-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  margin-bottom: 0.9rem;
}
.bc-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.18rem 0.55rem;
  font-size: 0.78rem;
  font-weight: 500;
  border-radius: 999px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
.bc-chip.off {
  opacity: 0.4;
  text-decoration: line-through;
}
.bc-swatch {
  width: 9px;
  height: 9px;
  border-radius: 2px;
}
.bc-unit {
  margin-left: auto;
  font-size: 0.76rem;
  color: var(--vp-c-text-2);
}
.bc-chart {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.bc-parity-line {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 0;
  border-left: 1.5px dashed #76b900;
  pointer-events: none;
  z-index: 1;
}
.bc-parity-tag {
  position: absolute;
  top: -16px;
  left: -14px;
  font-size: 0.68rem;
  font-weight: 700;
  color: #76b900;
}
.bc-row {
  display: grid;
  grid-template-columns: 205px 1fr;
  gap: 0.6rem;
  align-items: center;
  padding: 0.3rem 0.4rem;
  border-radius: 6px;
}
.bc-row:nth-child(even) {
  background: var(--vp-c-bg);
}
.bc-row-label {
  text-align: right;
  line-height: 1.25;
}
.bc-row-main {
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
}
.bc-row-sub {
  font-size: 0.71rem;
  color: var(--vp-c-text-2);
}
.bc-bars {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.bc-bar-line {
  display: grid;
  grid-template-columns: 1fr 78px;
  align-items: center;
  gap: 0.45rem;
}
.bc-bar-track {
  height: 11px;
  border-radius: 3px;
  background: var(--vp-c-divider);
  overflow: hidden;
}
.bc-bar-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.25s ease;
}
.bc-bar-val {
  font-family: var(--vp-font-family-mono);
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
  text-align: right;
}
.bc-tooltip {
  margin-top: 0.65rem;
  padding: 0.35rem 0.65rem;
  border-radius: 6px;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  font-size: 0.8rem;
  color: var(--vp-c-text-1);
}
.bc-table-wrap {
  margin-top: 0.85rem;
  overflow-x: auto;
}
.bc-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.82rem;
}
.bc-table th,
.bc-table td {
  padding: 0.4rem 0.55rem;
  border-bottom: 1px solid var(--vp-c-divider);
  text-align: right;
}
.bc-table th:first-child,
.bc-table td:first-child {
  text-align: left;
}
@media (max-width: 680px) {
  .bc-row {
    grid-template-columns: 1fr;
  }
  .bc-row-label {
    text-align: left;
  }
  .bc-parity-line {
    display: none;
  }
}
</style>
