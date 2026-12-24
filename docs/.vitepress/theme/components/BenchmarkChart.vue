<script setup lang="ts">
import { computed, ref } from 'vue'
import backendComparisons from '@bench-data/backend_comparisons.json'
import blasAndDense from '@bench-data/blas_and_dense.json'
import tensorCore from '@bench-data/tensor_core.json'
import distributed from '@bench-data/distributed.json'
import nystrom from '@bench-data/nystrom.json'
import idCur from '@bench-data/id_cur.json'
import tensorBench from '@bench-data/tensor.json'
import traceBench from '@bench-data/trace.json'

type DatasetId =
  | 'headline'
  | 'dense_large'
  | 'blas1_bw'
  | 'batched'
  | 'tensor_core'
  | 'tensor_core_backends'
  | 'spmv_bw'
  | 'spmm'
  | 'sparse_direct'
  | 'amg'
  | 'complex'
  | 'spectral'
  | 'matfun_opt'
  | 'nystrom'
  | 'id_cur'
  | 'tensor'
  | 'trace'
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
    'nystrom',
    'id_cur',
    'tensor',
    'trace',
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
  if (props.dataset === 'tensor_core' || props.dataset === 'tensor_core_backends') return 'TFLOP/s'
  if (props.dataset === 'blas1_bw' || props.dataset === 'spmv_bw') return 'GB/s'
  if (
    props.dataset === 'distributed_pcg' ||
    props.dataset === 'nystrom' ||
    props.dataset === 'id_cur' ||
    props.dataset === 'tensor' ||
    props.dataset === 'trace'
  ) {
    return 'ms (lower is better)'
  }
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
        const best = Math.max(m.cuda_bf16_gemm_to_f32_tflops, m.cuda_f16_gemm_to_f32_tflops)
        return {
          label,
          sub: `Peak CMMA vs F32: ${(best / m.cuda_f32_gemm_tflops).toFixed(2)}×`,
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

  if (props.dataset === 'tensor_core_backends') {
    const map = new Map(tensorCore.benchmarks.map((b: any) => [b.name, b]))
    const g4096 = (map.get('dense_gemm_4096') as any).metrics
    const sddmm = (map.get('sparse_csr_sddmm_4096') as any).metrics
    return {
      rows: [
        {
          label: 'GEMM 4096³ (f32 SIMT)',
          sub: 'Strict IEEE-754 f32 baseline',
          values: {
            cuda: g4096.cuda_f32_gemm_tflops,
            wgpu_spirv: g4096.wgpu_spirv_f32_gemm_tflops,
            wgpu_wgsl: g4096.wgpu_wgsl_f32_gemm_tflops,
          },
        },
        {
          label: 'GEMM 4096³ (F16→f32)',
          sub: 'CUDA CMMA / SPIR-V CoopMat / WGSL',
          values: {
            cuda: g4096.cuda_f16_gemm_to_f32_tflops,
            wgpu_spirv: g4096.wgpu_spirv_f16_gemm_to_f32_tflops,
            wgpu_wgsl: g4096.wgpu_wgsl_f16_gemm_to_f32_tflops,
          },
        },
        {
          label: 'GEMM 4096³ (F16→f16)',
          sub: 'Native half-precision output',
          values: {
            cuda: g4096.cuda_f16_gemm_to_f16_tflops,
            wgpu_spirv: g4096.wgpu_spirv_f16_gemm_to_f16_tflops,
            wgpu_wgsl: g4096.wgpu_wgsl_f16_gemm_to_f16_tflops,
          },
        },
        {
          label: 'GEMM 4096³ (BF16→f32)',
          sub: 'BFloat16 Tensor Core / CoopMat',
          values: {
            cuda: g4096.cuda_bf16_gemm_to_f32_tflops,
            wgpu_spirv: g4096.wgpu_spirv_bf16_gemm_to_f32_tflops,
            wgpu_wgsl: g4096.wgpu_wgsl_bf16_gemm_mixed_tflops,
          },
        },
        {
          label: 'SDDMM K=256 (F16)',
          sub: 'Block-sparse 4096² (1.05M nnz)',
          values: {
            cuda: +(sddmm.cuda_k256_f16_native_gflops / 1000).toFixed(2),
            wgpu_spirv: +(sddmm.wgpu_spirv_k256_f16_native_gflops / 1000).toFixed(2),
            wgpu_wgsl: +(sddmm.wgpu_wgsl_k256_f16_mixed_gflops / 1000).toFixed(2),
          },
        },
      ],
      keys: ['cuda', 'wgpu_spirv', 'wgpu_wgsl'],
      lowerIsBetter: false,
    }
  }

  if (props.dataset === 'nystrom') {
    const map = new Map(nystrom.benchmarks.map((b: any) => [b.name, b]))
    const n2048 = (map.get('rbf_krr_n2048') as any).metrics
    const n4096 = (map.get('rbf_krr_n4096') as any).metrics
    const spike = (map.get('spiked_2d_laplacian_64x64') as any).metrics
    const keys = p === 'f32' ? ['cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['cuda', 'wgpu_spirv']
    const get = (m: any, suffix: string) => ({
      cuda: m[`cuda_${p}_${suffix}`] ?? null,
      wgpu_spirv: m[`wgpu_spirv_${p}_${suffix}`] ?? null,
      wgpu_wgsl: p === 'f32' ? (m[`wgpu_wgsl_f32_${suffix}`] ?? null) : null,
    })
    return {
      rows: [
        { label: 'RBF n=2048 Gaussian-PCG', sub: `${n2048[`cuda_${p}_gaussian_iters`]} iters (setup+solve)`, values: get(n2048, 'gaussian_total_ms') },
        { label: 'RBF n=2048 SRHT-PCG', sub: `${n2048[`cuda_${p}_srht_iters`]} iters (setup+solve)`, values: get(n2048, 'srht_total_ms') },
        { label: 'RBF n=4096 Gaussian-PCG', sub: `${n4096[`cuda_${p}_gaussian_iters`]} iters (vs unprec ${n4096[`cuda_${p}_unprecond_ms`]} ms)`, values: get(n4096, 'gaussian_total_ms') },
        { label: 'RBF n=4096 SRHT-PCG', sub: `${n4096[`cuda_${p}_srht_iters`]} iters (setup+solve)`, values: get(n4096, 'srht_total_ms') },
        { label: 'RBF n=4096 4-μ Reg Sweep', sub: '1 shared sketch, 4 μ solves', values: get(n4096, '4mu_reg_sweep_ms') },
        { label: 'Spiked 2D Laplacian 64²', sub: `Matrix-free (${spike[`cuda_${p}_nystrom_iters`]} iters)`, values: get(spike, 'nystrom_total_ms') },
      ],
      keys,
      lowerIsBetter: true,
    }
  }

  if (props.dataset === 'id_cur') {
    const map = new Map(idCur.benchmarks.map((b: any) => [b.name, b]))
    const b1 = (map.get('rbf_1024x1024_k32') as any).metrics
    const b2 = (map.get('rbf_2048x2048_k64') as any).metrics
    const b3 = (map.get('rbf_4096x2048_k64') as any).metrics
    const keys = p === 'f32' ? ['cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['cuda', 'wgpu_spirv']
    const get = (m: any, suffix: string) => ({
      cuda: m[`cuda_${p}_${suffix}`] ?? null,
      wgpu_spirv: m[`wgpu_spirv_${p}_${suffix}`] ?? null,
      wgpu_wgsl: p === 'f32' ? (m[`wgpu_wgsl_f32_${suffix}`] ?? null) : null,
    })
    return {
      rows: [
        { label: '1024² Rand ID (q=2, Col)', sub: 'k=32, rel_err=1.9e-3', values: get(b1, 'id_rand_q2_col_ms') },
        { label: '1024² Rand CUR (q=2, LS)', sub: 'k=32, rel_err=2.8e-3', values: get(b1, 'cur_rand_q2_ls_ms') },
        { label: '2048² Rand ID (q=2, Col)', sub: 'k=64, rel_err=6.7e-5', values: get(b2, 'id_rand_q2_col_ms') },
        { label: '2048² Rand CUR (q=2, LS)', sub: 'k=64, rel_err=9.2e-5', values: get(b2, 'cur_rand_q2_ls_ms') },
        { label: '2048² RSVD (q=2, Ref)', sub: 'k=64 dense reference', values: get(b2, 'rsvd_q2_ref_ms') },
        { label: '4096×2048 Rand ID (q=2)', sub: 'k=64 rectangular', values: get(b3, 'id_rand_q2_col_ms') },
        { label: '4096×2048 Rand CUR (LS)', sub: 'k=64 rectangular', values: get(b3, 'cur_rand_q2_ls_ms') },
      ],
      keys,
      lowerIsBetter: true,
    }
  }

  if (props.dataset === 'tensor') {
    const map = new Map(tensorBench.benchmarks.map((b: any) => [b.name, b]))
    const t64 = (map.get('tensor_3d_64x64x64') as any).metrics
    const t128 = (map.get('tensor_3d_128x128x128') as any).metrics
    const tt16 = (map.get('tt_smooth_4d_16x16x16x16') as any).metrics
    const tt32 = (map.get('tt_smooth_4d_32x32x32x32') as any).metrics
    const keys = p === 'f32' ? ['cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['cuda', 'wgpu_spirv']
    const tol = p === 'f64' ? 'tol1e6' : 'tol1e4'
    const get = (m: any, suffix: string) => ({
      cuda: m[`cuda_${p}_${suffix}`] ?? null,
      wgpu_spirv: m[`wgpu_spirv_${p}_${suffix}`] ?? null,
      wgpu_wgsl: p === 'f32' ? (m[`wgpu_wgsl_f32_${suffix}`] ?? null) : null,
    })
    return {
      rows: [
        { label: '3D 64³ ST-HOSVD (rSVD)', sub: 'r=8, 128× compression', values: get(t64, 'hosvd_rsvd_r8_ms') },
        { label: '3D 64³ CP-ALS (20 sweeps)', sub: 'R=8 canonical polyadic', values: get(t64, 'cp_als_20sweeps_r8_ms') },
        { label: '3D 128³ ST-HOSVD (rSVD)', sub: '2.1M elems, 585× compression', values: get(t128, 'hosvd_rsvd_r8_ms') },
        { label: '3D 128³ ST-HOSVD (Exact)', sub: 'Full GPU SVD reference', values: get(t128, 'hosvd_exact_r8_ms') },
        { label: '3D 128³ CP-ALS (20 sweeps)', sub: 'R=8 canonical polyadic', values: get(t128, 'cp_als_20sweeps_r8_ms') },
        { label: '4D 16⁴ TT-SVD', sub: '85–98× compression', values: get(tt16, `tt_svd_${tol}_ms`) },
        { label: '4D 32⁴ TT-SVD', sub: '1.05M elems, 683–780× comp', values: get(tt32, `tt_svd_${tol}_ms`) },
        { label: '4D 32⁴ TT-Round (1e-3)', sub: '1,311× compression', values: get(tt32, 'tt_round_tol1e3_ms') },
      ],
      keys,
      lowerIsBetter: true,
    }
  }

  if (props.dataset === 'trace') {
    const map = new Map(traceBench.benchmarks.map((b: any) => [b.name, b]))
    const rbf = (map.get('rbf_2048x2048') as any).metrics
    const l2d = (map.get('laplacian_2d_64x64_csr') as any).metrics
    const l3d = (map.get('laplacian_3d_24x24x24_csr') as any).metrics
    const keys = p === 'f32' ? ['native_cuda', 'cuda', 'wgpu_spirv', 'wgpu_wgsl'] : ['native_cuda', 'cuda', 'wgpu_spirv']
    const get = (m: any, suffix: string) => ({
      native_cuda: m[`native_cuda_${p}_${suffix}`] ?? null,
      cuda: m[`cuda_${p}_${suffix}`] ?? null,
      wgpu_spirv: m[`wgpu_spirv_${p}_${suffix}`] ?? null,
      wgpu_wgsl: p === 'f32' ? (m[`wgpu_wgsl_f32_${suffix}`] ?? null) : null,
    })
    return {
      rows: [
        { label: 'RBF 2048² Hutch++ (m=60)', sub: 'Dense trace (rel_err ~1e-7)', values: get(rbf, 'hutchpp_m60_ms') },
        { label: 'RBF 2048² XTrace (m=60)', sub: 'Exchangeable sphere probes', values: get(rbf, 'xtrace_sphere_m60_ms') },
        { label: 'RBF 2048² XTrace (m=120)', sub: 'rel_err ~1e-7', values: get(rbf, 'xtrace_sphere_m120_ms') },
        { label: 'CSR 2D 64² XTrace+XDiag', sub: 'm=60 trace + diagonal', values: get(l2d, 'xtrace_xdiag_rad_m60_ms') },
        { label: 'CSR 2D 64² SLQ logdet(A)', sub: 'Hutch++ SLQ (1,584 matvecs)', values: get(l2d, 'hutchpp_slq_logdet_ms') },
        { label: 'CSR 3D 24³ XTrace+XDiag', sub: 'n=13,824, m=60', values: get(l3d, 'xtrace_xdiag_rad_m60_ms') },
        { label: 'CSR 3D 24³ SLQ logdet(A)', sub: 'Hutch++ SLQ (1,584 matvecs)', values: get(l3d, 'hutchpp_slq_logdet_ms') },
      ],
      keys,
      lowerIsBetter: true,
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
  if (props.dataset === 'tensor_core' || props.dataset === 'tensor_core_backends') return `${val.toFixed(1)} TF/s`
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
