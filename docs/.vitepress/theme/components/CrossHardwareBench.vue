<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import crossHwRaw from '@bench-data/cross_hardware.json'
import crossHwDeepRaw from '@bench-data/cross_hardware_deep.json'

const props = withDefaults(defineProps<{ dataset?: 'core' | 'deep' }>(), {
  dataset: 'core',
})

interface WorkloadDef {
  id: string
  label: string
  category: string
  metric: 'gflops' | 'gb_s' | 'time_ms'
  unit: string
  higher_is_better: boolean
  description: string
}

interface ContenderDef {
  id: string
  label: string
  kind: 'libresparse' | 'native'
  execution: 'gpu' | 'cpu'
  backend: string
  color: string
}

interface CellResult {
  status: 'ok' | 'unsupported' | 'unavailable' | 'error'
  time_ms?: number
  gflops?: number
  gb_s?: number
  iterations?: number
  reason?: string
  notes?: string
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
  summary: Record<string, number>
}

interface CrossHwDataset {
  schema_version: number
  suite?: string
  generated_at: string
  git_sha: string
  platform_order: string[]
  workloads: WorkloadDef[]
  platforms: Record<string, PlatformData>
}

const isDeep = computed(() => props.dataset === 'deep')
const data = computed(
  () => (isDeep.value ? crossHwDeepRaw : crossHwRaw) as unknown as CrossHwDataset,
)

const platformOrder = computed(() => data.value.platform_order || Object.keys(data.value.platforms))
const hasAnyNative = computed(() =>
  platformOrder.value.some((pid) =>
    (data.value.platforms[pid]?.contenders ?? []).some(
      (c) => c.kind === 'native' && c.execution === 'gpu',
    ),
  ),
)
const selectedTab = ref<string>('overview')
const precision = ref<'f32' | 'f64'>('f32')
const selectedCategory = ref<string>('All')
const searchQuery = ref<string>('')
const enabledContenders = ref<Record<string, boolean>>({})

const activePlatform = computed<PlatformData | null>(() => {
  if (selectedTab.value === 'overview') return null
  return data.value.platforms[selectedTab.value] ?? null
})

watch(
  activePlatform,
  (plat) => {
    if (!plat) return
    const next: Record<string, boolean> = {}
    for (const c of plat.contenders) {
      next[c.id] = true
    }
    enabledContenders.value = next
  },
  { immediate: true },
)

const categories = computed(() => {
  const seen = new Set<string>()
  for (const w of data.value.workloads) seen.add(w.category)
  return ['All', ...Array.from(seen)]
})

const filteredWorkloads = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return data.value.workloads.filter((w) => {
    if (selectedCategory.value !== 'All' && w.category !== selectedCategory.value) return false
    if (!q) return true
    return (
      w.label.toLowerCase().includes(q) ||
      w.id.toLowerCase().includes(q) ||
      w.category.toLowerCase().includes(q) ||
      w.description.toLowerCase().includes(q)
    )
  })
})

function primaryMetric(w: WorkloadDef, cell: CellResult | undefined): number | null {
  if (!cell || cell.status !== 'ok') return null
  if (w.metric === 'gflops') return cell.gflops ?? null
  if (w.metric === 'gb_s') return cell.gb_s ?? null
  return cell.time_ms ?? null
}

function formatPrimary(w: WorkloadDef, cell: CellResult | undefined): string {
  const v = primaryMetric(w, cell)
  if (v === null) return '—'
  if (w.metric === 'time_ms') {
    return v >= 100 ? `${v.toFixed(1)} ms` : `${v.toFixed(2)} ms`
  }
  return v >= 100 ? `${v.toFixed(0)} ${w.unit}` : `${v.toFixed(1)} ${w.unit}`
}

function formatSecondary(w: WorkloadDef, cell: CellResult | undefined): string {
  if (!cell || cell.status !== 'ok') return ''
  const parts: string[] = []
  if (w.metric !== 'time_ms' && cell.time_ms !== undefined) {
    parts.push(`${cell.time_ms.toFixed(2)} ms`)
  }
  if (cell.iterations !== undefined) {
    parts.push(`${cell.iterations} iters`)
  }
  if (cell.notes) {
    parts.push(cell.notes)
  }
  return parts.join(' · ')
}

function statusBadgeText(cell: CellResult | undefined): string {
  if (!cell) return 'N/A'
  if (cell.status === 'unsupported') return 'Unsupported'
  if (cell.status === 'unavailable') return 'Unavailable'
  if (cell.status === 'error') return 'Error'
  return 'OK'
}

function rowBarMax(plat: PlatformData, w: WorkloadDef): number {
  let best = 0
  const row = plat.results[w.id]?.[precision.value] ?? {}
  for (const c of plat.contenders) {
    if (!enabledContenders.value[c.id]) continue
    const v = primaryMetric(w, row[c.id])
    if (v !== null && v > best) best = v
  }
  return best > 0 ? best : 1
}

function barWidthPct(plat: PlatformData, w: WorkloadDef, cell: CellResult | undefined): number {
  const v = primaryMetric(w, cell)
  if (v === null) return 0
  const maxVal = rowBarMax(plat, w)
  return Math.max(3, Math.min(100, (v / maxVal) * 100))
}

function toggleContender(id: string) {
  enabledContenders.value = {
    ...enabledContenders.value,
    [id]: !enabledContenders.value[id],
  }
}

interface OverviewCell {
  bestLibre: { label: string; value: string; raw: number | null; timeMs?: number } | null
  libreFallback: { status: string; label: string; reason?: string }
  bestNative: { label: string; value: string; raw: number | null; status: string; reason?: string } | null
  speedup: string | null
}

function overviewFor(pid: string, w: WorkloadDef): OverviewCell {
  const plat = data.value.platforms[pid]
  const defaultFallback = { status: 'unavailable', label: 'Unavailable', reason: 'Not captured yet' }
  if (!plat) return { bestLibre: null, libreFallback: defaultFallback, bestNative: null, speedup: null }
  const row = plat.results[w.id]?.[precision.value] ?? {}

  let bestLibre: OverviewCell['bestLibre'] = null
  let bestNative: OverviewCell['bestNative'] = null
  let fallbackCell: CellResult | undefined

  for (const c of plat.contenders) {
    const cell = row[c.id]
    if (!cell) continue
    if (c.kind === 'libresparse') {
      const v = primaryMetric(w, cell)
      if (v !== null) {
        const better =
          !bestLibre ||
          bestLibre.raw === null ||
          (w.higher_is_better ? v > bestLibre.raw : v < bestLibre.raw)
        if (better) {
          bestLibre = {
            label: c.label,
            value: formatPrimary(w, cell),
            raw: v,
            timeMs: cell.time_ms,
          }
        }
      } else if (!fallbackCell || (fallbackCell.status === 'unavailable' && cell.status !== 'unavailable')) {
        fallbackCell = cell
      }
    } else if (c.kind === 'native' && c.execution === 'gpu') {
      const v = primaryMetric(w, cell)
      if (v !== null) {
        const better =
          !bestNative ||
          bestNative.raw === null ||
          (w.higher_is_better ? v > bestNative.raw : v < bestNative.raw)
        if (better) {
          bestNative = {
            label: c.label,
            value: formatPrimary(w, cell),
            raw: v,
            status: 'ok',
          }
        }
      } else if (!bestNative) {
        bestNative = {
          label: c.label,
          value: statusBadgeText(cell),
          raw: null,
          status: cell.status,
          reason: cell.reason,
        }
      }
    }
  }

  let speedup: string | null = null
  if (bestLibre?.raw && bestNative?.raw) {
    const ratio = w.higher_is_better
      ? bestLibre.raw / bestNative.raw
      : bestNative.raw / bestLibre.raw
    speedup = `${ratio.toFixed(2)}×`
  }

  const libreFallback = fallbackCell
    ? {
        status: fallbackCell.status,
        label: statusBadgeText(fallbackCell),
        reason: fallbackCell.reason,
      }
    : defaultFallback

  return { bestLibre, libreFallback, bestNative, speedup }
}

function coverageCounts(pid: string, kind: 'libresparse' | 'native', execution: 'gpu' | 'cpu' | 'any') {
  const plat = data.value.platforms[pid]
  if (!plat) return { supported: 0, total: data.value.workloads.length }
  let supported = 0
  for (const w of data.value.workloads) {
    const row = plat.results[w.id]?.[precision.value] ?? {}
    const anyOk = plat.contenders.some(
      (c) =>
        c.kind === kind &&
        (execution === 'any' || c.execution === execution) &&
        row[c.id]?.status === 'ok',
    )
    if (anyOk) supported += 1
  }
  return { supported, total: data.value.workloads.length }
}
</script>

<template>
  <div class="chw-card">
    <div class="chw-header">
      <div>
        <div class="chw-title">
          {{
            isDeep
              ? 'Deep All-Methods Cross-Hardware Matrix (CUDA · AMD · Intel · Apple Metal)'
              : 'Cross-Hardware Benchmark Matrix (CUDA · AMD · Intel · Apple Metal)'
          }}
        </div>
        <div class="chw-subtitle">
          {{ data.workloads.length }} standardized workloads ·
          {{
            isDeep
              ? 'Every libresparse GPU backend across all 4 hardware platforms (uncaptured or unsupported backends are explicitly reported).'
              : 'Every unsupported or unavailable backend / native library is explicitly reported with its reason.'
          }}
        </div>
      </div>
      <div class="chw-controls">
        <input
          v-if="isDeep"
          v-model="searchQuery"
          type="search"
          class="chw-search"
          placeholder="Filter methods (e.g. ldlt, amg, svd, complex)…"
          aria-label="Filter benchmark workloads"
        />
        <div class="chw-seg">
          <button :class="{ active: precision === 'f32' }" @click="precision = 'f32'">f32</button>
          <button :class="{ active: precision === 'f64' }" @click="precision = 'f64'">f64</button>
        </div>
      </div>
    </div>

    <div class="chw-tabs">
      <button
        class="chw-tab"
        :class="{ active: selectedTab === 'overview' }"
        @click="selectedTab = 'overview'"
      >
        All 4 Platforms (Summary)
      </button>
      <button
        v-for="pid in platformOrder"
        :key="pid"
        class="chw-tab"
        :class="{ active: selectedTab === pid }"
        @click="selectedTab = pid"
      >
        {{ data.platforms[pid].short_label }}
      </button>
    </div>

    <div class="chw-cat-bar">
      <button
        v-for="cat in categories"
        :key="cat"
        class="chw-cat-chip"
        :class="{ active: selectedCategory === cat }"
        @click="selectedCategory = cat"
      >
        {{ cat }}
      </button>
      <span v-if="isDeep" class="chw-count-pill">
        Showing {{ filteredWorkloads.length }} / {{ data.workloads.length }}
      </span>
    </div>

    <!-- ALL PLATFORMS SUMMARY VIEW -->
    <div v-if="selectedTab === 'overview'" class="chw-overview">
      <div class="chw-hw-grid">
        <div v-for="pid in platformOrder" :key="pid" class="chw-hw-tile">
          <div class="chw-hw-tile-top">
            <strong>{{ data.platforms[pid].short_label }}</strong>
            <span class="chw-pill">{{ data.platforms[pid].gpu_class }}</span>
          </div>
          <div class="chw-hw-gpu">{{ data.platforms[pid].hardware.gpu }}</div>
          <div class="chw-hw-meta">
            {{ data.platforms[pid].hardware.driver }} · {{ data.platforms[pid].hardware.host }}
          </div>
          <div class="chw-hw-cov">
            <span>
              libresparse GPU ({{ precision }}):
              <strong>{{ coverageCounts(pid, 'libresparse', 'gpu').supported }}/{{ coverageCounts(pid, 'libresparse', 'gpu').total }}</strong>
            </span>
            <span v-if="hasAnyNative">
              Native GPU ({{ precision }}):
              <strong>{{ coverageCounts(pid, 'native', 'gpu').supported }}/{{ coverageCounts(pid, 'native', 'gpu').total }}</strong>
            </span>
          </div>
        </div>
      </div>

      <div class="chw-table-wrap">
        <table class="chw-table">
          <thead>
            <tr>
              <th>Workload</th>
              <th v-for="pid in platformOrder" :key="pid">
                {{ data.platforms[pid].short_label }}
                <div class="chw-th-sub">
                  {{ hasAnyNative ? 'Best libresparse GPU / Native GPU' : 'Best libresparse GPU backend' }}
                </div>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="w in filteredWorkloads" :key="w.id">
              <td>
                <div class="chw-w-label">{{ w.label }}</div>
                <div class="chw-w-sub">{{ w.category }} · {{ w.higher_is_better ? 'higher is better' : 'lower is better' }}</div>
              </td>
              <td v-for="pid in platformOrder" :key="pid">
                <div class="chw-ov-cell">
                  <div v-if="overviewFor(pid, w).bestLibre" class="chw-ov-libre">
                    <strong>{{ overviewFor(pid, w).bestLibre!.value }}</strong>
                    <span v-if="overviewFor(pid, w).speedup" class="chw-speedup">
                      {{ overviewFor(pid, w).speedup }}
                    </span>
                    <div v-if="!hasAnyNative" class="chw-ov-backend">
                      {{ overviewFor(pid, w).bestLibre!.label }}
                    </div>
                  </div>
                  <div
                    v-else
                    class="chw-badge"
                    :class="`chw-badge-${overviewFor(pid, w).libreFallback.status}`"
                    :title="overviewFor(pid, w).libreFallback.reason"
                  >
                    {{ overviewFor(pid, w).libreFallback.label }} ({{ precision }})
                  </div>
                  <div v-if="overviewFor(pid, w).bestNative" class="chw-ov-native">
                    <template v-if="overviewFor(pid, w).bestNative!.status === 'ok'">
                      Native: {{ overviewFor(pid, w).bestNative!.value }}
                    </template>
                    <template v-else>
                      <span
                        class="chw-badge"
                        :class="`chw-badge-${overviewFor(pid, w).bestNative!.status}`"
                        :title="overviewFor(pid, w).bestNative!.reason"
                      >
                        Native: {{ overviewFor(pid, w).bestNative!.value }}
                      </span>
                    </template>
                  </div>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- SINGLE PLATFORM DEEP-DIVE VIEW -->
    <div v-else-if="activePlatform" class="chw-platform">
      <div class="chw-banner">
        <div>
          <div class="chw-banner-gpu">{{ activePlatform.hardware.gpu }}</div>
          <div class="chw-banner-meta">
            {{ activePlatform.hardware.driver }} · {{ activePlatform.hardware.os }} ({{ activePlatform.hardware.arch }}) · host: <code>{{ activePlatform.hardware.host }}</code> · commit <code>{{ activePlatform.hardware.git_sha }}</code>
          </div>
        </div>
        <div class="chw-banner-stats">
          <span class="chw-badge chw-badge-ok">{{ activePlatform.summary.ok || 0 }} Measured</span>
          <span class="chw-badge chw-badge-unsupported">{{ activePlatform.summary.unsupported || 0 }} Unsupported</span>
          <span class="chw-badge chw-badge-unavailable">{{ activePlatform.summary.unavailable || 0 }} Unavailable</span>
          <span v-if="(activePlatform.summary.error || 0) > 0" class="chw-badge chw-badge-error">
            {{ activePlatform.summary.error }} Error
          </span>
        </div>
      </div>

      <div class="chw-legend">
        <button
          v-for="c in activePlatform.contenders"
          :key="c.id"
          class="chw-chip"
          :class="{ off: !enabledContenders[c.id] }"
          @click="toggleContender(c.id)"
        >
          <span class="chw-dot" :style="{ background: c.color }" />
          <span>{{ c.label }}</span>
          <span class="chw-exec-tag">{{ c.execution.toUpperCase() }}</span>
        </button>
      </div>

      <div class="chw-bars">
        <div v-for="w in filteredWorkloads" :key="w.id" class="chw-bar-row">
          <div class="chw-bar-head">
            <span class="chw-w-label">{{ w.label }}</span>
            <span class="chw-w-sub">{{ w.description }} ({{ w.higher_is_better ? 'higher is better' : 'lower is better' }})</span>
          </div>
          <div class="chw-bar-list">
            <template v-for="c in activePlatform.contenders" :key="c.id">
              <div v-if="enabledContenders[c.id]" class="chw-bar-item">
                <div class="chw-bar-name">{{ c.label }}</div>
                <div class="chw-bar-track">
                  <template v-if="activePlatform.results[w.id]?.[precision]?.[c.id]?.status === 'ok'">
                    <div
                      class="chw-bar-fill"
                      :style="{
                        width: barWidthPct(activePlatform, w, activePlatform.results[w.id][precision][c.id]) + '%',
                        background: c.color,
                      }"
                    />
                    <span class="chw-bar-val">
                      {{ formatPrimary(w, activePlatform.results[w.id][precision][c.id]) }}
                      <span
                        v-if="formatSecondary(w, activePlatform.results[w.id][precision][c.id])"
                        class="chw-bar-sec"
                      >
                        ({{ formatSecondary(w, activePlatform.results[w.id][precision][c.id]) }})
                      </span>
                    </span>
                  </template>
                  <template v-else>
                    <span
                      class="chw-badge"
                      :class="`chw-badge-${activePlatform.results[w.id]?.[precision]?.[c.id]?.status || 'unavailable'}`"
                    >
                      {{ statusBadgeText(activePlatform.results[w.id]?.[precision]?.[c.id]) }}
                    </span>
                    <span class="chw-reason">
                      {{ activePlatform.results[w.id]?.[precision]?.[c.id]?.reason || 'Not recorded' }}
                    </span>
                  </template>
                </div>
              </div>
            </template>
          </div>
        </div>
      </div>

      <details class="chw-details" :open="!isDeep">
        <summary>Full Data & Capability Matrix ({{ activePlatform.short_label }}, {{ precision }})</summary>
        <div class="chw-table-wrap">
          <table class="chw-table">
            <thead>
              <tr>
                <th>Workload</th>
                <th v-for="c in activePlatform.contenders" :key="c.id">{{ c.label }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="w in filteredWorkloads" :key="w.id">
                <td>
                  <div class="chw-w-label">{{ w.label }}</div>
                  <div class="chw-w-sub">{{ w.category }}</div>
                </td>
                <td v-for="c in activePlatform.contenders" :key="c.id">
                  <template v-if="activePlatform.results[w.id]?.[precision]?.[c.id]?.status === 'ok'">
                    <div class="chw-cell-ok">{{ formatPrimary(w, activePlatform.results[w.id][precision][c.id]) }}</div>
                    <div v-if="formatSecondary(w, activePlatform.results[w.id][precision][c.id])" class="chw-cell-sub">
                      {{ formatSecondary(w, activePlatform.results[w.id][precision][c.id]) }}
                    </div>
                  </template>
                  <template v-else>
                    <span
                      class="chw-badge"
                      :class="`chw-badge-${activePlatform.results[w.id]?.[precision]?.[c.id]?.status || 'unavailable'}`"
                      :title="activePlatform.results[w.id]?.[precision]?.[c.id]?.reason"
                    >
                      {{ statusBadgeText(activePlatform.results[w.id]?.[precision]?.[c.id]) }}
                    </span>
                    <div class="chw-cell-reason">
                      {{ activePlatform.results[w.id]?.[precision]?.[c.id]?.reason }}
                    </div>
                  </template>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </div>

    <div class="chw-footer">
      Dataset: <code>{{ isDeep ? 'benches/data/cross_hardware_deep.json' : 'benches/data/cross_hardware.json' }}</code> · Generated {{ data.generated_at }} (commit <code>{{ data.git_sha }}</code>)
    </div>
  </div>
</template>

<style scoped>
.chw-card {
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  padding: 18px 20px;
  background: var(--vp-c-bg-soft);
  margin: 18px 0;
}
.chw-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  flex-wrap: wrap;
}
.chw-title {
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}
.chw-subtitle {
  font-size: 0.85rem;
  color: var(--vp-c-text-2);
  margin-top: 2px;
}
.chw-seg {
  display: inline-flex;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  overflow: hidden;
  background: var(--vp-c-bg);
}
.chw-seg button {
  padding: 5px 12px;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--vp-c-text-2);
  background: transparent;
  cursor: pointer;
}
.chw-seg button.active {
  background: var(--vp-c-brand-1);
  color: #fff;
}
.chw-tabs {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin-top: 14px;
  border-bottom: 1px solid var(--vp-c-divider);
  padding-bottom: 10px;
}
.chw-tab {
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 0.84rem;
  font-weight: 600;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  cursor: pointer;
}
.chw-tab.active {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
}
.chw-cat-bar {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin: 12px 0;
}
.chw-cat-chip {
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  cursor: pointer;
}
.chw-cat-chip.active {
  background: var(--vp-c-text-1);
  color: var(--vp-c-bg);
  border-color: var(--vp-c-text-1);
}
.chw-hw-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.chw-hw-tile {
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 12px;
}
.chw-hw-tile-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.chw-pill {
  font-size: 0.72rem;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 999px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.chw-hw-gpu {
  font-size: 0.86rem;
  font-weight: 600;
  margin-top: 4px;
  color: var(--vp-c-text-1);
}
.chw-hw-meta {
  font-size: 0.76rem;
  color: var(--vp-c-text-3);
  margin-top: 2px;
}
.chw-hw-cov {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin-top: 8px;
  font-size: 0.78rem;
  color: var(--vp-c-text-2);
}
.chw-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 12px;
}
.chw-banner-gpu {
  font-weight: 700;
  font-size: 0.96rem;
}
.chw-banner-meta {
  font-size: 0.78rem;
  color: var(--vp-c-text-2);
}
.chw-banner-stats {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.chw-legend {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.chw-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.8rem;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  cursor: pointer;
}
.chw-chip.off {
  opacity: 0.42;
}
.chw-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
}
.chw-exec-tag {
  font-size: 0.68rem;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.chw-bars {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.chw-bar-row {
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 10px 14px;
}
.chw-bar-head {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}
.chw-w-label {
  font-weight: 600;
  font-size: 0.88rem;
  color: var(--vp-c-text-1);
}
.chw-w-sub {
  font-size: 0.76rem;
  color: var(--vp-c-text-3);
}
.chw-bar-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.chw-bar-item {
  display: grid;
  grid-template-columns: 230px 1fr;
  gap: 10px;
  align-items: center;
}
@media (max-width: 720px) {
  .chw-bar-item {
    grid-template-columns: 1fr;
    gap: 4px;
  }
}
.chw-bar-name {
  font-size: 0.8rem;
  color: var(--vp-c-text-2);
}
.chw-bar-track {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  min-height: 22px;
}
.chw-bar-fill {
  height: 14px;
  border-radius: 4px;
  min-width: 6px;
  max-width: 60%;
  transition: width 0.25s ease;
}
.chw-bar-val {
  font-family: var(--vp-font-family-mono);
  font-size: 0.8rem;
  font-weight: 600;
}
.chw-bar-sec {
  font-weight: 400;
  color: var(--vp-c-text-3);
}
.chw-reason {
  font-size: 0.76rem;
  color: var(--vp-c-text-2);
}
.chw-badge {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 6px;
}
.chw-badge-ok {
  background: rgba(22, 163, 74, 0.14);
  color: #15803d;
}
.chw-badge-unsupported {
  background: rgba(217, 119, 6, 0.15);
  color: #b45309;
}
.chw-badge-unavailable {
  background: rgba(100, 116, 139, 0.16);
  color: #475569;
}
.chw-badge-error {
  background: rgba(220, 38, 38, 0.14);
  color: #b91c1c;
}
.chw-details {
  margin-top: 16px;
}
.chw-details summary {
  cursor: pointer;
  font-weight: 600;
  font-size: 0.88rem;
  margin-bottom: 8px;
}
.chw-table-wrap {
  overflow-x: auto;
}
.chw-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8rem;
  background: var(--vp-c-bg);
}
.chw-table th,
.chw-table td {
  border: 1px solid var(--vp-c-divider);
  padding: 8px 10px;
  vertical-align: top;
  text-align: left;
}
.chw-th-sub {
  font-size: 0.7rem;
  font-weight: 400;
  color: var(--vp-c-text-3);
}
.chw-cell-ok {
  font-family: var(--vp-font-family-mono);
  font-weight: 600;
}
.chw-cell-sub {
  font-size: 0.73rem;
  color: var(--vp-c-text-3);
}
.chw-cell-reason {
  font-size: 0.72rem;
  color: var(--vp-c-text-2);
  margin-top: 3px;
  max-width: 240px;
}
.chw-ov-cell {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.chw-ov-libre {
  font-family: var(--vp-font-family-mono);
}
.chw-speedup {
  margin-left: 6px;
  font-size: 0.74rem;
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
}
.chw-ov-native {
  font-size: 0.75rem;
  color: var(--vp-c-text-2);
}
.chw-ov-backend {
  font-family: var(--vp-font-family-base);
  font-size: 0.72rem;
  color: var(--vp-c-text-3);
  margin-top: 2px;
}
.chw-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.chw-search {
  padding: 5px 10px;
  border-radius: 8px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 0.82rem;
  min-width: 240px;
}
.chw-search:focus {
  outline: none;
  border-color: var(--vp-c-brand-1);
}
.chw-count-pill {
  margin-left: auto;
  font-size: 0.76rem;
  color: var(--vp-c-text-3);
  align-self: center;
}
.chw-footer {
  margin-top: 14px;
  font-size: 0.76rem;
  color: var(--vp-c-text-3);
}
</style>
