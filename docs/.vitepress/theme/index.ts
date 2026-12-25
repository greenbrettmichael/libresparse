import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import BenchmarkChart from './components/BenchmarkChart.vue'
import CrossHardwareBench from './components/CrossHardwareBench.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('BenchmarkChart', BenchmarkChart)
    app.component('CrossHardwareBench', CrossHardwareBench)
  },
} satisfies Theme
