import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import BenchmarkChart from './components/BenchmarkChart.vue'
import CrossHardwareBench from './components/CrossHardwareBench.vue'
import LandingCrossHardware from './components/LandingCrossHardware.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('BenchmarkChart', BenchmarkChart)
    app.component('CrossHardwareBench', CrossHardwareBench)
    app.component('LandingCrossHardware', LandingCrossHardware)
  },
} satisfies Theme
