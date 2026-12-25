import { defineConfig } from 'vitepress'
import path from 'node:path'

export default defineConfig({
  title: 'libresparse',
  description: 'Portable GPU dense, sparse, spectral, optimization & distributed linear algebra in Rust (CUDA · HIP/ROCm · Metal · Vulkan SPIR-V · WebGPU)',
  base: '/libresparse/',
  cleanUrls: true,
  lastUpdated: true,
  ignoreDeadLinks: [/^\/api\//],

  head: [
    ['meta', { name: 'theme-color', content: '#2563eb' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:title', content: 'libresparse — Portable GPU Linear Algebra' }],
    ['meta', { property: 'og:description', content: 'Drop-in portable GPU dense, sparse, spectral, optimization & multi-GPU linear algebra built on CubeCL.' }],
  ],

  vite: {
    build: {
      // VitePress packs the full site's lazy-loaded local search index (@localSearchIndexroot, ~1.1 MB)
      // and the generated C/C++ API reference route chunks (~700-800 kB) as individual async chunks.
      chunkSizeWarningLimit: 1500,
    },
    plugins: process.env.CI
      ? [
          {
            name: 'vite-warnings-as-errors-in-ci',
            configResolved(config) {
              const origWarn = config.logger.warn.bind(config.logger)
              config.logger.warn = (msg, options) => {
                origWarn(msg, options)
                throw new Error(`Vite warning treated as error in CI: ${msg}`)
              }
              const origWarnOnce = config.logger.warnOnce.bind(config.logger)
              config.logger.warnOnce = (msg, options) => {
                origWarnOnce(msg, options)
                throw new Error(`Vite warning treated as error in CI: ${msg}`)
              }
            },
          },
        ]
      : [],
    resolve: {
      alias: {
        '@bench-data': path.resolve(__dirname, '../../benches/data'),
      },
    },
    server: {
      fs: {
        allow: [path.resolve(__dirname, '../..')],
      },
    },
  },

  themeConfig: {
    siteTitle: 'libresparse',

    nav: [
      { text: 'Guide', link: '/guide/getting-started' },
      { text: 'Modules', link: '/modules/dense' },
      { text: 'Benchmarks', link: '/benchmarks/' },
      { text: 'Bindings', link: '/bindings/c-cpp' },
      {
        text: 'API Reference',
        items: [
          {
            text: 'Rust API (Rustdoc)',
            link: '/api/libresparse/index.html',
            target: '_self',
          },
          {
            text: 'C / C++ API Reference',
            link: '/api-c/',
          },
          {
            text: 'Python API Reference',
            link: '/api-python/',
          },
        ],
      },
    ],

    sidebar: {
      '/guide/': [
        {
          text: 'Getting Started',
          items: [
            { text: 'Quickstart & Backends', link: '/guide/getting-started' },
            { text: 'Packaging & Distribution', link: '/guide/packaging' },
            { text: 'Architecture & Precision', link: '/guide/architecture' },
            { text: 'CI/CD & Self-Hosted Runners', link: '/guide/ci-and-runners' },
          ],
        },
        {
          text: 'Module Domains',
          items: [
            { text: 'Dense & Batched', link: '/modules/dense' },
            { text: 'Sparse Formats & Solvers', link: '/modules/sparse' },
            { text: 'Preconditioners & AMG', link: '/modules/preconditioners' },
            { text: 'Spectral, Randomized & Tensors', link: '/modules/spectral' },
            { text: 'Complex Arithmetic', link: '/modules/complex' },
            { text: 'Matrix Functions & Control', link: '/modules/matrix-functions' },
            { text: 'Optimization & Nonlinear', link: '/modules/optimization' },
            { text: 'Multi-GPU & Distributed', link: '/modules/distributed' },
          ],
        },
      ],
      '/modules/': [
        {
          text: 'Module Domains',
          items: [
            { text: 'Dense, Batched & Tensor Cores', link: '/modules/dense' },
            { text: 'Sparse Formats, SpBLAS & Solvers', link: '/modules/sparse' },
            { text: 'Preconditioners, AMG & Ordering', link: '/modules/preconditioners' },
            { text: 'Spectral, Randomized & Tensors', link: '/modules/spectral' },
            { text: 'Complex Arithmetic', link: '/modules/complex' },
            { text: 'Matrix Functions & Control', link: '/modules/matrix-functions' },
            { text: 'Optimization & Nonlinear', link: '/modules/optimization' },
            { text: 'Multi-GPU & Distributed', link: '/modules/distributed' },
          ],
        },
        {
          text: 'Language Bindings',
          items: [
            { text: 'C / C++ ABI Guide', link: '/bindings/c-cpp' },
            { text: 'C / C++ API Reference', link: '/api-c/' },
            { text: 'Python & DLPack Guide', link: '/bindings/python' },
            { text: 'Python API Reference', link: '/api-python/' },
          ],
        },
      ],
      '/bindings/': [
        {
          text: 'Language Bindings',
          items: [
            { text: 'C / C++ ABI Guide', link: '/bindings/c-cpp' },
            { text: 'C / C++ API Reference', link: '/api-c/' },
            { text: 'Python & Zero-Copy DLPack Guide', link: '/bindings/python' },
            { text: 'Python API Reference', link: '/api-python/' },
          ],
        },
        {
          text: 'Rust Guide',
          items: [
            { text: 'Quickstart & Backends', link: '/guide/getting-started' },
            { text: 'Benchmarks', link: '/benchmarks/' },
          ],
        },
      ],
      '/api-c/': [
        {
          text: 'C / C++ API Reference',
          items: [
            { text: 'Overview, Status & Types', link: '/api-c/' },
            { text: 'Core, Dense, Batched & Tensor Cores', link: '/api-c/core-and-dense' },
            { text: 'Sparse, Direct, Banded & Krylov', link: '/api-c/sparse-and-solvers' },
            { text: 'Spectral, Complex, Opt & Multi-GPU', link: '/api-c/spectral-complex-opt' },
          ],
        },
        {
          text: 'Other Language APIs',
          items: [
            { text: 'C / C++ Guide & Build', link: '/bindings/c-cpp' },
            { text: 'Python API Reference', link: '/api-python/' },
            { text: 'Rust API (Rustdoc)', link: '/api/libresparse/index.html', target: '_self' },
          ],
        },
      ],
      '/api-python/': [
        {
          text: 'Python API Reference',
          items: [
            { text: 'Overview, DLPack & Index', link: '/api-python/' },
            { text: 'Core, Sparse, Precond & Krylov', link: '/api-python/core-and-solvers' },
            { text: 'Spectral, Tensors, Opt & Multi-GPU', link: '/api-python/advanced-and-distributed' },
          ],
        },
        {
          text: 'Other Language APIs',
          items: [
            { text: 'Python & DLPack Guide', link: '/bindings/python' },
            { text: 'C / C++ API Reference', link: '/api-c/' },
            { text: 'Rust API (Rustdoc)', link: '/api/libresparse/index.html', target: '_self' },
          ],
        },
      ],
      '/benchmarks/': [
        {
          text: 'Benchmark Explorer',
          items: [
            { text: 'Overview & Headline Speedups', link: '/benchmarks/' },
            { text: 'Cross-Hardware (CUDA · AMD · Intel · Metal)', link: '/benchmarks/cross-hardware' },
            { text: 'Deep All-Methods Matrix (99 Workloads)', link: '/benchmarks/cross-hardware-deep' },
            { text: 'Dense, Batched & Tensor Cores', link: '/benchmarks/dense' },
            { text: 'Sparse, Formats, Direct & AMG', link: '/benchmarks/sparse' },
            { text: 'Spectral, Complex, MatFun & Opt', link: '/benchmarks/advanced' },
            { text: 'Multi-GPU (4× A100 NVLink)', link: '/benchmarks/distributed' },
          ],
        },
      ],
    },

    search: {
      provider: 'local',
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/greenbrettmichael/libresparse' },
    ],

    footer: {
      message: 'Dual-licensed under MIT or Apache-2.0. Built on CubeCL.',
      copyright: 'libresparse contributors',
    },
  },
})
