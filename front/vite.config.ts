import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 后端默认跑在 127.0.0.1:8000。前端一律使用同源相对路径，
// 由开发服务器把 /research（含子路径与 SSE）与 /healthz 代理过去。
const backend = process.env.VITE_BACKEND ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/research': {
        target: backend,
        changeOrigin: true,
        // SSE：关闭代理层缓冲，保持流式转发
        configure: (proxy) => {
          proxy.on('proxyRes', (proxyRes) => {
            if (proxyRes.headers['content-type']?.includes('text/event-stream')) {
              proxyRes.headers['cache-control'] = 'no-cache, no-transform'
              proxyRes.headers['x-accel-buffering'] = 'no'
            }
          })
        },
      },
      '/healthz': { target: backend, changeOrigin: true },
      '/knowledge-base': { target: backend, changeOrigin: true },
    },
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 900,
  },
})
