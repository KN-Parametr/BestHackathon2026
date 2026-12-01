import path from 'node:path'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const backend = env.VITE_BACKEND_URL || 'http://localhost:8000'

  return {
    plugins: [react(), tailwindcss()],
    resolve: { alias: { '@': path.resolve(import.meta.dirname, 'src') } },
    server: {
      proxy: {
        // Same contract as nginx in Docker: /api/* -> backend /*, WebSocket upgrades included.
        '/api': {
          target: backend,
          changeOrigin: true,
          ws: true,
          rewrite: (p) => p.replace(/^\/api/, '')
        }
      }
    }
  }
})
