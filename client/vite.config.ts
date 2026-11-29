import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The backend (FastAPI) runs on :8000 by default. Point elsewhere with VITE_API_TARGET.
const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: { '/api': { target, changeOrigin: true } },
  },
  preview: {
    port: 4173,
    proxy: { '/api': { target, changeOrigin: true } },
  },
  build: { outDir: 'dist', sourcemap: false },
});
