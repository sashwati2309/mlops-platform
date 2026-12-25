/// <reference types="vitest/config" />
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// Modes:
//   development (default) — talks to the real API through the dev proxy
//   mock                  — `npm run dev:mock`, MSW intercepts every request in the browser
//   demo                  — `npm run build:demo`, static build with MSW baked in
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiTarget = env.DRIFTWISE_API_URL ?? "http://localhost:8000";
  const mockMode = mode === "mock" || mode === "demo";

  return {
    base: env.VITE_BASE ?? "/",
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: { "@": path.resolve(import.meta.dirname, "src") },
    },
    define: mockMode ? { "import.meta.env.VITE_API_MOCK": JSON.stringify("true") } : {},
    server: {
      port: 5173,
      strictPort: true,
      proxy: mockMode
        ? undefined
        : {
            "/api": { target: apiTarget, changeOrigin: true },
            "/healthz": { target: apiTarget, changeOrigin: true },
            "/readyz": { target: apiTarget, changeOrigin: true },
            "/metrics": { target: apiTarget, changeOrigin: true },
          },
    },
    preview: { port: 4173, strictPort: true },
    build: {
      target: "es2022",
      sourcemap: true,
      chunkSizeWarningLimit: 900,
      rolldownOptions: {
        output: {
          advancedChunks: {
            groups: [
              {
                name: "react",
                test: /node_modules[\\/](react|react-dom|react-router|scheduler)[\\/]/,
              },
              {
                name: "charts",
                test: /node_modules[\\/](recharts|d3-[^\\/]+|victory-vendor)[\\/]/,
              },
              { name: "radix", test: /node_modules[\\/](@radix-ui|radix-ui)[\\/]/ },
              {
                name: "msw",
                test: /node_modules[\\/](msw|@mswjs|@bundled-es-modules|outvariant|strict-event-emitter|headers-polyfill)[\\/]/,
              },
            ],
          },
        },
      },
    },
    test: {
      globals: true,
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      // Only the design-token stylesheet is loaded (raw) by tests — see src/styles/contrast.test.ts.
      css: { include: [/globals\.css/] },
      include: ["src/**/*.test.{ts,tsx}"],
      // Generous because CI runners and dev machines are often shared: the a11y sweep renders and
      // audits a dozen pages in one test. A hung test still fails, just later.
      testTimeout: 30_000,
      coverage: {
        provider: "v8",
        include: ["src/**/*.{ts,tsx}"],
        exclude: [
          "src/**/*.test.{ts,tsx}",
          "src/test/**",
          "src/main.tsx",
          "src/vite-env.d.ts",
          "src/mocks/browser.ts",
          "src/pages/dev/**",
        ],
        reporter: ["text-summary", "text", "html", "json-summary"],
        thresholds: { lines: 70, statements: 70, functions: 65, branches: 60 },
      },
    },
  };
});
