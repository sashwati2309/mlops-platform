/// <reference types="vitest/config" />
import { copyFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";

/**
 * `public/mockServiceWorker.js` (MSW's worker, kept in `public/` so `msw init` can update it) is
 * only needed by mock builds; drop it from the production bundle.
 */
function dropMockWorker(): Plugin {
  let outDir = "dist";
  return {
    name: "driftwise:drop-mock-worker",
    apply: "build",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    closeBundle() {
      rmSync(path.join(outDir, "mockServiceWorker.js"), { force: true });
    },
  };
}

/**
 * Lets hosts without rewrite rules (GitHub Pages, S3) serve the demo's deep links: they answer
 * unknown paths with `404.html`. `.nojekyll` makes GitHub Pages publish every file unprocessed.
 */
function staticHostFiles(): Plugin {
  let outDir = "dist";
  return {
    name: "driftwise:static-host-files",
    apply: "build",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    closeBundle() {
      copyFileSync(path.join(outDir, "index.html"), path.join(outDir, "404.html"));
      writeFileSync(path.join(outDir, ".nojekyll"), "");
    },
  };
}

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
    plugins: [react(), tailwindcss(), mockMode ? staticHostFiles() : dropMockWorker()],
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
      // Production ships no source maps (nothing to serve); the static demo build keeps them.
      sourcemap: mockMode,
      // Vite's default 500 kB chunk warning stays on: routes are lazy and vendors are split below,
      // so the largest chunk (charts, ≈ 470 kB / 130 kB gzip, only on chart pages) fits under it.
      rolldownOptions: {
        output: {
          codeSplitting: {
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
