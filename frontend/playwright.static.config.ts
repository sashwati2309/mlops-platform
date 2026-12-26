import { defineConfig, devices } from "@playwright/test";

/**
 * Tests the static demo as it is hosted: `build:demo` for a sub-path, served without any API or
 * SPA rewrite rules (`npm run test:static`). Reuses an existing build when `STATIC_DIST=1`.
 */
const BASE = "/driftwise/";
const PORT = 4174;
const serve = `node scripts/serve-static.mjs --base ${BASE} --port ${PORT}`;

export default defineConfig({
  testDir: "./e2e-static",
  outputDir: "./test-results",
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  timeout: 45_000,
  expect: { timeout: 15_000 },
  reporter: process.env.CI ? "github" : "list",
  use: {
    ...devices["Desktop Chrome"],
    baseURL: `http://localhost:${PORT}${BASE}`,
    trace: "retain-on-failure",
    locale: "en-US",
    timezoneId: "UTC",
  },
  webServer: {
    command: process.env.STATIC_DIST ? serve : `npm run build:demo && ${serve}`,
    env: { VITE_BASE: BASE },
    url: `http://localhost:${PORT}${BASE}`,
    reuseExistingServer: false,
    timeout: 180_000,
  },
});
