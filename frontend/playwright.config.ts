import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests run against the console in mock mode (MSW in the browser), so they need no
 * backend. By default Playwright starts `npm run dev:mock` itself.
 *
 * Set `PW_BASE_URL` (or the older `E2E_BASE_URL`) to test a server that is already running — e.g. a
 * `vite preview` of the demo build, or when the browser runs inside the Playwright Docker image with
 * `--network host` (see "End-to-end tests" in frontend/README.md).
 *
 * Opt-in specs: `SCREENSHOTS=1` (docs screenshots) and `DEMO_TOUR=1` (recorded demo tour).
 */
const PORT = Number(process.env.PW_PORT ?? 5173);
const externalBaseURL = process.env.PW_BASE_URL ?? process.env.E2E_BASE_URL;
const baseURL = externalBaseURL ?? `http://localhost:${PORT}`;
const workers = process.env.PW_WORKERS ? Number(process.env.PW_WORKERS) : undefined;

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: workers ?? (process.env.CI ? 2 : undefined),
  timeout: 45_000,
  expect: { timeout: 10_000 },
  reporter: process.env.CI
    ? [["github"], ["html", { open: "never" }]]
    : [["list"], ["html", { open: "never" }]],
  use: {
    baseURL,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    colorScheme: "dark",
    // Assertions use English copy and en-US number/date formatting.
    locale: "en-US",
    timezoneId: "UTC",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
    {
      // Only tests tagged @mobile run on the phone-sized project.
      name: "mobile",
      use: { ...devices["Pixel 7"] },
      grep: /@mobile/,
    },
  ],
  webServer: externalBaseURL
    ? undefined
    : {
        command: `npm run dev:mock -- --port ${PORT} --strictPort`,
        url: baseURL,
        reuseExistingServer: !process.env.CI,
        timeout: 120_000,
      },
});
