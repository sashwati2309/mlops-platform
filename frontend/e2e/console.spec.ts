import { expect, test, type Page } from "@playwright/test";
import { api, settle, startSignedIn, type Role } from "./support";

/**
 * Every route renders without a console error or warning (React key/prop warnings, React Router's
 * HydrateFallback warning, uncontrolled→controlled inputs, failed requests such as a viewer's 403
 * on /api-keys, uncaught exceptions…). Messages from tooling that isn't part of the console are
 * allowed explicitly below.
 */
const KNOWN_NOISE: RegExp[] = [
  /Download the React DevTools/, // React dev build hint (info in some versions)
  /^\[vite\]/, // Vite dev-server client
  /^\[MSW\]/, // Mock Service Worker start-up banner in mock mode
];

function collectConsole(page: Page): string[] {
  const problems: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() !== "error" && msg.type() !== "warning") return;
    const text = msg.text();
    if (KNOWN_NOISE.some((re) => re.test(text))) return;
    problems.push(`${msg.type()}: ${text}`);
  });
  page.on("pageerror", (err) => problems.push(`uncaught: ${err.message}`));
  return problems;
}

const ROUTES: { path: string; as?: Role }[] = [
  { path: "/" },
  { path: "/map" },
  { path: "/live" },
  { path: "/models" },
  { path: "/models/iris-classifier" },
  { path: "/models/iris-classifier/versions" },
  { path: "/models/iris-classifier/monitoring" },
  { path: "/models/iris-classifier/predictions" },
  { path: "/models/iris-classifier/policy" },
  { path: "/models/iris-classifier/versions/4" },
  { path: "/models/iris-classifier/versions/5" },
  { path: "/models/iris-classifier/versions/4/card" },
  { path: "/models/iris-classifier/batch" },
  { path: "/map?model=iris-classifier&layer=lineage" },
  { path: "/models/breast-cancer-screening/versions/4" },
  { path: "/models/iris-classifier/compare?versions=3,4,5" },
  { path: "/experiments" },
  { path: "/jobs" },
  { path: "/jobs/1" },
  { path: "/monitoring" },
  { path: "/monitoring/reports/1" },
  { path: "/playground" },
  { path: "/connect" },
  { path: "/datasets" },
  { path: "/datasets/1" },
  { path: "/activity" },
  { path: "/settings/profile" },
  { path: "/settings/appearance" },
  { path: "/settings/api-keys" },
  { path: "/settings/users" },
  { path: "/settings/alerts" },
  { path: "/settings/features" },
  { path: "/settings/system" },
  // Viewers: read-only pages must not provoke 403s (e.g. listing API keys).
  { path: "/", as: "viewer" },
  { path: "/playground", as: "viewer" },
  { path: "/connect", as: "viewer" },
  { path: "/settings/api-keys", as: "viewer" },
  { path: "/settings/users", as: "viewer" },
  { path: "/settings/alerts", as: "viewer" },
  { path: "/models/iris-classifier/policy", as: "viewer" },
];

test.describe("console stays clean", () => {
  for (const { path, as = "admin" } of ROUTES) {
    test(`${path} as ${as}`, async ({ page }) => {
      const problems = collectConsole(page);
      await startSignedIn(page, as);
      await page.goto(path);
      await settle(page, 300);
      expect(problems, `console problems on ${path}`).toEqual([]);
    });
  }

  test("a run detail page", async ({ page }) => {
    const problems = collectConsole(page);
    await startSignedIn(page, "admin");
    await page.goto("/experiments");
    await settle(page, 0);
    const [run] = await api<{ run_id: string }[]>(page, "/runs?limit=1");
    await page.goto(`/runs/${run!.run_id}`);
    await settle(page, 300);
    expect(problems).toEqual([]);
  });

  test("the sign-in page", async ({ page }) => {
    const problems = collectConsole(page);
    await page.goto("/login");
    await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
    await page.waitForLoadState("networkidle");
    expect(problems).toEqual([]);
  });
});
