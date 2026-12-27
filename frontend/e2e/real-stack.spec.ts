import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { api, pageHeading, settle, signInWithForm } from "./support";

/**
 * Smoke test against a REAL backend (no mocks): `driftwise dev --demo` + `npm run dev`, or the
 * Docker stack. Opt-in:
 *
 *   E2E_REAL_STACK=1 PW_BASE_URL=http://localhost:5173 npx playwright test real-stack --project=chromium
 *
 * Set REAL_SHOTS_DIR to also save a dark screenshot of each page for visual comparison with mocks.
 */
test.skip(!process.env.E2E_REAL_STACK, "set E2E_REAL_STACK=1 with a running backend");
test.use({ viewport: { width: 1440, height: 900 } });

const SHOTS = process.env.REAL_SHOTS_DIR;

async function shot(page: Page, name: string) {
  await settle(page);
  if (SHOTS) await page.screenshot({ path: path.join(SHOTS, `${name}.png`) });
}

type ModelSummary = { name: string; champion: { version: number } | null };
type Report = { id: number; dataset_drift: boolean; n_drifted: number };

test("real backend: sign in, browse, open a drift report and predict", async ({ page }) => {
  test.setTimeout(120_000);
  await page.addInitScript(() => localStorage.setItem("driftwise.theme", "dark"));
  await signInWithForm(page, "admin");
  await shot(page, "overview");

  const models = await api<ModelSummary[]>(page, "/models");
  expect(models.length).toBeGreaterThan(0);
  const model = models.find((m) => m.champion) ?? models[0]!;

  await page.goto(`/models/${model.name}`);
  await expect(page.getByText("Champion metrics")).toBeVisible();
  await shot(page, "model-detail");

  const reports = await api<Report[]>(page, `/models/${model.name}/drift/reports?limit=100`);
  const report = [...reports].sort((a, b) => b.n_drifted - a.n_drifted)[0];
  if (report) {
    await page.goto(`/monitoring/reports/${report.id}`);
    await expect(pageHeading(page, `Drift report #${report.id}`)).toBeVisible();
    await shot(page, "drift-report");
  }

  await page.goto(`/playground?model=${model.name}`);
  await expect(pageHeading(page, "Playground")).toBeVisible();
  await page.getByRole("button", { name: "Predict" }).click();
  await expect(page.getByRole("list", { name: "Class probabilities" })).toBeVisible();
  await page.waitForTimeout(600);
  await shot(page, "playground");
});

type Versions = { version: number }[];
type JobList = { items: { id: number }[] };
type Run = { run_id: string };
type Dataset = { id: number };

test("real backend: every route renders without crashing or error states", async ({ page }) => {
  test.setTimeout(180_000);
  await signInWithForm(page, "admin");
  const models = await api<ModelSummary[]>(page, "/models");
  const name = (models.find((m) => m.champion) ?? models[0]!).name;
  const versions = await api<Versions>(page, `/models/${name}/versions`);
  const jobs = await api<JobList>(page, "/jobs?limit=5");
  const runs = await api<Run[]>(page, "/runs?limit=5");
  const datasets = await api<Dataset[]>(page, "/datasets");
  const reports = await api<Report[]>(page, `/models/${name}/drift/reports?limit=5`);

  const routes = [
    "/",
    "/models",
    ...["", "/versions", "/monitoring", "/predictions", "/policy"].map(
      (t) => `/models/${name}${t}`,
    ),
    versions[0] && `/models/${name}/versions/${versions[0].version}`,
    versions.length > 1 &&
      `/models/${name}/compare?versions=${versions
        .slice(0, 2)
        .map((v) => v.version)
        .join(",")}`,
    "/experiments",
    runs[0] && `/runs/${runs[0].run_id}`,
    "/jobs",
    jobs.items[0] && `/jobs/${jobs.items[0].id}`,
    "/monitoring",
    reports[0] && `/monitoring/reports/${reports[0].id}`,
    "/playground",
    "/datasets",
    datasets[0] && `/datasets/${datasets[0].id}`,
    "/activity",
    ...["profile", "appearance", "api-keys", "users", "alerts", "features", "ai", "system"].map(
      (s) => `/settings/${s}`,
    ),
  ].filter((r): r is string => typeof r === "string");

  const failures: string[] = [];
  page.on("pageerror", (err) => failures.push(`${page.url()}: ${err.message}`));
  for (const route of routes) {
    await page.goto(route);
    await settle(page, 200);
    const crashed = await page.getByText(/This page crashed|Something went wrong/).count();
    // ErrorState headings (src/components/common/states.tsx).
    const errorState = await page
      .getByRole("alert")
      .filter({ hasText: /Something went wrong|Can't reach the API|Not found|don't have access/ })
      .count();
    if (crashed || errorState)
      failures.push(`${route}: crashed=${crashed} errorState=${errorState}`);
  }
  expect(failures).toEqual([]);
});
