import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { api, pageHeading, settle, startSignedIn, type Theme } from "./support";

/**
 * Captures the documentation screenshots (`npm run screenshots`).
 *
 * Writes `{page}-{theme}.png` at 1440×900, the 1.1 user-guide set as `v11/{name}-{theme}.png`
 * (refresh with `-g v11/`), two phone shots and `../docs/assets/hero-dark.png` (1600×1000 @2x). `scripts/optimize-images.mjs` then shrinks them. Opt-in with SCREENSHOTS=1.
 *
 *   SCREENSHOT_DIR   output directory (default ../docs/assets/screenshots)
 *   SCREENSHOT_SET   "docs" (default) or "review" — review also captures full-page shots and extra
 *                    states (dialogs, tabs, 404, mobile drawer) for visual QA.
 */
const DOCS_ASSETS = path.resolve(import.meta.dirname, "../../docs/assets");
const OUT = process.env.SCREENSHOT_DIR ?? path.join(DOCS_ASSETS, "screenshots");
const REVIEW = process.env.SCREENSHOT_SET === "review";
const THEMES: Theme[] = ["dark", "light"];

test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to capture screenshots");
test.describe.configure({ mode: "parallel" });
test.use({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });

type Shot = {
  name: string;
  /** Path, or a function that looks up the path through the API. */
  path: string | ((page: Page) => Promise<string>);
  /** Extra interaction before the capture (open a dialog, run a prediction…). */
  act?: (page: Page) => Promise<void>;
  /** Not signed in (the login page). */
  anonymous?: boolean;
  reviewOnly?: boolean;
  /** Optional parts to switch on first, by their label under Settings → Features. */
  features?: string[];
  /** Mock-state changes made before the parts are switched on (connect an AI service…). */
  prepare?: (page: Page) => Promise<void>;
  /** Mock job speed (see `startSignedIn`), for shots that wait for a job. */
  jobSpeed?: number;
};

type ModelDetail = { champion: { version: number } | null };
type Versions = { version: number }[];
type Run = { run_id: string; model_version: number | null };
type JobList = { items: { id: number }[] };
type Report = { id: number; dataset_drift: boolean };
type Dataset = { id: number; kind: string; model_name: string | null };

async function irisChampion(page: Page) {
  const m = await api<ModelDetail>(page, "/models/iris-classifier");
  return m.champion?.version ?? 1;
}

async function predictOnce(page: Page) {
  await page.getByRole("button", { name: "Predict" }).click();
  await expect(page.getByRole("list", { name: "Class probabilities" })).toBeVisible();
  await page.waitForTimeout(800);
}

async function driftedReportPath(page: Page) {
  const reports = await api<Report[]>(page, "/models/iris-classifier/drift/reports?limit=100");
  const drifted = reports.find((r) => r.dataset_drift) ?? reports[0]!;
  return `/monitoring/reports/${drifted.id}`;
}

/** Scrolls a part of the page to the middle of the window. */
async function centre(page: Page, locator: ReturnType<Page["locator"]>) {
  await locator.first().evaluate((el) => el.scrollIntoView({ block: "center" }));
  await page.waitForTimeout(400);
}

/** Connects the mock's AI service (demo answers; no real service is called). */
async function connectAi(page: Page) {
  await page.evaluate(async () => {
    const token = localStorage.getItem("driftwise.token") ?? "";
    const res = await fetch("/api/v1/ai/settings", {
      method: "PUT",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ provider: "anthropic", api_key: "sk-ant-docs-example-key-1234" }),
    });
    if (!res.ok) throw new Error(`PUT /ai/settings → ${res.status}`);
  });
}

/**
 * Gives the mock a JupyterLab address (`DRIFTWISE_NOTEBOOK_URL` is unset in mock mode). The mock
 * database lives in the page, and the dev server hands this import the same module the app uses.
 */
async function setNotebookUrl(page: Page) {
  await page.evaluate(async () => {
    const mod = "/src/mocks/db.ts";
    const { getDb } = (await import(/* @vite-ignore */ mod)) as {
      getDb: () => { notebookUrl: string | null };
    };
    getDb().notebookUrl = "http://localhost:8888";
  });
}

const SHOTS: Shot[] = [
  {
    name: "login",
    path: "/login",
    anonymous: true,
    act: async (page) => {
      await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
    },
  },
  { name: "overview", path: "/" },
  { name: "models", path: "/models" },
  { name: "model-detail", path: "/models/iris-classifier" },
  { name: "model-versions", path: "/models/iris-classifier/versions" },
  {
    name: "version-detail",
    path: async (page) => `/models/iris-classifier/versions/${await irisChampion(page)}`,
  },
  {
    name: "compare",
    path: async (page) => {
      const v = await api<Versions>(page, "/models/iris-classifier/versions");
      const pick = v.slice(0, 3).map((x) => x.version);
      return `/models/iris-classifier/compare?versions=${pick.reverse().join(",")}`;
    },
  },
  { name: "experiments", path: "/experiments" },
  {
    name: "run-detail",
    path: async (page) => {
      const champion = await irisChampion(page);
      const runs = await api<Run[]>(page, "/runs?model=iris-classifier&limit=50");
      const run = runs.find((r) => r.model_version === champion) ?? runs[0]!;
      return `/runs/${run.run_id}`;
    },
  },
  { name: "jobs", path: "/jobs" },
  {
    name: "job-detail",
    path: async (page) => {
      const running = await api<JobList>(page, "/jobs?status=running&limit=1");
      const any = await api<JobList>(page, "/jobs?limit=1");
      return `/jobs/${(running.items[0] ?? any.items[0])!.id}`;
    },
    // Let a few more log lines stream in.
    act: (page) => page.waitForTimeout(6000),
  },
  { name: "monitoring", path: "/monitoring" },
  { name: "drift-report", path: driftedReportPath },
  { name: "playground", path: "/playground?model=iris-classifier", act: predictOnce },
  { name: "datasets", path: "/datasets" },
  {
    name: "dataset-detail",
    path: async (page) => {
      const ds = await api<Dataset[]>(page, "/datasets");
      const ref = ds.find((d) => d.kind === "reference" && d.model_name === "iris-classifier");
      return `/datasets/${(ref ?? ds[0])!.id}`;
    },
  },
  { name: "activity", path: "/activity" },
  { name: "settings-api-keys", path: "/settings/api-keys" },
  { name: "settings-alerts", path: "/settings/alerts" },
  { name: "settings-system", path: "/settings/system" },
  {
    name: "command-palette",
    path: "/",
    act: async (page) => {
      await page.keyboard.press("ControlOrMeta+k");
      await page.getByPlaceholder("Search pages, models and actions…").fill("iris");
      await page.waitForTimeout(400);
    },
  },
  // ── 1.1 user guide (docs/assets/screenshots/v11) ─────────────────────────
  {
    name: "v11/map",
    path: "/map?model=iris-classifier",
  },
  {
    name: "v11/live",
    path: "/live",
    act: (page) => page.waitForTimeout(4000),
  },
  { name: "v11/connect", path: "/connect?model=iris-classifier" },
  {
    name: "v11/ai-settings",
    path: "/settings/ai",
    features: ["Insights", "AI assistant"],
    act: async (page) => {
      await page.getByRole("combobox", { name: "Provider" }).click();
      await page.getByRole("option", { name: "Claude (Anthropic)" }).click();
      await page.getByLabel(/^API key/).fill("sk-ant-docs-example-key-1234");
      await page.getByRole("button", { name: /Test connection/ }).click();
      await expect(page.getByRole("status")).toContainText("Connected.");
      await page.waitForTimeout(300);
    },
  },
  {
    name: "v11/assistant",
    path: "/models/iris-classifier",
    features: ["Insights", "AI assistant"],
    prepare: connectAi,
    act: async (page) => {
      await page.getByRole("button", { name: "Open the assistant" }).click();
      const panel = page.getByRole("dialog");
      await panel.getByRole("textbox", { name: "Your question" }).fill("How are my models doing?");
      await panel.getByRole("button", { name: "Send" }).click();
      await expect(panel.getByText("Data used:")).toBeVisible({ timeout: 20_000 });
      await expect(panel.getByRole("button", { name: "Stop the answer" })).toBeHidden({
        timeout: 20_000,
      });
      await page.waitForTimeout(400);
    },
  },
  {
    name: "v11/insights",
    path: "/",
    features: ["Insights"],
    prepare: connectAi,
    act: async (page) => {
      const insights = page.getByRole("region", { name: "Insights" });
      await expect(insights.getByText("AI", { exact: true })).toBeVisible();
      await centre(page, insights);
    },
  },
  {
    name: "v11/accuracy",
    path: "/models/wine-cultivar-classifier/monitoring",
    act: async (page) => {
      const chart = page.getByRole("img", {
        name: "Live accuracy of each check against its threshold",
      });
      await expect(chart).toBeVisible();
      await centre(page, chart);
    },
  },
  {
    name: "v11/lineage",
    path: "/models/iris-classifier/versions/4",
    act: async (page) => {
      const title = page.getByText("Lineage", { exact: true });
      await expect(page.getByRole("radio", { name: "Boxes" })).toBeVisible();
      await title.first().evaluate((el) => el.scrollIntoView({ block: "start" }));
      await page.mouse.wheel(0, -90);
      await page.waitForTimeout(500);
    },
  },
  {
    name: "v11/tuning",
    path: "/jobs?launch=tune",
    jobSpeed: 40,
    act: async (page) => {
      const dialog = page.getByRole("dialog");
      await dialog.getByRole("checkbox", { name: "Gradient boosting" }).click();
      await dialog.getByRole("button", { name: "Launch try all algorithms" }).click();
      await page.getByRole("button", { name: "View" }).click();
      const table = page.getByRole("table", { name: "Tuning trials" });
      await expect(page.getByText(/^Best:/)).toBeVisible({ timeout: 40_000 });
      await centre(page, table);
    },
  },
  {
    name: "v11/demo-story",
    path: "/map",
    jobSpeed: 20,
    act: async (page) => {
      await page.getByRole("button", { name: /Simulate drift/ }).click();
      await page.getByRole("menuitem", { name: "Iris Species Classifier" }).click();
      const dialog = page.getByRole("alertdialog");
      await dialog.getByRole("button", { name: "Start simulation" }).click();
      const steps = page.locator("[aria-live]").filter({ hasText: "Simulated drift" });
      await expect(steps.getByText(/the story is complete/)).toBeVisible({ timeout: 40_000 });
      await page.waitForTimeout(400);
    },
  },
  {
    name: "v11/notebooks",
    path: "/models/iris-classifier",
    features: ["Notebooks"],
    prepare: setNotebookUrl,
    act: async (page) => {
      await page.getByRole("button", { name: "More actions" }).click();
      await page.getByRole("menuitem", { name: "Open in notebook" }).click();
      await expect(page.getByRole("dialog")).toBeVisible();
      await page.waitForTimeout(400);
    },
  },
  {
    name: "v11/shadow",
    path: "/models/breast-cancer-screening",
    act: async (page) => {
      const panel = page.getByRole("region", { name: "Shadow tests" });
      await expect(panel.getByText("Agreement", { exact: true }).first()).toBeVisible();
      await page.waitForTimeout(3000);
      await centre(page, panel);
    },
  },
  // ── Review-only states ────────────────────────────────────────────────────
  { name: "model-monitoring", path: "/models/iris-classifier/monitoring", reviewOnly: true },
  { name: "model-predictions", path: "/models/iris-classifier/predictions", reviewOnly: true },
  { name: "model-policy", path: "/models/breast-cancer-screening/policy", reviewOnly: true },
  {
    name: "promote-dialog",
    path: "/models/breast-cancer-screening",
    reviewOnly: true,
    act: async (page) => {
      await page.getByRole("button", { name: /Review & promote/ }).click();
      await expect(page.getByRole("dialog")).toBeVisible();
      await page.waitForTimeout(300);
    },
  },
  {
    name: "launch-job-dialog",
    path: "/jobs?launch=train",
    reviewOnly: true,
    act: async (page) => {
      await expect(page.getByRole("dialog")).toBeVisible();
    },
  },
  { name: "settings-profile", path: "/settings/profile", reviewOnly: true },
  { name: "settings-appearance", path: "/settings/appearance", reviewOnly: true },
  { name: "settings-users", path: "/settings/users", reviewOnly: true },
  { name: "not-found", path: "/this-page-does-not-exist", reviewOnly: true },
];

const MOBILE: Shot[] = [
  { name: "overview", path: "/" },
  { name: "playground", path: "/playground?model=iris-classifier", act: predictOnce },
  { name: "model-detail", path: "/models/iris-classifier", reviewOnly: true },
  { name: "drift-report", path: driftedReportPath, reviewOnly: true },
  {
    name: "nav-drawer",
    path: "/",
    reviewOnly: true,
    act: async (page) => {
      await page
        .getByRole("button", { name: /navigation|menu/i })
        .first()
        .click();
      await page.waitForTimeout(400);
    },
  },
];

/**
 * The mock story is anchored to "now". Pinning the browser clock (it still ticks) makes every
 * relative time, greeting and chart identical between runs, so regenerated assets diff cleanly.
 */
const CLOCK = new Date(process.env.SCREENSHOT_CLOCK ?? "2026-12-18T14:20:00Z");

async function capture(page: Page, shot: Shot, theme: Theme, file: string) {
  await page.clock.install({ time: CLOCK });
  if (shot.anonymous) {
    await page.addInitScript((t) => localStorage.setItem("driftwise.theme", t), theme);
  } else {
    await startSignedIn(page, "admin", theme, { jobSpeed: shot.jobSpeed });
  }
  // Resolve dynamic paths from a signed-in page first.
  let target = typeof shot.path === "string" ? shot.path : "/";
  if (typeof shot.path === "function") {
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    target = await shot.path(page);
  }
  if (shot.features?.length || shot.prepare) {
    // The mock state lives in the page and resets on reload: change it, switch the parts on
    // like an admin would, then move inside the app instead of loading the page again.
    await page.goto("/settings/features");
    await expect(page.getByRole("switch").first()).toBeVisible();
    await shot.prepare?.(page);
    for (const name of shot.features ?? []) {
      const toggle = page.getByRole("switch", { name, exact: true });
      if (!(await toggle.isChecked())) await toggle.click();
      await expect(toggle).toBeChecked();
    }
    // Let the "switched on" toasts go before the capture.
    await expect(page.locator("[data-sonner-toast]")).toHaveCount(0, { timeout: 15_000 });
    await page.evaluate((to) => {
      window.history.pushState(null, "", to);
      window.dispatchEvent(new PopStateEvent("popstate"));
    }, target);
  } else {
    await page.goto(target);
  }
  await settle(page);
  await shot.act?.(page);
  await page.mouse.move(0, 0);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  await page.screenshot({ path: file, animations: "disabled" });
  if (REVIEW) {
    await page.screenshot({ path: file.replace(/\.png$/, ".full.png"), fullPage: true });
  }
}

for (const theme of THEMES) {
  for (const shot of SHOTS) {
    if (shot.reviewOnly && !REVIEW) continue;
    test(`${shot.name} (${theme})`, async ({ page }) => {
      await capture(page, shot, theme, path.join(OUT, `${shot.name}-${theme}.png`));
    });
  }
}

test.describe("phone", () => {
  test.use({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
  });
  for (const shot of MOBILE) {
    if (shot.reviewOnly && !REVIEW) continue;
    test(`${shot.name} (mobile)`, async ({ page }) => {
      await capture(page, shot, "dark", path.join(OUT, `${shot.name}-mobile-dark.png`));
    });
  }
});

test.describe("hero", () => {
  test.skip(REVIEW, "docs set only");
  test.use({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2 });
  test("overview hero (dark)", async ({ page }) => {
    const file = path.join(DOCS_ASSETS, "hero-dark.png");
    await capture(page, { name: "hero", path: "/" }, "dark", file);
  });
});
