import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { api, pageHeading, settle, startSignedIn, type Theme } from "./support";

/**
 * Captures the documentation screenshots (`npm run screenshots`).
 *
 * Writes `{page}-{theme}.png` at 1440×900, two phone shots and `../docs/assets/hero-dark.png`
 * (1600×1000 @2x). `scripts/optimize-images.mjs` then shrinks them. Opt-in with SCREENSHOTS=1.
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
  { name: "settings-alerts", path: "/settings/alerts", reviewOnly: true },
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
    await startSignedIn(page, "admin", theme);
  }
  // Resolve dynamic paths from a signed-in page first.
  let target = typeof shot.path === "string" ? shot.path : "/";
  if (typeof shot.path === "function") {
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    target = await shot.path(page);
  }
  await page.goto(target);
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
