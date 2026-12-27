import { expect, test } from "@playwright/test";
import { api, pageHeading, startSignedIn } from "./support";

type Report = { id: number; dataset_drift: boolean; n_drifted: number };

test.describe("monitoring", () => {
  test.beforeEach(async ({ page }) => {
    await startSignedIn(page, "admin");
  });

  test("fleet view lists every model with its drift status", async ({ page }) => {
    await page.goto("/monitoring");
    await expect(pageHeading(page, "Monitoring")).toBeVisible();
    const fleet = page.getByRole("table").first();
    for (const m of ["iris-classifier", "breast-cancer-screening", "wine-cultivar-classifier"]) {
      await expect(fleet.getByText(m)).toBeVisible();
    }
    await expect(page.getByRole("img", { name: /Drift share by model/ })).toBeVisible();
  });

  test("drift share chart has a real time axis with one tick per day label", async ({ page }) => {
    await page.goto("/monitoring");
    const chart = page.getByRole("img", { name: /Drift share by model/ });
    // Recharts 3 renders tick labels in their own layer.
    const labels = chart.locator(".recharts-xAxis-tick-labels .recharts-cartesian-axis-tick-value");
    await expect(labels.first()).toBeVisible();
    const ticks = await labels.allTextContents();
    expect(ticks.length).toBeGreaterThanOrEqual(5);
    // A categorical axis repeated dates ("Dec 25, Dec 25, …"); a time axis never does.
    expect(new Set(ticks).size).toBe(ticks.length);
  });

  test("drift report shows per-feature statistics and histograms", async ({ page }) => {
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    const reports = await api<Report[]>(page, "/models/iris-classifier/drift/reports?limit=100");
    const drifted = reports.find((r) => r.dataset_drift)!;
    await page.goto(`/monitoring/reports/${drifted.id}`);

    await expect(pageHeading(page, `Drift report #${drifted.id}`)).toBeVisible();
    await expect(page.getByText("Dataset drift").first()).toBeVisible();
    await expect(page.getByText("petal_length", { exact: true }).first()).toBeVisible();
    await expect(
      page.getByRole("img", { name: /Reference versus Current/i }).first(),
    ).toBeVisible();

    // Filtering to drifted features hides exactly the stable feature cards.
    const stable = page.getByText("Stable", { exact: true });
    const stableBefore = await stable.count();
    const detail = await api<{ features: unknown[] }>(page, `/drift/reports/${drifted.id}`);
    await page.getByRole("radio", { name: /Drifted \(/ }).click();
    await expect(stable).toHaveCount(stableBefore - (detail.features.length - drifted.n_drifted));
  });

  test("runs an on-demand drift check from the model page", async ({ page }) => {
    await page.goto("/models/iris-classifier/monitoring");
    await page.getByRole("button", { name: "Run drift check" }).click();
    await expect(page.getByText(/Drift check #\d+ queued/)).toBeVisible();
  });
});

test("live accuracy shows its threshold, and its rule can be changed @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark");
  await page.goto("/models/wine-cultivar-classifier/monitoring");
  await expect(page.getByRole("button", { name: "Accuracy low" }).first()).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Live accuracy of each check against its threshold" }),
  ).toBeVisible();
  await page.getByRole("button", { name: /Check now/ }).click();
  await expect(page.getByText(/Accuracy check #\d+ queued/)).toBeVisible();

  await page.goto("/models/wine-cultivar-classifier/policy");
  await page.getByRole("checkbox", { name: "Absolute floor" }).click();
  await page.getByRole("combobox", { name: "When it falls" }).click();
  await page.getByRole("option", { name: "Alert and retrain" }).click();
  await page.getByRole("button", { name: /Save policy/ }).click();
  await expect(page.getByText("Policy saved")).toBeVisible();
});
