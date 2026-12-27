import { expect, test, type Page } from "@playwright/test";
import { settle, startSignedIn } from "./support";

const noSidewaysScroll = async (page: Page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
  ).toBeLessThanOrEqual(0);

test("a model card can be edited, downloaded and printed @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark");
  await page.goto("/models/iris-classifier/versions/4");
  await page.getByRole("link", { name: "Model card" }).click();
  await expect(page.getByRole("heading", { name: "Known limits" })).toBeVisible();
  await settle(page, 0);
  await noSidewaysScroll(page);

  await page.getByRole("button", { name: "Edit texts" }).click();
  await page.getByRole("textbox", { name: "Intended use" }).fill("Only on the grading line.");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("Only on the grading line.")).toBeVisible();

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Markdown" }).click();
  expect((await download).suggestedFilename()).toBe("iris-classifier-v4-card.md");

  // On paper: dark text on white, without the console around it.
  await page.emulateMedia({ media: "print" });
  await expect(page.getByRole("button", { name: "Print" })).toBeHidden();
  await expect(page.locator("header").first()).toBeHidden();
  const color = await page.evaluate(() => getComputedStyle(document.body).color);
  expect(color).toBe("oklch(0.2 0.012 286)");
});

test("the playground and the prediction log explain a prediction @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark");
  await page.goto("/playground?model=iris-classifier");
  await page.getByRole("button", { name: "Predict", exact: true }).click();
  await page.getByRole("button", { name: "Why this prediction?" }).click();
  const effects = page.getByRole("list", { name: "Effect of each input" });
  await expect(effects.getByRole("listitem")).toHaveCount(4);
  await noSidewaysScroll(page);

  await page.goto("/models/breast-cancer-screening/predictions");
  await page
    .getByRole("button", { name: /^Details of prediction/ })
    .first()
    .click();
  await expect(page.getByRole("dialog").getByText(/other inputs together/)).toBeVisible();
  await noSidewaysScroll(page);
});

test("a CSV can be scored and downloaded @mobile", async ({ page }) => {
  // Faster: the demo has a training job running, and the file waits for its turn.
  await startSignedIn(page, "editor", "dark", { jobSpeed: 20 });
  await page.goto("/playground?model=iris-classifier");
  await page.getByRole("link", { name: "Score a file" }).click();
  await page.getByLabel("CSV file").setInputFiles({
    name: "flowers.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("sepal_length,sepal_width,petal_length,petal_width\n5.1,3.5,1.4,0.2\n"),
  });
  await expect(page.getByText("All 4 feature columns found")).toBeVisible();
  await page.getByRole("button", { name: "Score file" }).click();
  const result = page.getByRole("button", { name: /^Download the result/ });
  await expect(result).toBeVisible({ timeout: 30_000 });
  await noSidewaysScroll(page);
  const download = page.waitForEvent("download");
  await result.click();
  expect((await download).suggestedFilename()).toBe("flowers-predictions.csv");
});

test("simulated drift runs the loop and says it is simulated @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark", { jobSpeed: 20 });
  await page.goto("/map");
  await page.getByRole("button", { name: /Simulate drift/ }).click();
  await page.getByRole("menuitem", { name: "Iris Species Classifier" }).click();
  await expect(page).toHaveURL(/\/map\?model=iris-classifier$/);
  const dialog = page.getByRole("alertdialog");
  await expect(dialog.getByText("Simulated", { exact: true })).toBeVisible();
  await dialog.getByRole("button", { name: "Start simulation" }).click();

  const steps = page.locator("[aria-live]").filter({ hasText: "Simulated drift" });
  await expect(steps.getByRole("listitem")).toHaveCount(4);
  await expect(steps.getByText(/the story is complete/)).toBeVisible({ timeout: 30_000 });
  await noSidewaysScroll(page);
  await steps.getByRole("link", { name: "Open the drift report" }).click();
  await expect(page.getByText("Simulated traffic.")).toBeVisible();
});

test("a challenger's shadow test can be watched, stopped and started again @mobile", async ({
  page,
}) => {
  await startSignedIn(page, "editor", "dark");
  await page.goto("/models/breast-cancer-screening");
  const panel = page.getByRole("region", { name: "Shadow tests" });
  await expect(panel.getByText(/Shadow test #1/)).toBeVisible();
  await expect(panel.getByText("Agreement", { exact: true }).first()).toBeVisible();
  await settle(page, 0);
  await noSidewaysScroll(page);

  await panel.getByRole("button", { name: "Show disagreements" }).click();
  await expect(panel.getByRole("table", { name: /disagree/ })).toBeVisible();

  await panel.getByRole("button", { name: "Stop" }).click();
  await expect(panel.getByText("Stopped", { exact: true })).toBeVisible();
  await panel.getByRole("button", { name: "Start shadow test" }).click();
  const dialog = page.getByRole("dialog", { name: /Start a shadow test/ });
  await dialog.getByRole("spinbutton", { name: /Share of requests/ }).fill("10");
  await dialog.getByRole("button", { name: "Start test" }).click();
  await expect(panel.getByText(/10% of live requests/)).toBeVisible();
});
