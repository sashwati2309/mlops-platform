import { expect, test, type Page } from "@playwright/test";
import { settle, startSignedIn } from "./support";

const noSidewaysScroll = async (page: Page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
  ).toBeLessThanOrEqual(0);

test("a version's lineage reads as boxes and as a list @mobile", async ({ page }, info) => {
  await startSignedIn(page, "viewer", "light");
  await page.goto("/models/iris-classifier/versions/4");
  const lineage = page.getByRole("region", { name: "Lineage of v4" });
  if (info.project.name.includes("mobile")) {
    // Phones get the list straight away.
    await expect(lineage.getByRole("link", { name: /^Drift report #\d+$/ })).toBeVisible();
  } else {
    await expect(lineage).toBeHidden();
    await page.getByRole("radio", { name: "List" }).click();
    await expect(lineage).toBeVisible();
  }
  await settle(page, 0);
  await noSidewaysScroll(page);

  await page.goto("/map?model=iris-classifier");
  await page.getByRole("switch", { name: "Lineage layer" }).click();
  await expect(page).toHaveURL(/layer=lineage/);
  await expect(page.getByRole("heading", { level: 2, name: /^Lineage of / })).toBeVisible();
  await noSidewaysScroll(page);
});

test("data checks show on a training job and on its reference @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark");
  await page.goto("/models/iris-classifier/versions/4");
  await page
    .getByRole("link", { name: /^Retrain pipeline job #\d+$/ })
    .first()
    .click();
  await expect(page.getByRole("heading", { name: /^Data checks/ })).toBeVisible();
  await expect(page.getByRole("list", { name: "Checks" })).toContainText("Ranges");
  await noSidewaysScroll(page);
});

test("try all algorithms ends with a leaderboard and a gated version @mobile", async ({ page }) => {
  await startSignedIn(page, "editor", "dark", { jobSpeed: 40 });
  await page.goto("/jobs?launch=tune");
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("checkbox", { name: "Gradient boosting" }).click();
  await dialog.getByRole("button", { name: "Launch try all algorithms" }).click();
  await page.getByRole("button", { name: "View" }).click();
  const table = page.getByRole("table", { name: "Tuning trials" });
  await expect(table).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/^Best:/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/^Promotion gate/)).toBeVisible();
  await noSidewaysScroll(page);
});
