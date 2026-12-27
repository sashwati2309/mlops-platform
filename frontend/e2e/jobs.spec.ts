import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

test.describe("jobs", () => {
  test("launches a training job and follows it to completion", async ({ page }) => {
    // 4x wall-clock: the seeded running job frees the single mock worker straight away and a
    // 12 s training job takes ~3 s, slow enough to watch it progress.
    await startSignedIn(page, "admin", undefined, { jobSpeed: 4 });
    await page.goto("/models/iris-classifier");
    await expect(pageHeading(page, "Iris Species Classifier")).toBeVisible();
    await page.getByRole("button", { name: "Train", exact: true }).click();

    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("radio", { name: /^Train/ })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    await dialog.getByRole("button", { name: "Launch train" }).click();

    const toast = page.getByText(/Job #\d+ queued/);
    await expect(toast).toBeVisible();
    await page.getByRole("button", { name: "View" }).click();

    await expect(pageHeading(page, /Train\s*#\d+/)).toBeVisible();
    const log = page.getByRole("log");
    await expect(log).toContainText("job claimed by", { timeout: 15_000 });
    await expect(page.getByText("Succeeded").first()).toBeVisible({ timeout: 45_000 });
    await expect(log).toContainText(/promot|reject/i);
  });

  test("filters the job list by status and type", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/jobs");
    await expect(pageHeading(page, "Jobs")).toBeVisible();
    await page.getByRole("radio", { name: "Running" }).click();
    await expect(page.getByRole("row").filter({ hasText: "Succeeded" })).toHaveCount(0);
    await expect(page.getByRole("row").filter({ hasText: "Running" }).first()).toBeVisible();
  });

  test("launch dialog is deep-linkable", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/jobs?launch=simulate_traffic");
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("radio", { name: /Simulate traffic/ })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    await expect(dialog.getByRole("button", { name: "Launch simulate traffic" })).toBeVisible();
  });
});
