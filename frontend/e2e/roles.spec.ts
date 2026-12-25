import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

test.describe("role-based access (viewer)", () => {
  test.beforeEach(async ({ page }) => {
    await startSignedIn(page, "viewer");
  });

  test("write actions are visible but disabled with an explanation", async ({ page }) => {
    await page.goto("/models/breast-cancer-screening");
    await expect(pageHeading(page, "Breast Cancer Screening")).toBeVisible();
    for (const name of [/^Train$/, /Run drift check/, /Review & promote/]) {
      const button = page.getByRole("button", { name });
      await expect(button).toHaveAttribute("aria-disabled", "true");
    }
    await page.getByRole("button", { name: /Review & promote/ }).click({ force: true });
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await page.getByRole("button", { name: /Review & promote/ }).hover();
    await expect(page.getByRole("tooltip")).toContainText("Ask an admin for Editor access");
  });

  test("viewer cannot predict or create keys", async ({ page }) => {
    await page.goto("/playground?model=iris-classifier");
    await expect(page.getByRole("button", { name: "Predict" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    await expect(page.getByText(/sending predictions needs the Editor role/)).toBeVisible();
    await page.goto("/settings/api-keys");
    await expect(page.getByText("API keys need the Editor role")).toBeVisible();
    await expect(page.getByRole("button", { name: "Create key" })).toHaveCount(0);
    // Admin-only settings are not offered at all.
    await expect(page.getByRole("link", { name: "Users", exact: true })).toHaveCount(0);
  });

  test("policy form is read-only", async ({ page }) => {
    await page.goto("/models/iris-classifier/policy");
    await expect(page.getByText("Monitoring schedule")).toBeVisible();
    await expect(page.getByRole("switch").first()).toBeDisabled();
  });
});
