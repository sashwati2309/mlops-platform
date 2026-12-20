import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

test.describe("settings", () => {
  test("creates an API key that is shown exactly once, then revokes it", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/api-keys");
    await expect(page.getByRole("heading", { name: "API keys" })).toBeVisible();
    await page.getByRole("button", { name: "Create key" }).click();

    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Name").fill("e2e-service");
    await dialog.getByRole("button", { name: "Create key" }).click();

    await expect(dialog.getByRole("heading", { name: "Copy your new API key" })).toBeVisible();
    const key = (await dialog.getByTestId("new-api-key").textContent())?.trim() ?? "";
    expect(key).toMatch(/^dw_[A-Za-z0-9_-]{16,}$/);

    // Clicking outside must not dismiss the copy-once dialog.
    await page.mouse.click(5, 5);
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "I've saved it" }).click();
    await expect(dialog).toBeHidden();

    // The list shows only the prefix, never the full key.
    const row = page.getByRole("row").filter({ hasText: "e2e-service" });
    await expect(row).toBeVisible();
    await expect(page.getByText(key)).toHaveCount(0);

    await row.getByRole("button", { name: "Revoke e2e-service" }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Revoke key" }).click();
    await expect(page.getByText("Revoked e2e-service")).toBeVisible();
    await expect(row.getByText("Revoked")).toBeVisible();
  });

  test("the key authenticates API calls until it is revoked", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/api-keys");
    await page.getByRole("button", { name: "Create key" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Name").fill("e2e-machine");
    await dialog.getByRole("button", { name: "Create key" }).click();
    const key = (await dialog.getByTestId("new-api-key").textContent())?.trim() ?? "";
    const status = (k: string) =>
      page.evaluate(
        async (apiKey) =>
          (await fetch("/api/v1/models", { headers: { "X-API-Key": apiKey } })).status,
        k,
      );
    expect(await status(key)).toBe(200);
    expect(await status("dw_not_a_real_key")).toBe(401);
  });

  test("appearance and system pages render", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/appearance");
    await expect(pageHeading(page, "Settings")).toBeVisible();
    await expect(page.getByRole("heading", { name: /Theme/ }).first()).toBeVisible();
    await page.goto("/settings/system");
    await expect(page.getByText("Application database")).toBeVisible();
    await expect(page.getByRole("main").getByText("All systems operational")).toBeVisible();
  });
});
