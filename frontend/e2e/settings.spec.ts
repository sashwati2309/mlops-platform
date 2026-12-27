import { expect, test } from "@playwright/test";
import { pageHeading, signInWithForm, startSignedIn, USERS } from "./support";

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
    // A key can't manage keys (a leaked key must not mint its successor).
    const mint = await page.evaluate(
      async (apiKey) =>
        (await fetch("/api/v1/api-keys", { method: "POST", headers: { "X-API-Key": apiKey } }))
          .status,
      key,
    );
    expect(mint).toBe(403);
  });

  test("changes the own password, then signs in with it", async ({ page }) => {
    await signInWithForm(page, "editor");
    await page.goto("/settings/profile");
    await page.getByLabel("Current password").fill("driftwise");
    await page.getByLabel("New password", { exact: true }).fill("e2e-New-password-42");
    await expect(page.getByText("Strong.")).toBeVisible();
    await page.getByLabel("Confirm new password").fill("e2e-New-password-42");
    await page.getByRole("button", { name: "Change password" }).click();
    await expect(page.getByText("Password changed")).toBeVisible();
    // Still signed in (fresh token): navigating works without a sign-in prompt.
    await page.getByRole("link", { name: "Appearance" }).click();
    await expect(page.getByRole("heading", { name: /Theme/ }).first()).toBeVisible();

    // Sign out and back in with the new password (in-app, so the mock keeps its state).
    await page.getByRole("button", { name: /Account menu/ }).click();
    await page.getByRole("menuitem", { name: /Sign out/ }).click();
    await page.getByLabel("Email").fill(USERS.editor.email);
    await page.getByLabel("Password", { exact: true }).fill("driftwise");
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByText("Incorrect email or password.")).toBeVisible();
    await page.getByLabel("Password", { exact: true }).fill("e2e-New-password-42");
    await page.getByRole("button", { name: "Sign in" }).click();
    // Back where the user signed out from (the login page keeps `next`).
    await expect(pageHeading(page, "Settings")).toBeVisible();
    await expect(page.getByRole("heading", { name: /Theme/ }).first()).toBeVisible();
  });

  test("admins reset another user's password", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/users");
    await page.getByRole("button", { name: "Reset password for Jordan Patel" }).click();
    const dialog = page.getByRole("dialog", { name: /Reset password for Jordan Patel/ });
    await dialog.getByRole("button", { name: /Generate/ }).click();
    await expect(dialog.getByLabel("New password")).toHaveValue(/^.{16}$/);
    await dialog.getByRole("button", { name: "Reset password" }).click();
    await expect(page.getByText("Password reset for Jordan Patel")).toBeVisible();
    await expect(dialog).toBeHidden();
  });

  test("adds an alert channel, tests it, switches it off and deletes it", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/alerts");
    await page.getByRole("button", { name: "Add channel" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Name").fill("e2e alerts");
    await dialog.getByLabel("Webhook URL").fill("https://hooks.example.com/services/secret-9f9f");
    await dialog.getByRole("checkbox", { name: "Drift" }).click();
    await dialog.getByRole("button", { name: "Add channel" }).click();
    await expect(dialog).toBeHidden();

    const row = page.getByRole("row").filter({ hasText: "e2e alerts" });
    await expect(row).toContainText("https://hooks.example.com/…9f9f");
    await expect(row).toContainText("Warnings and errors · Drift");
    await expect(page.getByText("services/secret")).toHaveCount(0);

    await row.getByRole("button", { name: "Send a test to e2e alerts" }).click();
    await expect(page.getByText("Test alert delivered to e2e alerts")).toBeVisible();

    const toggle = row.getByRole("switch", { name: "Send alerts to e2e alerts" });
    await toggle.click();
    await expect(toggle).not.toBeChecked();

    await row.getByRole("button", { name: "Delete e2e alerts" }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Delete channel" }).click();
    await expect(row).toHaveCount(0);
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

  test("an admin switches a part off and on again", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/settings/features");
    const toggle = page.getByRole("switch", { name: "Playground" });
    await expect(toggle).toBeChecked();
    await toggle.click();
    await expect(page.getByText("Playground switched off")).toBeVisible();
    await expect(toggle).not.toBeChecked();
    await expect(page.getByRole("link", { name: "Playground", exact: true })).toHaveCount(0);
    await toggle.click();
    await expect(page.getByText("Playground switched on")).toBeVisible();
    await expect(toggle).toBeChecked();
  });
});
