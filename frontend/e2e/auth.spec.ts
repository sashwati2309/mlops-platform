import { expect, test } from "@playwright/test";
import { PASSWORD, USERS, pageHeading, signInWithForm } from "./support";

test.describe("authentication", () => {
  test("signs in with the form and lands on the overview @mobile", async ({ page }) => {
    await signInWithForm(page, "admin");
    await expect(page.getByText("Predictions · 24h")).toBeVisible();
  });

  test("rejects a wrong password and stays on the login page", async ({ page }) => {
    await page.goto("/login");
    await page.getByLabel("Email").fill(USERS.admin.email);
    await page.getByLabel("Password", { exact: true }).fill("not-the-password");
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByRole("alert")).toContainText("Incorrect email or password");
    await expect(page).toHaveURL(/\/login/);
  });

  test("validates the form before calling the API", async ({ page }) => {
    await page.goto("/login");
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByText("Email is required")).toBeVisible();
  });

  test("demo tiles fill in credentials", async ({ page }) => {
    await page.goto("/login");
    await page.getByRole("button", { name: /^viewer/i }).click();
    await expect(page.getByLabel("Email")).toHaveValue(USERS.viewer.email);
    await expect(page.getByLabel("Password", { exact: true })).toHaveValue(PASSWORD);
  });

  test("redirects to the requested page after signing in", async ({ page }) => {
    await page.goto("/jobs");
    await expect(page).toHaveURL(/\/login\?next=%2Fjobs/);
    await page.getByLabel("Email").fill(USERS.editor.email);
    await page.getByLabel("Password", { exact: true }).fill(PASSWORD);
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(pageHeading(page, "Jobs")).toBeVisible();
  });

  test("signs out from the account menu", async ({ page }) => {
    await signInWithForm(page, "editor");
    await page.getByRole("button", { name: /Account menu/ }).click();
    await page.getByRole("menuitem", { name: /Sign out/ }).click();
    await expect(page).toHaveURL(/\/login/);
    await page.goto("/");
    await expect(page).toHaveURL(/\/login/);
  });
});
