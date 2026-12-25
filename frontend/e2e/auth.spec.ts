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

  test("pauses sign-in with a Retry-After countdown after repeated failures", async ({ page }) => {
    await page.goto("/login");
    await page.getByLabel("Email").fill(USERS.viewer.email);
    await page.getByLabel("Password", { exact: true }).fill("not-the-password");
    const submit = page.getByRole("button", { name: "Sign in" });
    // Like the API, the mock answers 429 rate_limited + Retry-After after five failures.
    for (let i = 0; i < 5; i++) {
      await submit.click();
      await expect(page.getByRole("alert")).toContainText("Incorrect email or password");
    }
    await submit.click();
    await expect(page.getByRole("alert")).toContainText("Too many failed sign-in attempts");
    const locked = page.getByRole("button", { name: /Try again in 4:5\d/ });
    await expect(locked).toBeDisabled();
    const first = await locked.textContent();
    await expect(locked).not.toHaveText(first ?? "", { timeout: 3_000 });
  });

  test("explains a session revoked by a password change", async ({ page }) => {
    // Mock tokens ending in ".revoked" get the API's 401 token_revoked.
    await page.addInitScript(() => {
      if (!sessionStorage.getItem("e2e.seeded")) {
        localStorage.setItem("driftwise.token", "mock.1.revoked");
        sessionStorage.setItem("e2e.seeded", "1");
      }
    });
    await page.goto("/models");
    await expect(page).toHaveURL(/\/login\?next=%2Fmodels&expired=revoked/);
    await expect(page.getByRole("status")).toContainText("Your password was changed");
  });
});
