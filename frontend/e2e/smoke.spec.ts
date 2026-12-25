import { expect, test, type Page } from "@playwright/test";

async function signIn(page: Page, email = "admin@driftwise.dev") {
  await page.goto("/login");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password", { exact: true }).fill("driftwise");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
}

test.describe("console smoke (mock mode)", () => {
  test("sign in and see the populated overview", async ({ page }) => {
    await signIn(page);
    await expect(page.getByText("Predictions · 24h")).toBeVisible();
    await expect(page.getByRole("heading", { name: "Closed loop" })).toBeVisible();
    await expect(page.getByText("Iris Species Classifier").first()).toBeVisible();
  });

  test("navigate to a model, its versions and a drift report", async ({ page, isMobile }) => {
    test.skip(isMobile, "desktop navigation flow");
    await signIn(page);
    await page
      .getByRole("navigation", { name: "Main" })
      .getByRole("link", { name: "Models" })
      .click();
    await page.getByText("Iris Species Classifier").first().click();
    await expect(
      page.getByRole("heading", { level: 1, name: "Iris Species Classifier" }),
    ).toBeVisible();
    await page.getByRole("tab", { name: /Versions/ }).click();
    await expect(page.getByText(/beats champion/).first()).toBeVisible();
    await page.getByRole("tab", { name: "Monitoring" }).click();
    await page.getByRole("link", { name: /Open full report/ }).click();
    await expect(page.getByRole("heading", { level: 1, name: /Drift report/ })).toBeVisible();
  });

  test("predict in the playground", async ({ page }) => {
    await signIn(page, "editor@driftwise.dev");
    await page.goto("/playground?model=iris-classifier");
    await page.getByRole("button", { name: /Random reference row/ }).click();
    await expect(page.getByRole("list", { name: "Class probabilities" })).toBeVisible();
  });

  test("command palette navigates", async ({ page, isMobile }) => {
    test.skip(isMobile, "keyboard shortcut");
    await signIn(page);
    await page.keyboard.press("ControlOrMeta+k");
    await page.getByPlaceholder("Search pages, models and actions…").fill("jobs");
    await page.keyboard.press("Enter");
    await expect(page.getByRole("heading", { level: 1, name: "Jobs" })).toBeVisible();
  });
});
