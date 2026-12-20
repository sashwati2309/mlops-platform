import { expect, test } from "@playwright/test";
import { pageHeading, settle, startSignedIn } from "./support";

test.describe("navigation", () => {
  test.beforeEach(async ({ page }) => {
    await startSignedIn(page, "admin");
  });

  test("sidebar links reach every section", async ({ page }) => {
    await page.goto("/");
    const nav = page.getByRole("navigation", { name: "Main" });
    for (const name of [
      "Models",
      "Experiments",
      "Datasets",
      "Jobs",
      "Monitoring",
      "Playground",
      "Activity",
      "Settings",
      "Overview",
    ]) {
      // "Jobs" carries a running-jobs badge in its accessible name.
      await nav.getByRole("link", { name: new RegExp(`^${name}`) }).click();
      await expect(pageHeading(page, name)).toBeVisible();
    }
  });

  test("⌘K palette searches pages and models", async ({ page }) => {
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    await page.keyboard.press("ControlOrMeta+k");
    const input = page.getByPlaceholder("Search pages, models and actions…");
    await expect(input).toBeFocused();
    await input.fill("wine");
    await page.getByRole("option", { name: /Wine Cultivar Classifier/ }).click();
    await expect(pageHeading(page, "Wine Cultivar Classifier")).toBeVisible();

    await page.keyboard.press("ControlOrMeta+k");
    await input.fill("jobs");
    await page.keyboard.press("Enter");
    await expect(pageHeading(page, "Jobs")).toBeVisible();
  });

  test("breadcrumbs link back up the hierarchy", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions/4");
    await expect(pageHeading(page, /Version 4/)).toBeVisible();
    await page
      .getByRole("navigation", { name: /breadcrumb/i })
      .getByRole("link", { name: "iris-classifier" })
      .click();
    await expect(pageHeading(page, "Iris Species Classifier")).toBeVisible();
  });

  test("unknown routes show the 404 page", async ({ page }) => {
    await page.goto("/definitely/not/a/page");
    await expect(page.getByText("404")).toBeVisible();
    await page.getByRole("link", { name: /Back to overview/ }).click();
    await expect(pageHeading(page, "Overview")).toBeVisible();
  });

  test("unknown model shows a not-found state", async ({ page }) => {
    await page.goto("/models/no-such-model");
    await expect(page.getByText(/not found/i).first()).toBeVisible();
  });

  test("theme choice persists across reloads", async ({ page }) => {
    await page.goto("/");
    await settle(page);
    const html = page.locator("html");
    await expect(html).toHaveClass(/dark/);
    await page.getByRole("button", { name: /Change theme/ }).click();
    await page.getByRole("menuitemradio", { name: /Light/ }).click();
    await expect(html).not.toHaveClass(/dark/);
    await page.reload();
    await expect(pageHeading(page, "Overview")).toBeVisible();
    await expect(html).not.toHaveClass(/dark/);
    expect(await page.evaluate(() => localStorage.getItem("driftwise.theme"))).toBe("light");
  });

  test("collapsing the sidebar is remembered", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: /Collapse/ }).click();
    await page.reload();
    await expect(pageHeading(page, "Overview")).toBeVisible();
    await expect(page.getByRole("button", { name: /Expand/ })).toBeVisible();
  });
});

test.describe("phone layout @mobile", () => {
  test("navigation drawer opens, navigates and closes", async ({ page, isMobile }) => {
    test.skip(!isMobile, "phone-only layout");
    await startSignedIn(page, "admin");
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    await page.getByRole("button", { name: "Open navigation" }).click();
    const drawer = page.getByRole("dialog");
    await expect(drawer).toBeVisible();
    await drawer.getByRole("link", { name: "Monitoring" }).click();
    await expect(pageHeading(page, "Monitoring")).toBeVisible();
    await expect(drawer).toBeHidden();
  });

  test("pages never scroll sideways", async ({ page, isMobile }) => {
    test.skip(!isMobile, "phone-only layout");
    await startSignedIn(page, "admin");
    for (const path of [
      "/",
      "/models/iris-classifier",
      "/playground?model=iris-classifier",
      "/jobs",
    ]) {
      await page.goto(path);
      await settle(page, 300);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(1);
    }
  });
});
