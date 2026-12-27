import { expect, test, type Locator } from "@playwright/test";
import { pageHeading, settle, startSignedIn } from "./support";

test.describe("navigation", () => {
  test.beforeEach(async ({ page }) => {
    await startSignedIn(page, "admin");
  });

  test("sidebar links reach every section", async ({ page }) => {
    await page.goto("/");
    const nav = page.getByRole("navigation", { name: "Main" });
    for (const name of [
      "System map",
      "Live",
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

  test("unknown model shows a not-found state with a way back", async ({ page }) => {
    await page.goto("/models/no-such-model");
    await expect(page.getByText(/not found/i).first()).toBeVisible();
    await page.getByRole("link", { name: /Back to models/ }).click();
    await expect(pageHeading(page, "Models")).toBeVisible();
  });

  test("unknown job leads back to all jobs", async ({ page }) => {
    await page.goto("/jobs/99999");
    await page.getByRole("link", { name: /All jobs/ }).click();
    await expect(pageHeading(page, "Jobs")).toBeVisible();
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

  test("theme follows the operating system until one is picked", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "light" });
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    await expect(page.locator("html")).not.toHaveClass(/dark/);
    await page.emulateMedia({ colorScheme: "dark" });
    await expect(page.locator("html")).toHaveClass(/dark/);
  });

  test("overview status copy is derived, not hard-coded", async ({ page }) => {
    await page.goto("/");
    // The mock build (and only it) says its data resets on reload.
    await expect(page.getByText("Simulated in your browser, resets on reload.")).toBeVisible();
    // Story policies: one model fully automatic, one needs review, one doesn't retrain.
    await expect(page.getByText("Autopilot · 2 of 3 models")).toBeVisible();
    await expect(page.getByText("3 models · every 6h")).toBeVisible();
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

  // Pixel 7 (412 px) and the narrower 390 px of most current iPhones.
  for (const width of [412, 390]) {
    test(`pages never scroll sideways at ${width} px`, async ({ page, isMobile }) => {
      test.skip(!isMobile, "phone-only layout");
      test.setTimeout(120_000);
      await page.setViewportSize({ width, height: 844 });
      await startSignedIn(page, "admin");
      for (const path of [
        "/",
        "/models",
        "/models/iris-classifier",
        "/models/iris-classifier/versions",
        "/models/iris-classifier/monitoring",
        "/models/iris-classifier/predictions",
        "/models/iris-classifier/policy",
        "/models/iris-classifier/versions/4",
        "/models/iris-classifier/compare?versions=3,4,5",
        "/playground?model=iris-classifier",
        "/jobs",
        "/monitoring",
        "/datasets",
        "/settings/system",
      ]) {
        await page.goto(path);
        await settle(page, 200);
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
        );
        expect(overflow, `horizontal overflow on ${path} at ${width} px`).toBeLessThanOrEqual(1);
      }
    });
  }

  test("tables show their key columns without sideways scrolling", async ({ page, isMobile }) => {
    test.skip(!isMobile, "phone-only layout");
    await page.setViewportSize({ width: 390, height: 844 });
    await startSignedIn(page, "admin");
    for (const path of [
      "/jobs",
      "/datasets",
      "/experiments",
      "/monitoring",
      "/models/iris-classifier/predictions",
    ]) {
      await page.goto(path);
      await settle(page, 200);
      const hidden = await page
        .locator("main table")
        .first()
        .evaluate((t) => t.scrollWidth - t.parentElement!.clientWidth);
      expect(hidden, `table cut off on ${path}`).toBeLessThanOrEqual(1);
    }
    // The current settings tab is scrolled into view.
    await page.goto("/settings/system");
    await expect(
      page.getByRole("navigation", { name: "Settings" }).getByRole("link", { name: "System" }),
    ).toBeInViewport({ ratio: 1 });
  });

  test("model tabs scroll inside their bar with faded edges", async ({ page, isMobile }) => {
    test.skip(!isMobile, "phone-only layout");
    await page.setViewportSize({ width: 390, height: 844 });
    await startSignedIn(page, "admin");
    // Opened directly on the last tab: it is scrolled into view, and more tabs hide to the left.
    await page.goto("/models/iris-classifier/policy");
    await settle(page, 300);
    const bar = page.getByRole("tablist");
    const policy = page.getByRole("tab", { name: "Policy" });
    await expect(policy).toHaveAttribute("aria-selected", "true");
    await expectWithinBar(policy);
    await expect(bar).toHaveAttribute("data-overflow-start", "true");
    expect(await bar.evaluate((el) => el.scrollWidth > el.clientWidth)).toBe(true);
    // Scrolling the bar back to the start fades the other edge instead.
    await bar.evaluate((el) => el.scrollTo({ left: 0 }));
    await expect(bar).toHaveAttribute("data-overflow-end", "true");
    await expect(bar).not.toHaveAttribute("data-overflow-start", "true");
    await expectWithinBar(page.getByRole("tab", { name: "Overview" }));
    // Choosing a tab keeps it visible.
    await page.getByRole("tab", { name: /Predictions/ }).click();
    await expect(page).toHaveURL(/\/predictions$/);
    await expectWithinBar(page.getByRole("tab", { name: /Predictions/ }));
  });
});

/** The tab is fully visible inside its (scrolling) tab bar. */
async function expectWithinBar(tab: Locator) {
  await expect
    .poll(() =>
      tab.evaluate((el) => {
        const bar = el.closest('[role="tablist"]')!.getBoundingClientRect();
        const r = el.getBoundingClientRect();
        return r.left >= bar.left - 1 && r.right <= bar.right + 1;
      }),
    )
    .toBe(true);
}
