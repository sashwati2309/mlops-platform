import { expect, test } from "@playwright/test";
import { pageHeading, settle, startSignedIn } from "./support";

test.describe("live page and system map", () => {
  test("the live page keeps moving until it is paused", async ({ page }) => {
    await startSignedIn(page, "viewer");
    await page.goto("/live");
    const newest = page.getByRole("list", { name: "Newest predictions" }).locator("time").first();
    const first = await newest.getAttribute("datetime");
    await expect(newest).not.toHaveAttribute("datetime", first!, { timeout: 15_000 });
    await page.getByRole("button", { name: "Pause" }).click();
    await expect(page.getByText(/^Paused/)).toBeVisible();
    const paused = await newest.getAttribute("datetime");
    await page.waitForTimeout(3000);
    await expect(newest).toHaveAttribute("datetime", paused!);
  });

  test("a box of the map opens its page for the chosen model @mobile", async ({ page }) => {
    await startSignedIn(page, "viewer");
    await page.goto("/map");
    await page.getByRole("combobox", { name: "Model" }).click();
    await page.getByRole("option", { name: "Iris Species Classifier" }).click();
    await expect(page).toHaveURL(/\/map\?model=iris-classifier$/);
    const loop = page.getByRole("list", { name: "The loop, step by step" });
    const monitoring = loop.getByRole("link", { name: "Monitoring" });
    // The address changes a moment before the page is drawn again.
    await expect(monitoring).toHaveAttribute("href", /\/models\/iris-classifier\/monitoring$/);
    await monitoring.click();
    await expect(page).toHaveURL(/\/models\/iris-classifier\/monitoring$/);
  });

  for (const path of ["/map", "/live"]) {
    test(`${path} fits a phone @mobile`, async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await startSignedIn(page, "viewer");
      await page.goto(path);
      await expect(pageHeading(page, path === "/map" ? "System map" : "Live")).toBeVisible();
      await settle(page);
      const extra = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(extra).toBeLessThanOrEqual(0);
    });
  }
});
