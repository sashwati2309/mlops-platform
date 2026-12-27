import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

test.describe("connect", () => {
  test("a predict-only key runs the shown example but cannot change anything @mobile", async ({
    page,
  }) => {
    await startSignedIn(page, "editor");
    await page.goto("/connect?model=wine-cultivar-classifier");
    await expect(pageHeading(page, "Connect")).toBeVisible();
    const code = page.locator("pre code");
    await expect(code).toContainText("/api/v1/models/wine-cultivar-classifier/predict");
    const body = /-d '([\s\S]+)'$/.exec((await code.textContent()) ?? "")?.[1] ?? "";
    // Long code scrolls inside its box, never the page.
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);

    await page.getByRole("link", { name: "Create a key" }).click();
    await page.getByRole("button", { name: "Create key" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Name").fill("e2e-predict");
    await expect(dialog.getByRole("combobox", { name: "Access" })).toHaveText("Predict");
    await dialog.getByRole("button", { name: "Create key" }).click();
    const key = (await dialog.getByTestId("new-api-key").textContent())?.trim() ?? "";

    const post = (path: string, json: string) =>
      page.evaluate(
        async ([p, k, b]) =>
          (
            await fetch(`/api/v1${p}`, {
              method: "POST",
              headers: { "X-API-Key": k!, "Content-Type": "application/json" },
              body: b,
            })
          ).status,
        [path, key, json],
      );
    expect(await post("/models/wine-cultivar-classifier/predict", body)).toBe(200);
    expect(await post("/models/wine-cultivar-classifier/rollback", "{}")).toBe(403);
  });

  test("the Claude tab appears when an admin switches the MCP server on", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/connect");
    await expect(page.getByRole("tab", { name: "JavaScript" })).toBeVisible();
    await expect(page.getByRole("tab", { name: "Claude" })).toHaveCount(0);

    await page.goto("/settings/features");
    await page.getByRole("switch", { name: "MCP server" }).click();
    await expect(page.getByRole("switch", { name: "MCP server" })).toBeChecked();
    await page.getByRole("link", { name: "Connect", exact: true }).click();
    await page.getByRole("tab", { name: "Claude" }).click();
    await expect(page.getByText("claude mcp add")).toBeVisible();
  });
});
