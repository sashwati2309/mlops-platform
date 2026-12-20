import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

test.describe("playground", () => {
  test("predicts and records feedback @mobile", async ({ page }) => {
    await startSignedIn(page, "editor");
    await page.goto("/playground?model=iris-classifier");
    await expect(pageHeading(page, "Playground")).toBeVisible();

    await page.getByLabel("petal_length(cm)").fill("1.4");
    await page.getByLabel("petal_width(cm)").fill("0.2");
    await page.getByRole("button", { name: "Predict" }).click();

    const probs = page.getByRole("list", { name: "Class probabilities" });
    await expect(probs).toBeVisible();
    await expect(probs.getByRole("listitem")).toHaveCount(3);
    await expect(page.getByText(/confidence · v\d/)).toBeVisible();

    await page.getByRole("button", { name: "Correct", exact: true }).click();
    await expect(page.getByText("Thanks — feedback recorded.")).toBeVisible();
  });

  test("labels a wrong prediction with the actual class", async ({ page }) => {
    await startSignedIn(page, "editor");
    await page.goto("/playground?model=iris-classifier");
    await page.getByRole("button", { name: /Random reference row/ }).click();
    await expect(page.getByRole("list", { name: "Class probabilities" })).toBeVisible();
    await page.getByRole("button", { name: "Incorrect", exact: true }).click();
    await page.getByText("Actual class:").locator("..").getByRole("button").first().click();
    await expect(page.getByText("Thanks — feedback recorded.")).toBeVisible();
  });

  test("code snippets reflect the current inputs", async ({ page }) => {
    await startSignedIn(page, "editor");
    await page.goto("/playground?model=iris-classifier");
    await page.getByLabel("sepal_length(cm)").fill("6.1");
    await expect(page.locator("pre").first()).toContainText('"sepal_length":6.1');
    await page.getByRole("tab", { name: "Python" }).click();
    await expect(page.locator("pre").filter({ hasText: "requests" })).toBeVisible();
  });
});
