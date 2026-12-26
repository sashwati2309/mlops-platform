import { expect, test } from "@playwright/test";
import { navTo, pageHeading, settle, startSignedIn } from "./support";

test.describe("overview and models", () => {
  test.beforeEach(async ({ page }) => {
    await startSignedIn(page, "admin");
  });

  test("overview shows KPIs, the closed loop, traffic and activity @mobile", async ({ page }) => {
    await page.goto("/");
    await expect(pageHeading(page, "Overview")).toBeVisible();
    for (const kpi of [
      "Predictions · 24h",
      "p95 latency · 24h",
      "Live accuracy · 7d",
      "Drift alerts · 7d",
    ]) {
      await expect(page.getByText(kpi)).toBeVisible();
    }
    await expect(page.getByRole("heading", { name: "Closed loop" })).toBeVisible();
    await expect(page.getByRole("img", { name: "Requests per hour" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Recent activity" })).toBeVisible();
  });

  test("archives a model, finds it among the archived ones and restores it", async ({ page }) => {
    await page.goto("/models/breast-cancer-screening");
    await page.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: /Archive model/ }).click();
    const dialog = page.getByRole("alertdialog");
    await expect(dialog.getByText(/Nothing is deleted/)).toBeVisible();
    await dialog.getByRole("button", { name: "Archive model" }).click();
    await expect(page.getByRole("button", { name: "Restore model" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Train", exact: true })).toHaveCount(0);

    // Client-side navigation: the mocked API keeps its state only within one page load.
    await navTo(page, "Models");
    await expect(page.getByText("Iris Species Classifier").first()).toBeVisible();
    await expect(page.getByText("breast-cancer-screening")).toHaveCount(0);
    await page.getByRole("radio", { name: "Archived" }).click();
    await page.getByText("breast-cancer-screening").first().click();
    await page.getByRole("button", { name: "Restore model" }).click();
    await expect(page.getByRole("button", { name: "Train", exact: true })).toBeVisible();
  });

  test("models list filters, then opens a model and its tabs", async ({ page }) => {
    await page.goto("/models");
    await expect(pageHeading(page, "Models")).toBeVisible();
    await page.getByPlaceholder("Search models…").fill("wine");
    await expect(page.getByText("Iris Species Classifier")).toHaveCount(0);
    await page.getByPlaceholder("Search models…").fill("");
    await page.getByText("Iris Species Classifier").first().click();
    await expect(pageHeading(page, "Iris Species Classifier")).toBeVisible();
    await expect(page.getByText("Champion metrics")).toBeVisible();

    await page.getByRole("tab", { name: /Versions/ }).click();
    await expect(page).toHaveURL(/\/models\/iris-classifier\/versions$/);
    await expect(page.getByText(/did not beat champion/).first()).toBeVisible();

    await page.getByRole("tab", { name: "Monitoring" }).click();
    await expect(page.getByText("Feature drift heatmap")).toBeVisible();

    await page.getByRole("tab", { name: "Predictions" }).click();
    await expect(page.getByText("Prediction log")).toBeVisible();

    await page.getByRole("tab", { name: "Policy" }).click();
    await expect(page.getByText("Monitoring schedule")).toBeVisible();
  });

  test("promotes a challenger with a reason", async ({ page }) => {
    await page.goto("/models/breast-cancer-screening");
    await expect(pageHeading(page, "Breast Cancer Screening")).toBeVisible();
    await expect(page.getByText("Champion v3", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: /Review & promote/ }).click();

    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("heading", { name: /Promote v4 to champion/ })).toBeVisible();
    await dialog.getByLabel(/Reason/).fill("Reviewed with the clinical lead; recall improved.");
    await dialog.getByRole("button", { name: /Promote v4/ }).click();

    await expect(page.getByText("v4 is now the champion")).toBeVisible();
    await expect(dialog).toBeHidden();
    await expect(page.getByText("Champion v4", { exact: true })).toBeVisible();
    await expect(page.getByText(/waiting for review/)).toHaveCount(0);

    // The reason lands in the audit trail (navigate in-app: a reload resets the mock data).
    await navTo(page, "Activity");
    await expect(page.getByText(/Reviewed with the clinical lead/).first()).toBeVisible();
  });

  test("overriding a rejected version requires a reason", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions");
    const row = page.getByRole("listitem").filter({ hasText: "Gradient boosting" }).first();
    await row.getByRole("button", { name: "Promote" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("button", { name: /Promote v5/ }).click();
    await expect(dialog.getByText(/explain why you are overriding/)).toBeVisible();
  });

  test("rolls back to the previous champion", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions");
    await expect(page.getByText("Champion v4", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Roll back" }).first().click();
    const dialog = page.getByRole("alertdialog").or(page.getByRole("dialog"));
    await expect(dialog.getByText(/Roll back to v3/)).toBeVisible();
    await dialog.getByRole("button", { name: /^Roll back$/ }).click();
    await expect(page.getByText("Rolled back to v3")).toBeVisible();
    await expect(page.getByText("Champion v3", { exact: true })).toBeVisible();
  });

  test("compares selected versions", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions");
    await page.getByLabel("Select v4 for comparison").check();
    await page.getByLabel("Select v3 for comparison").check();
    await page.getByRole("button", { name: /Compare 2/ }).click();
    await expect(pageHeading(page, "Compare versions")).toBeVisible();
    await expect(page).toHaveURL(/compare\?versions=/);
    await expect(page.getByRole("cell", { name: "Accuracy" })).toBeVisible();
    await expect(page.getByText("Parameters")).toBeVisible();
  });

  test("version detail shows the gate decision and confusion matrix", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions/4");
    await settle(page);
    await expect(page.getByText("Promotion gate · Beat the champion")).toBeVisible();
    await expect(page.getByText("Confusion matrix")).toBeVisible();
    await expect(page.getByText("Feature importance")).toBeVisible();
  });

  test("a candidate that regresses a guardrail is rejected and says why", async ({ page }) => {
    await page.goto("/models/iris-classifier/versions/5");
    await expect(page.getByText("Promotion gate · Failed a guardrail")).toBeVisible();
    const row = page
      .getByRole("table", { name: "Guardrail checks" })
      .getByRole("row", { name: /Log loss/ });
    await expect(row.getByText("Failed")).toBeVisible();
    // The job that trained it shows the same verdict.
    await page.getByRole("link", { name: /Train #\d+/ }).click();
    await expect(page.getByText("Promotion gate · Failed a guardrail")).toBeVisible();
    await expect(page.getByRole("log").getByText(/guardrail log_loss: .* FAIL/)).toBeVisible();
  });
});
