import path from "node:path";
import { expect, test } from "@playwright/test";
import { pageHeading, startSignedIn } from "./support";

const FIXTURE = path.join(import.meta.dirname, "fixtures", "iris-sample.csv");

test.describe("datasets", () => {
  test("uploads a CSV validated against a model schema", async ({ page }) => {
    await startSignedIn(page, "editor");
    await page.goto("/datasets");
    await expect(pageHeading(page, "Datasets")).toBeVisible();
    await page.getByRole("button", { name: "Upload dataset" }).click();

    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("CSV file").setInputFiles(FIXTURE);
    await expect(dialog.getByLabel("Name")).toHaveValue("iris-sample");

    await dialog.getByRole("combobox", { name: "Model" }).click();
    await page.getByRole("option", { name: /Iris Species Classifier/ }).click();
    await expect(dialog.getByRole("status")).toContainText("feature columns found");

    await dialog.getByRole("button", { name: "Upload", exact: true }).click();
    await expect(page.getByText("Uploaded iris-sample")).toBeVisible();
    await expect(pageHeading(page, "iris-sample")).toBeVisible();
    await expect(page.getByText("Feature profile")).toBeVisible();
    await expect(page.getByText("30", { exact: true }).first()).toBeVisible();
  });

  test("flags a CSV that is missing schema columns", async ({ page }) => {
    await startSignedIn(page, "editor");
    await page.goto("/datasets?upload=1");
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("CSV file").setInputFiles({
      name: "broken.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("sepal_length,species\n5.1,setosa\n"),
    });
    await dialog.getByRole("combobox", { name: "Model" }).click();
    await page.getByRole("option", { name: /Iris Species Classifier/ }).click();
    await expect(dialog.getByRole("alert")).toContainText("missing");
  });
});
