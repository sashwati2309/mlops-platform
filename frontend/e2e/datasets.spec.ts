import path from "node:path";
import { expect, test } from "@playwright/test";
import { navTo, pageHeading, startSignedIn } from "./support";

/** A small CSV with a text column the model can't use. */
const THINGS_CSV = [
  "size,weight,color,label",
  ...Array.from({ length: 24 }, (_, i) =>
    [i, i % 2 ? 9 + i / 10 : 1 + i / 10, i % 3 ? "red" : "blue", i % 2 ? "big" : "small"].join(","),
  ),
].join("\n");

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

  test("creates a model from an uploaded CSV and says which columns were ignored", async ({
    page,
  }) => {
    await startSignedIn(page, "admin");
    await page.goto("/datasets?upload=1");
    const upload = page.getByRole("dialog");
    await upload.getByLabel("CSV file").setInputFiles({
      name: "things.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(THINGS_CSV),
    });
    await upload.getByRole("button", { name: "Upload", exact: true }).click();
    await expect(pageHeading(page, "things")).toBeVisible();

    await navTo(page, "Models");
    await page.getByRole("button", { name: "Create model" }).first().click();
    const create = page.getByRole("dialog");
    await create.getByLabel("Display name").fill("Things");
    await create.getByRole("combobox", { name: "Dataset" }).click();
    await page.getByRole("option", { name: "things" }).click();
    await expect(create.getByRole("combobox", { name: "Target column" })).toHaveText("label");
    await create.getByRole("button", { name: "Create model" }).click();
    await expect(pageHeading(page, "Things")).toBeVisible();
    await expect(page.getByText("1 column ignored")).toBeVisible();
    await expect(page.getByRole("link", { name: "things", exact: true })).toBeVisible();
  });

  test("admins delete an unused dataset; a reference can't be deleted", async ({ page }) => {
    await startSignedIn(page, "admin");
    await page.goto("/datasets?upload=1");
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("CSV file").setInputFiles({
      name: "scratch.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("a,b\n1,2\n"),
    });
    await dialog.getByRole("button", { name: "Upload", exact: true }).click();
    await expect(pageHeading(page, "scratch")).toBeVisible();
    await page.getByRole("button", { name: "Delete" }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Delete dataset" }).click();
    await expect(page.getByText("Deleted scratch")).toBeVisible();
    await expect(pageHeading(page, "Datasets")).toBeVisible();
    await expect(page.getByText("scratch", { exact: true })).toHaveCount(0);

    // The iris reference is in use: the API answers 409 dataset_in_use.
    await page.getByText("iris-reference").first().click();
    await expect(pageHeading(page, "iris-reference")).toBeVisible();
    await page.getByRole("button", { name: "Delete" }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Delete dataset" }).click();
    await expect(page.getByText("Couldn't delete the dataset")).toBeVisible();
  });
});
