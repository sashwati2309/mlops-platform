import { expect, test } from "@playwright/test";
import { startSignedIn } from "./support";

test.describe("AI connection, insights and assistant", () => {
  test("an admin connects an AI service; insights and the assistant use it @mobile", async ({
    page,
  }) => {
    await startSignedIn(page, "admin", "dark");
    await page.goto("/settings/features");
    for (const name of ["Insights", "AI assistant"]) {
      await page.getByRole("switch", { name }).click();
      await expect(page.getByRole("switch", { name })).toBeChecked();
    }

    // Rule-based notes before anything is connected.
    await page
      .getByRole("navigation", { name: "Main" })
      .getByRole("link", { name: /^Overview/ })
      .click();
    const insights = page.getByRole("region", { name: "Insights" });
    await expect(insights.getByText("Rule-based")).toBeVisible();

    await page.getByRole("button", { name: "Open the assistant" }).click();
    await expect(page.getByRole("dialog").getByText("No AI service is connected")).toBeVisible();
    await page.getByRole("dialog").getByRole("link", { name: "Open AI settings" }).click();

    await page.getByRole("combobox", { name: "Provider" }).click();
    await page.getByRole("option", { name: "Claude (Anthropic)" }).click();
    await page.getByLabel(/^API key/).fill("sk-ant-e2e-example-key-1234");
    await page.getByRole("button", { name: /Test connection/ }).click();
    await expect(page.getByRole("status")).toContainText("Connected.");
    await page.getByRole("button", { name: "Save" }).click();
    await expect(page.getByText(/A key is stored \(…1234\)/)).toBeVisible();
    await expect(page.getByLabel(/^API key/)).toHaveValue("");

    await page
      .getByRole("navigation", { name: "Main" })
      .getByRole("link", { name: /^Overview/ })
      .click();
    await expect(insights.getByText("AI", { exact: true })).toBeVisible();

    await page.getByRole("button", { name: "Open the assistant" }).click();
    const panel = page.getByRole("dialog");
    await panel.getByRole("textbox", { name: "Your question" }).fill("How are my models doing?");
    await panel.getByRole("button", { name: "Send" }).click();
    // The demo streams its answer word by word, with a Stop button meanwhile.
    await expect(panel.getByRole("button", { name: "Stop the answer" })).toBeVisible();
    await expect(panel.getByText(/no AI service is called/)).toBeVisible({ timeout: 15_000 });
    await expect(panel.getByRole("link", { name: "Overview" })).toBeVisible();
    await panel.getByRole("button", { name: "Chat history" }).click();
    await expect(panel.getByRole("list", { name: "Your chats" })).toContainText(
      "How are my models doing?",
    );
  });
});
