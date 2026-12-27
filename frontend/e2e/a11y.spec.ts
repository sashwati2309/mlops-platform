import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { settle, startSignedIn, type Theme } from "./support";

/**
 * axe-core audit of the key pages in both themes. Serious and critical violations fail the test;
 * moderate/minor ones are attached to the report for review.
 */
const PAGES: [string, string][] = [
  ["overview", "/"],
  ["system map", "/map"],
  ["live", "/live"],
  ["models", "/models"],
  ["archived models", "/models?archived=1"],
  ["model detail", "/models/iris-classifier"],
  ["versions", "/models/iris-classifier/versions"],
  ["batch predictions", "/models/iris-classifier/batch"],
  ["model card", "/models/iris-classifier/versions/4/card"],
  ["version with lineage", "/models/iris-classifier/versions/4"],
  ["system map, lineage layer", "/map?model=iris-classifier&layer=lineage"],
  ["shadow test", "/models/breast-cancer-screening"],
  ["model monitoring", "/models/iris-classifier/monitoring"],
  ["policy", "/models/breast-cancer-screening/policy"],
  ["experiments", "/experiments"],
  ["jobs", "/jobs"],
  ["monitoring", "/monitoring"],
  ["drift report", "/monitoring/reports/49"],
  ["playground", "/playground?model=iris-classifier"],
  ["connect", "/connect"],
  ["datasets", "/datasets"],
  ["activity", "/activity"],
  ["settings · API keys", "/settings/api-keys"],
  ["settings · users", "/settings/users"],
  ["settings · alerts", "/settings/alerts"],
  ["settings · features", "/settings/features"],
  ["settings · AI", "/settings/ai"],
];

async function audit(page: Page, name: string) {
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"])
    // Recharts draws decorative SVG internals that axe cannot reason about.
    .exclude(".recharts-wrapper")
    .analyze();
  const blocking = results.violations.filter(
    (v) => v.impact === "serious" || v.impact === "critical",
  );
  await test.info().attach(`axe-${name}.json`, {
    body: JSON.stringify(results.violations, null, 2),
    contentType: "application/json",
  });
  expect(
    blocking.map(
      (v) =>
        `${v.id} (${v.impact}): ${v.help} → ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`,
    ),
    `serious/critical axe violations on ${name}`,
  ).toEqual([]);
}

for (const theme of ["dark", "light"] as Theme[]) {
  test.describe(`accessibility (${theme})`, () => {
    test(`login page`, async ({ page }) => {
      await page.addInitScript((t) => localStorage.setItem("driftwise.theme", t), theme);
      await page.goto("/login");
      await settle(page);
      await audit(page, `login-${theme}`);
    });

    for (const [name, path] of PAGES) {
      test(name, async ({ page }) => {
        await startSignedIn(page, "admin", theme);
        await page.goto(path);
        await settle(page);
        await audit(page, `${name}-${theme}`);
      });
    }
  });
}
