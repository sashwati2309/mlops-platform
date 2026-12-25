import { expect, test } from "@playwright/test";

/**
 * Captures every main page in dark and light at 1440×900 for docs and visual review.
 * Opt-in:  SCREENSHOTS=1 SCREENSHOT_DIR=../docs/assets/screens npx playwright test screenshots --project=chromium
 */
const DIR = process.env.SCREENSHOT_DIR ?? "/tmp/web-shots";
const PAGES: [string, string][] = [
  ["overview", "/"],
  ["models", "/models"],
  ["model-overview", "/models/iris-classifier"],
  ["model-versions", "/models/iris-classifier/versions"],
  ["model-monitoring", "/models/iris-classifier/monitoring"],
  ["model-predictions", "/models/iris-classifier/predictions"],
  ["model-policy", "/models/breast-cancer-screening/policy"],
  ["version-detail", "/models/iris-classifier/versions/4"],
  ["compare", "/models/iris-classifier/compare?versions=3,4,5"],
  ["experiments", "/experiments"],
  ["jobs", "/jobs"],
  ["monitoring", "/monitoring"],
  ["playground", "/playground?model=iris-classifier"],
  ["datasets", "/datasets"],
  ["activity", "/activity"],
  ["settings-api-keys", "/settings/api-keys"],
  ["settings-system", "/settings/system"],
];

test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to capture screenshots");
test.use({ viewport: { width: 1440, height: 900 } });

for (const theme of ["dark", "light"] as const) {
  test(`screenshots (${theme})`, async ({ page }) => {
    test.setTimeout(180_000);
    await page.addInitScript((t) => localStorage.setItem("driftwise.theme", t), theme);
    await page.goto("/login");
    await page.screenshot({ path: `${DIR}/${theme}-login.png` });
    await page.getByLabel("Email").fill("admin@driftwise.dev");
    await page.getByLabel("Password", { exact: true }).fill("driftwise");
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
    for (const [name, path] of PAGES) {
      await page.goto(path);
      await page.waitForLoadState("networkidle");
      await page.waitForTimeout(600);
      await page.screenshot({ path: `${DIR}/${theme}-${name}.png` });
    }
  });
}
