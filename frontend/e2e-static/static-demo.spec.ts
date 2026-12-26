import { expect, test, type Page } from "@playwright/test";

/** Failed requests, except the documents that a static host answers with `404.html`. */
function collectFailures(page: Page) {
  const failures: string[] = [];
  page.on("response", (r) => {
    if (r.status() >= 400 && r.request().resourceType() !== "document") {
      failures.push(`${r.status()} ${r.url()}`);
    }
  });
  page.on("requestfailed", (r) => {
    if (r.failure()?.errorText !== "net::ERR_ABORTED") failures.push(`failed ${r.url()}`);
  });
  page.on("pageerror", (e) => failures.push(e.message));
  return failures;
}

async function signIn(page: Page) {
  await page.getByLabel("Email").fill("admin@driftwise.dev");
  await page.getByLabel("Password", { exact: true }).fill("driftwise");
  await page.getByRole("button", { name: "Sign in" }).click();
}

test("the demo runs under a sub-path with no backend", async ({ page }) => {
  const failures = collectFailures(page);
  await page.goto("./");
  await signIn(page);
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
  // The router's home has no trailing slash; the host redirects it, so a reload works too.
  await expect(page).toHaveURL(/\/driftwise\/?$/);
  await page.reload();
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
  await page
    .getByRole("navigation", { name: "Main" })
    .getByRole("link", { name: /^Models/ })
    .click();
  await expect(page).toHaveURL(/\/driftwise\/models$/);
  await expect(page.getByText("iris-classifier").first()).toBeVisible();
  expect(failures).toEqual([]);
});

test("a deep link opens through the 404 page and survives a reload", async ({ page }) => {
  const failures = collectFailures(page);
  const response = await page.goto("models/iris-classifier/versions");
  expect(response?.status()).toBe(404); // what a host without rewrite rules answers
  await signIn(page);
  await expect(page).toHaveURL(/\/driftwise\/models\/iris-classifier\/versions$/);
  await expect(
    page.getByRole("heading", { level: 1, name: "Iris Species Classifier" }),
  ).toBeVisible();
  await page.reload();
  await expect(
    page.getByRole("heading", { level: 1, name: "Iris Species Classifier" }),
  ).toBeVisible();
  expect(failures).toEqual([]);
});

test("icons and the web manifest resolve inside the sub-path", async ({ page, request }) => {
  await page.goto("./");
  const hrefs = await page
    .locator('link[rel~="icon"], link[rel="apple-touch-icon"], link[rel="manifest"]')
    .evaluateAll((links) => links.map((l) => (l as HTMLLinkElement).href));
  expect(hrefs).toHaveLength(4);
  const manifestUrl = hrefs.find((h) => h.endsWith(".webmanifest"))!;
  const manifest = (await (await request.get(manifestUrl)).json()) as {
    start_url: string;
    icons: { src: string }[];
  };
  expect(new URL(manifest.start_url, manifestUrl).pathname).toBe("/driftwise/");
  for (const url of [...hrefs, ...manifest.icons.map((i) => new URL(i.src, manifestUrl).href)]) {
    expect((await request.get(url)).status(), url).toBe(200);
  }
});

test("the System page offers no links to services the demo doesn't have", async ({ page }) => {
  await page.goto("./");
  await signIn(page);
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
  await page.goto("settings/system");
  await expect(page.getByText("Application database")).toBeVisible();
  await expect(page.getByRole("link", { name: /MLflow UI|API reference|metrics/ })).toHaveCount(0);
});
