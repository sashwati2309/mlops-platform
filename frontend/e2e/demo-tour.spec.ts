import fs from "node:fs";
import path from "node:path";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { PASSWORD, USERS, pageHeading } from "./support";

/**
 * Scripted ~30 s product tour recorded as video for the README (`npm run demo:record`, which then
 * converts it to docs/assets/demo.gif|webp with ffmpeg). Opt-in with DEMO_TOUR=1.
 *
 *   login → overview → model detail → drift report → playground predict → promote a challenger
 */
const OUT =
  process.env.DEMO_VIDEO ?? path.resolve(import.meta.dirname, "../test-results/demo-tour.webm");
const SIZE = { width: 1280, height: 800 };
const CLOCK = new Date(process.env.SCREENSHOT_CLOCK ?? "2026-12-18T14:20:00Z");

test.skip(!process.env.DEMO_TOUR, "set DEMO_TOUR=1 to record the demo tour");
test.use({
  viewport: SIZE,
  video: { mode: "on", size: SIZE },
  colorScheme: "dark",
  reducedMotion: "no-preference",
});

/** A visible cursor: Playwright videos don't show the real pointer. */
const CURSOR = `
  addEventListener("DOMContentLoaded", () => {
    const c = document.createElement("div");
    c.id = "demo-cursor";
    Object.assign(c.style, {
      position: "fixed", left: "0", top: "0", width: "18px", height: "18px", zIndex: "2147483647",
      borderRadius: "50%", pointerEvents: "none", transform: "translate(-50%, -50%)",
      background: "rgba(152, 135, 239, 0.35)", border: "2px solid rgba(255,255,255,0.9)",
      boxShadow: "0 0 0 4px rgba(152,135,239,0.25)", transition: "width .12s, height .12s",
    });
    document.body.appendChild(c);
    addEventListener("mousemove", (e) => { c.style.left = e.clientX + "px"; c.style.top = e.clientY + "px"; }, true);
    addEventListener("mousedown", () => { c.style.width = "12px"; c.style.height = "12px"; }, true);
    addEventListener("mouseup", () => { c.style.width = "18px"; c.style.height = "18px"; }, true);
  });
`;

async function glideTo(page: Page, target: Locator) {
  await target.scrollIntoViewIfNeeded();
  const box = await target.boundingBox();
  if (!box) throw new Error("target not visible");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 18 });
}

async function glideClick(page: Page, target: Locator) {
  await glideTo(page, target);
  await page.waitForTimeout(150);
  await target.click();
}

/** Lets data load and entrance animations finish before the camera "looks" at a page. */
async function settled(page: Page, ms: number) {
  await page.waitForLoadState("networkidle");
  await expect(page.locator(".skeleton-shimmer")).toHaveCount(0, { timeout: 15_000 });
  await page.waitForTimeout(ms);
}

async function smoothScroll(page: Page, dy: number, ms = 900) {
  const steps = 18;
  for (let i = 0; i < steps; i++) {
    await page.mouse.wheel(0, dy / steps);
    await page.waitForTimeout(ms / steps);
  }
}

test("demo tour", async ({ page }) => {
  test.setTimeout(120_000);
  await page.clock.install({ time: CLOCK });
  await page.addInitScript(CURSOR);
  await page.addInitScript(() => localStorage.setItem("driftwise.theme", "dark"));
  await page.mouse.move(640, 400);

  // 1 · Sign in
  await page.goto("/login");
  await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
  await page.waitForTimeout(900);
  await glideClick(page, page.getByLabel("Email"));
  await page.getByLabel("Email").pressSequentially(USERS.admin.email, { delay: 28 });
  await glideClick(page, page.getByLabel("Password", { exact: true }));
  await page.getByLabel("Password", { exact: true }).pressSequentially(PASSWORD, { delay: 40 });
  await glideClick(page, page.getByRole("button", { name: "Sign in" }));

  // 2 · Overview
  await expect(pageHeading(page, "Overview")).toBeVisible();
  await settled(page, 2200);
  await smoothScroll(page, 420);
  await page.waitForTimeout(1200);
  await smoothScroll(page, -420, 500);

  // 3 · Model detail
  await glideClick(
    page,
    page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Models" }),
  );
  await expect(pageHeading(page, "Models")).toBeVisible();
  await settled(page, 700);
  await glideClick(page, page.getByText("Iris Species Classifier").first());
  await expect(pageHeading(page, "Iris Species Classifier")).toBeVisible();
  await settled(page, 1800);

  // 4 · Drift report
  await glideClick(page, page.getByRole("tab", { name: "Monitoring" }));
  await expect(page.getByText("Feature drift heatmap")).toBeVisible();
  await settled(page, 1400);
  await smoothScroll(page, 500);
  await glideClick(page, page.getByRole("row").filter({ hasText: "Dataset drift" }).first());
  await expect(pageHeading(page, /Drift report #\d+/)).toBeVisible();
  await settled(page, 1500);
  await smoothScroll(page, 380);
  await page.waitForTimeout(1300);

  // 5 · Playground
  await glideClick(
    page,
    page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Playground" }),
  );
  await expect(pageHeading(page, "Playground")).toBeVisible();
  await settled(page, 800);
  await glideClick(page, page.getByRole("button", { name: /Drifted sample/ }));
  await expect(page.getByRole("list", { name: "Class probabilities" })).toBeVisible();
  await page.waitForTimeout(1300);
  await glideClick(page, page.getByRole("button", { name: "Predict" }));
  await page.waitForTimeout(1400);

  // 6 · Promote a challenger
  await page.keyboard.press("ControlOrMeta+k");
  await page.getByPlaceholder("Search pages, models and actions…").pressSequentially("breast", {
    delay: 45,
  });
  await page.waitForTimeout(500);
  await page.keyboard.press("Enter");
  await expect(pageHeading(page, "Breast Cancer Screening")).toBeVisible();
  await settled(page, 1200);
  await glideClick(page, page.getByRole("button", { name: /Review & promote/ }));
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await page.waitForTimeout(900);
  await glideClick(page, dialog.getByLabel(/Reason/));
  await dialog.getByLabel(/Reason/).pressSequentially("Recall on malignant improved; reviewed.", {
    delay: 22,
  });
  await glideClick(page, dialog.getByRole("button", { name: /Promote v4/ }));
  await expect(page.getByText("v4 is now the champion")).toBeVisible();
  await page.waitForTimeout(2200);

  const video = page.video();
  await page.close();
  if (video) {
    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    await video.saveAs(OUT);
  }
});
