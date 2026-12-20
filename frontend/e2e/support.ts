import { expect, type Page } from "@playwright/test";

/** Demo accounts seeded by the mock API (password `driftwise`). */
export const USERS = {
  admin: { id: 1, email: "admin@driftwise.dev" },
  editor: { id: 2, email: "editor@driftwise.dev" },
  viewer: { id: 3, email: "viewer@driftwise.dev" },
} as const;
export type Role = keyof typeof USERS;
export const PASSWORD = "driftwise";

export type Theme = "dark" | "light";

/**
 * Starts the page already signed in (mock tokens are `mock.<userId>.<anything>`), so tests that are
 * not about the login flow skip the form. Optionally pins the theme.
 */
export async function startSignedIn(
  page: Page,
  role: Role = "admin",
  theme?: Theme,
  opts: { jobSpeed?: number } = {},
) {
  const token = `mock.${USERS[role].id}.e2e`;
  await page.addInitScript(
    ([t, th, speed]) => {
      if (!sessionStorage.getItem("e2e.seeded")) {
        localStorage.setItem("driftwise.token", t);
        if (th) localStorage.setItem("driftwise.theme", th);
        // Mock-mode only: run jobs faster than wall-clock time (see src/mocks/db.ts).
        if (speed) localStorage.setItem("driftwise.mock.jobSpeed", speed);
        sessionStorage.setItem("e2e.seeded", "1");
      }
    },
    [token, theme ?? "", opts.jobSpeed ? String(opts.jobSpeed) : ""] as const,
  );
}

/** Clicks a main-navigation link (in-app navigation keeps the in-memory mock state). */
export async function navTo(page: Page, name: string) {
  await page
    .getByRole("navigation", { name: "Main" })
    .getByRole("link", { name: new RegExp(`^${name}`) })
    .click();
}

/** Signs in through the real login form. */
export async function signInWithForm(page: Page, role: Role = "admin") {
  await page.goto("/login");
  await page.getByLabel("Email").fill(USERS[role].email);
  await page.getByLabel("Password", { exact: true }).fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Overview" })).toBeVisible();
}

/** The `<h1>` of the current page. */
export const pageHeading = (page: Page, name: string | RegExp) =>
  page.getByRole("heading", { level: 1, name });

/** Calls the (mocked) API from inside the page, authenticated as the current session. */
export async function api<T = unknown>(page: Page, path: string): Promise<T> {
  return page.evaluate(async (p) => {
    const token = localStorage.getItem("driftwise.token") ?? "";
    const res = await fetch(`/api/v1${p}`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) throw new Error(`${p} → ${res.status}`);
    return res.json();
  }, path) as Promise<T>;
}

/** Waits until data has loaded and entrance animations have settled. */
export async function settle(page: Page, ms = 700) {
  // Routes are lazy-loaded: wait until the page has actually rendered its heading.
  await expect(page.getByRole("heading").first()).toBeVisible({ timeout: 20_000 });
  await page.waitForLoadState("networkidle");
  await expect(page.locator(".skeleton-shimmer")).toHaveCount(0, {
    timeout: 15_000,
  });
  await page.waitForTimeout(ms);
}
