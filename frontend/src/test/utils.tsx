import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider } from "react-router";
import { Providers } from "@/App";
import { tokenStore } from "@/lib/api/client";
import { createQueryClient } from "@/lib/query-client";
import { createTestRouter } from "@/router";

export type TestRole = "admin" | "editor" | "viewer" | null;

const USER_IDS: Record<Exclude<TestRole, null>, number> = { admin: 1, editor: 2, viewer: 3 };

/** Render the full app (providers + router) at a path, optionally signed in as a demo role. */
export function renderApp(path: string, { as = "admin" }: { as?: TestRole } = {}) {
  if (as) tokenStore.set(`mock.${USER_IDS[as]}.test`);
  const queryClient = createQueryClient({ test: true });
  const router = createTestRouter([path]);
  const user = userEvent.setup();
  const utils = render(
    <Providers queryClient={queryClient}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return { ...utils, user, router, queryClient };
}

/** Wait for a page heading (h1) to appear. */
export async function findHeading(name: string | RegExp) {
  return screen.findByRole("heading", { level: 1, name }, { timeout: 8000 });
}

export function renderWithProviders(ui: React.ReactElement) {
  const queryClient = createQueryClient({ test: true });
  const user = userEvent.setup();
  return { ...render(<Providers queryClient={queryClient}>{ui}</Providers>), user, queryClient };
}

/**
 * Run axe-core on a container. Colour contrast is excluded because jsdom has no layout or
 * computed colours; contrast is checked against the design tokens separately (docs/frontend.md).
 */
export async function expectNoA11yViolations(container: Element = document.body) {
  const axe = (await import("axe-core")).default;
  const results = await axe.run(container, {
    rules: { "color-contrast": { enabled: false }, region: { enabled: false } },
  });
  const summary = results.violations.map(
    (v) =>
      `${v.id}: ${v.help} (${v.nodes.length})\n  ${v.nodes
        .slice(0, 3)
        .map((n) => n.html.slice(0, 160))
        .join("\n  ")}`,
  );
  if (summary.length)
    throw new Error(`axe found ${summary.length} violation(s):\n${summary.join("\n")}`);
}
