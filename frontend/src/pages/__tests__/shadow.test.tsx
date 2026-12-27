import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const BCS = "/models/breast-cancer-screening";

async function shadowPanel() {
  return screen.findByRole("region", { name: "Shadow tests" });
}

describe("Shadow tests", () => {
  it("show live numbers and the policy's checks on the model page", async () => {
    renderApp(BCS, { as: "viewer" });
    const panel = await shadowPanel();
    expect(within(panel).getByText(/Shadow test #1/)).toHaveTextContent(
      "Shadow test #1 · v4 against champion v3",
    );
    expect(within(panel).getByText("Running")).toBeInTheDocument();
    expect(within(panel).getByText("Agreement", { selector: "p" })).toBeInTheDocument();
    expect(within(panel).getByText(/^\d+ of \d+ rows$/)).toBeInTheDocument();
    expect(
      within(panel).getByText(/^The shadow test passed: \d+ rows, agreement 96\.\d%/),
    ).toBeInTheDocument();
    expect(within(panel).getByText("Rows scored by both")).toBeInTheDocument();
    expect(within(panel).getByText(/25% of live requests/)).toBeInTheDocument();
    // A viewer sees the Stop button but cannot use it.
    expect(within(panel).getByRole("button", { name: "Stop" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    // The waiting challenger's banner points at its shadow test.
    expect(screen.getByText(/answers live requests in a shadow test \(#1\)/)).toBeInTheDocument();
    await expectNoA11yViolations();
  });

  it("lets an editor stop a running test", async () => {
    const { user } = renderApp(BCS, { as: "editor" });
    const panel = await shadowPanel();
    await user.click(within(panel).getByRole("button", { name: "Stop" }));
    expect(await within(panel).findByText("Stopped")).toBeInTheDocument();
    expect(within(panel).queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();
    expect(getDb().events.at(-1)).toMatchObject({
      type: "shadow.stopped",
      payload: { test_id: 1, reason: "manual" },
    });
    // With the test over, a new one can be started.
    expect(within(panel).getByRole("button", { name: /Start shadow test/ })).toBeInTheDocument();
  });

  it("starts a test from the model menu", async () => {
    getDb().shadowTests = [];
    const { user } = renderApp(BCS, { as: "editor" });
    await findHeading("Breast Cancer Screening");
    await user.click(screen.getByRole("button", { name: "More actions" }));
    await user.click(await screen.findByRole("menuitem", { name: /Start shadow test/ }));
    const dialog = await screen.findByRole("dialog", { name: /Start a shadow test/ });
    expect(within(dialog).getByRole("combobox", { name: "Version" })).toHaveTextContent(
      "v4 · challenger",
    );
    const rate = within(dialog).getByRole("spinbutton", { name: /Share of requests/ });
    await user.clear(rate);
    await user.type(rate, "0");
    expect(within(dialog).getByText("Between 1 and 100 percent")).toBeInTheDocument();
    await user.clear(rate);
    await user.type(rate, "50");
    await user.type(within(dialog).getByRole("spinbutton", { name: /Request budget/ }), "500");
    await expectNoA11yViolations();
    await user.click(within(dialog).getByRole("button", { name: "Start test" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const test = getDb().shadowTests[0]!;
    expect(test).toMatchObject({ version: 4, sampleRate: 0.5, maxRequests: 500 });
    expect(test.endsMs).toBeGreaterThan(Date.now());
    const panel = await shadowPanel();
    expect(await within(panel).findByText(/50% of live requests · up to 500/)).toBeInTheDocument();
  });

  it("shows the champion's own tests on the version page, but no start button", async () => {
    renderApp(`${BCS}/versions/4`, { as: "editor" });
    const panel = await shadowPanel();
    expect(within(panel).getByText(/Shadow test #1/)).toBeInTheDocument();
    expect(within(panel).queryByRole("button", { name: /Start shadow test/ })).toBeNull();
  });

  it("disappears when the part is switched off", async () => {
    getDb().features.find((f) => f.key === "shadow")!.enabled = false;
    const { user } = renderApp(BCS, { as: "editor" });
    await findHeading("Breast Cancer Screening");
    await screen.findByText("Champion metrics");
    expect(screen.queryByRole("region", { name: "Shadow tests" })).toBeNull();
    await user.click(screen.getByRole("button", { name: "More actions" }));
    await screen.findByRole("menuitem", { name: /Promote challenger/ });
    expect(screen.queryByRole("menuitem", { name: /Start shadow test/ })).toBeNull();
  });

  it("keeps the shadow checks disabled, readable and unchanged while not required", async () => {
    const before = { ...getDb().model("breast-cancer-screening")!.policy };
    const { user } = renderApp(`${BCS}/policy`, { as: "editor" });
    const rows = await screen.findByRole("spinbutton", { name: "Rows to score" });
    expect(rows).toBeDisabled();
    expect(screen.getByRole("spinbutton", { name: "Labelled rows" })).toBeDisabled();
    expect(screen.getByRole("slider", { name: "Minimum agreement" })).toHaveAttribute(
      "data-disabled",
    );
    await expectNoA11yViolations();
    // Another change still saves, and the shadow checks keep their values.
    const window = screen.getByRole("spinbutton", { name: "Accuracy window (hours)" });
    await user.clear(window);
    await user.type(window, "12");
    await user.click(screen.getByRole("button", { name: "Save policy" }));
    await waitFor(() =>
      expect(getDb().model("breast-cancer-screening")!.policy.accuracy_window_hours).toBe(12),
    );
    expect(getDb().model("breast-cancer-screening")!.policy).toMatchObject({
      require_shadow: false,
      shadow_min_samples: before.shadow_min_samples,
      shadow_min_labeled: before.shadow_min_labeled,
    });
  });

  it("lets an editor require a passed shadow test in the policy", async () => {
    const { user } = renderApp(`${BCS}/policy`, { as: "editor" });
    const toggle = await screen.findByRole("switch", { name: "Require a passed shadow test" });
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    const rows = screen.getByRole("spinbutton", { name: "Rows to score" });
    await user.clear(rows);
    await user.type(rows, "5");
    await user.click(screen.getByRole("button", { name: "Save policy" }));
    expect(await screen.findByText("At least 10 rows")).toBeInTheDocument();
    await user.clear(rows);
    await user.type(rows, "300");
    await user.click(screen.getByRole("button", { name: "Save policy" }));
    await waitFor(() =>
      expect(getDb().model("breast-cancer-screening")!.policy).toMatchObject({
        require_shadow: true,
        shadow_min_samples: 300,
      }),
    );
  });
});
