import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const switchOff = () => {
  getDb().features.find((f) => f.key === "accuracy_alerts")!.enabled = false;
};

describe("Accuracy alerts", () => {
  it("shows live accuracy against its threshold on the monitoring tab", async () => {
    renderApp("/models/wine-cultivar-classifier/monitoring", { as: "viewer" });
    const title = await screen.findByText(/Live accuracy · 14 days/);
    const card = title.closest("[data-slot='card']") ?? title.parentElement!.parentElement!;
    expect(await within(card as HTMLElement).findByText("Accuracy low")).toBeInTheDocument();
    expect(
      screen.getByText(/Rule: at most 5\.0 pp below the champion's hold-out accuracy/),
    ).toBeInTheDocument();
    expect(screen.getByText("Threshold", { selector: "dt" })).toBeInTheDocument();
    expect(screen.getByText(/needed$/)).toHaveTextContent("30 needed");
    expect(
      screen.getByRole("img", { name: "Live accuracy of each check against its threshold" }),
    ).toBeInTheDocument();
    // Viewers see the result but cannot start a check.
    expect(screen.getByRole("button", { name: /Check now/ })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    await expectNoA11yViolations();
  });

  it("lets an editor start a check now", async () => {
    const { user } = renderApp("/models/iris-classifier/monitoring", { as: "editor" });
    await user.click(await screen.findByRole("button", { name: /Check now/ }));
    expect(await screen.findByText(/Accuracy check #\d+ queued/)).toBeInTheDocument();
    const job = getDb().jobs.at(-1)!;
    expect(job).toMatchObject({ type: "accuracy_check", model_name: "iris-classifier" });
  });

  it("puts a badge on the model page and the threshold on the accuracy chart", async () => {
    renderApp("/models/wine-cultivar-classifier");
    await findHeading("Wine Cultivar Classifier");
    expect(await screen.findByRole("button", { name: "Accuracy low" })).toBeInTheDocument();
    expect(await screen.findByText("Accuracy alert threshold")).toBeInTheDocument();
  });

  it("says when nothing has been decided yet", async () => {
    getDb().accuracyChecks = [];
    renderApp("/models/iris-classifier/monitoring");
    expect(await screen.findByText("No accuracy checks yet")).toBeInTheDocument();
    expect(await screen.findAllByText("Accuracy unknown")).not.toHaveLength(0);
  });

  it("edits the rule on the policy tab, with validation", async () => {
    const { user } = renderApp("/models/iris-classifier/policy", { as: "editor" });
    expect(await screen.findByText("Scheduled accuracy checks")).toBeInTheDocument();
    const drop = screen.getByRole("checkbox", { name: "Allowed drop" });
    const floor = screen.getByRole("checkbox", { name: "Absolute floor" });
    expect(drop).toBeChecked();
    expect(floor).not.toBeChecked();

    // Neither rule: refused before anything is sent.
    await user.click(drop);
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    expect(await screen.findByText("Choose a floor, an allowed drop, or both.")).toBeVisible();
    expect(getDb().model("iris-classifier")!.policy.accuracy_drop).toBe(0.05);

    await user.click(floor);
    expect(screen.getByRole("slider", { name: "Absolute floor" })).toHaveAttribute(
      "aria-valuenow",
      "0.8",
    );
    const labels = screen.getByRole("spinbutton", { name: "Minimum labels" });
    await user.clear(labels);
    await user.type(labels, "50");
    await user.click(screen.getByRole("combobox", { name: "When it falls" }));
    await user.click(await screen.findByRole("option", { name: "Alert and retrain" }));
    await expectNoA11yViolations();
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    await waitFor(() =>
      expect(getDb().model("iris-classifier")!.policy).toMatchObject({
        accuracy_floor: 0.8,
        accuracy_drop: null,
        accuracy_min_labels: 50,
        accuracy_action: "both",
      }),
    );
  });

  it("checks the window and the label count", async () => {
    const { user } = renderApp("/models/iris-classifier/policy", { as: "editor" });
    const window = await screen.findByRole("spinbutton", { name: "Accuracy window (hours)" });
    await user.clear(window);
    await user.type(window, "5000");
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    expect(await screen.findByText("At most 90 days")).toBeInTheDocument();
    expect(getDb().model("iris-classifier")!.policy.accuracy_window_hours).toBe(24);
  });

  it("is gone everywhere when switched off, and the policy still saves", async () => {
    switchOff();
    const first = renderApp("/models/wine-cultivar-classifier/monitoring");
    await screen.findByText(/Drift share · 14 days/);
    expect(screen.queryByText(/Live accuracy · 14 days/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Accuracy (low|OK)/ })).not.toBeInTheDocument();
    first.unmount();

    const { user } = renderApp("/models/wine-cultivar-classifier/policy", { as: "editor" });
    await screen.findByText("Monitoring schedule");
    expect(screen.queryByText("Scheduled accuracy checks")).not.toBeInTheDocument();
    await user.click(screen.getByRole("switch", { name: "Retrain on drift" }));
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    await waitFor(() =>
      expect(getDb().model("wine-cultivar-classifier")!.policy.auto_retrain).toBe(true),
    );
    expect(getDb().events.at(-1)!.message).toBe("Changed: auto_retrain.");
  });
});
