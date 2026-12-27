import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { findHeading, renderApp } from "@/test/utils";

describe("Models list", () => {
  it("lists models and filters by search and status", async () => {
    const { user } = renderApp("/models");
    await findHeading("Models");
    expect(await screen.findByText("Iris Species Classifier")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Search models"), "wine");
    expect(screen.queryByText("Iris Species Classifier")).not.toBeInTheDocument();
    expect(screen.getByText("Wine Cultivar Classifier")).toBeInTheDocument();
    await user.clear(screen.getByLabelText("Search models"));
    await user.click(screen.getByRole("radio", { name: /warning/i }));
    expect(screen.getByText("Wine Cultivar Classifier")).toBeInTheDocument();
    expect(screen.queryByText("Breast Cancer Screening")).not.toBeInTheDocument();
  });

  it("switches to the table view", async () => {
    const { user } = renderApp("/models");
    await screen.findByText("Iris Species Classifier");
    await user.click(screen.getByRole("radio", { name: "Table view" }));
    const table = await screen.findByRole("table");
    expect(within(table).getByText("iris-classifier")).toBeInTheDocument();
  });

  it("creates a model and queues its first training job", async () => {
    const { user, router } = renderApp("/models?create=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Display name"), "Fraud Scoring");
    expect(within(dialog).getByLabelText("Name")).toHaveValue("fraud-scoring");
    await user.click(within(dialog).getByRole("button", { name: "Create model" }));
    // The model page is a lazy route module: wait for it to render, not just for the URL.
    expect(await findHeading("Fraud Scoring")).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/models/fraud-scoring");
    expect(getDb().jobs.some((j) => j.model_name === "fraud-scoring" && j.type === "train")).toBe(
      true,
    );
  });

  it("creates a model from an uploaded CSV and warns about ignored columns", async () => {
    const db = getDb();
    const rows = Array.from({ length: 12 }, (_, i) =>
      [i, i % 2 ? 9 + i / 10 : 1 + i / 10, i % 3 ? "red" : "blue", i % 2 ? "big" : "small"].join(
        ",",
      ),
    );
    const ds = db.uploadDataset({
      name: "things",
      model_name: null,
      kind: "upload",
      csv: ["size,weight,color,label", ...rows].join("\n"),
      createdBy: "t",
    });
    const { user } = renderApp("/models?create=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Display name"), "Things");
    await user.click(within(dialog).getByRole("combobox", { name: "Dataset" }));
    await user.click(await screen.findByRole("option", { name: "things" }));
    // Target defaults to the last column, like the API.
    expect(within(dialog).getByRole("combobox", { name: "Target column" })).toHaveTextContent(
      "label",
    );
    await user.click(within(dialog).getByRole("button", { name: "Create model" }));
    expect(await findHeading("Things")).toBeInTheDocument();
    expect(await screen.findByText("1 column ignored")).toBeInTheDocument();
    expect(
      screen.getByText(/color — Driftwise trains on numeric features only/),
    ).toBeInTheDocument();
    expect(db.model("things")!.def.features.map((f) => f.name)).toEqual(["size", "weight"]);
    // The header links to the current reference dataset.
    expect(screen.getByRole("link", { name: "things" })).toHaveAttribute(
      "href",
      `/datasets/${ds.id}`,
    );
  });

  it("validates the model name", async () => {
    const { user } = renderApp("/models?create=1");
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Display name"), "X");
    await user.clear(within(dialog).getByLabelText("Name"));
    await user.type(within(dialog).getByLabelText("Name"), "Bad Name!");
    await user.click(within(dialog).getByRole("button", { name: "Create model" }));
    expect(await within(dialog).findByText(/Lowercase letters/)).toBeInTheDocument();
  });
});

describe("Model detail", () => {
  it("shows the challenger review banner and promotes it with a reason", async () => {
    const { user } = renderApp("/models/breast-cancer-screening", { as: "editor" });
    expect(await findHeading("Breast Cancer Screening")).toBeInTheDocument();
    expect(await screen.findByText("Challenger v4 is waiting for review")).toBeInTheDocument();
    expect(screen.getByText("drift checks every 6h")).toBeInTheDocument();
    expect(
      await screen.findByRole("link", { name: "breast_cancer-reference" }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Review & promote/ }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/Promote v4 to champion/)).toBeInTheDocument();
    await user.type(within(dialog).getByLabelText(/Reason/), "Clinical sign-off");
    await user.click(within(dialog).getByRole("button", { name: /Promote v4/ }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const m = getDb().model("breast-cancer-screening")!;
    expect(m.versions.find((v) => v.version === 4)!.aliases).toContain("champion");
    expect(m.versions.find((v) => v.version === 3)!.aliases).toContain("previous");
    expect(getDb().events.findLast((e) => e.type === "model.promoted")!.message).toBe(
      "Clinical sign-off",
    );
    // Its shadow test has nothing left to compare once it is the champion.
    expect(getDb().events.at(-1)).toMatchObject({
      type: "shadow.stopped",
      payload: { reason: "promoted" },
    });
  });

  it("renders the versions timeline and rolls back", async () => {
    const { user } = renderApp("/models/iris-classifier/versions", { as: "admin" });
    await findHeading("Iris Species Classifier");
    expect(await screen.findByText(/beats champion 0.887/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Roll back/ }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: /Roll back/ }));
    await waitFor(() =>
      expect(
        getDb()
          .model("iris-classifier")!
          .versions.find((v) => v.version === 3)!.aliases,
      ).toContain("champion"),
    );
    expect(getDb().events.at(-1)!.type).toBe("model.rolled_back");
  });

  it("archives a model and restores it", async () => {
    const { user } = renderApp("/models/iris-classifier", { as: "editor" });
    await findHeading("Iris Species Classifier");
    await user.click(screen.getByRole("button", { name: "More actions" }));
    await user.click(await screen.findByRole("menuitem", { name: /Archive model/ }));
    const dialog = await screen.findByRole("alertdialog");
    expect(within(dialog).getByText(/stops serving predictions/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Archive model" }));

    const restore = await screen.findByRole("button", { name: "Restore model" });
    expect(getDb().model("iris-classifier")!.archivedMs).not.toBeNull();
    expect(getDb().events.at(-1)!.type).toBe("model.archived");
    expect(screen.queryByRole("button", { name: "Train" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Try it" })).not.toBeInTheDocument();

    await user.click(restore);
    expect(await screen.findByRole("button", { name: "Train" })).toBeInTheDocument();
    expect(getDb().model("iris-classifier")!.archivedMs).toBeNull();
  });

  it("explains why a model with unfinished jobs can't be archived", async () => {
    const { user } = renderApp("/models/iris-classifier", { as: "editor" });
    await findHeading("Iris Species Classifier");
    const db = getDb();
    db.enqueue({
      type: "train",
      model: db.model("iris-classifier")!,
      params: {},
      createdBy: "e@example.com",
      trigger: "manual",
    });
    await user.click(screen.getByRole("button", { name: "More actions" }));
    await user.click(await screen.findByRole("menuitem", { name: /Archive model/ }));
    const dialog = await screen.findByRole("alertdialog");
    await user.click(within(dialog).getByRole("button", { name: "Archive model" }));
    expect(await screen.findByText(/Wait for it or cancel it/)).toBeInTheDocument();
    expect(db.model("iris-classifier")!.archivedMs).toBeNull();
  });

  it("doesn't let viewers archive", async () => {
    const { user } = renderApp("/models/iris-classifier", { as: "viewer" });
    await findHeading("Iris Species Classifier");
    await user.click(screen.getByRole("button", { name: "More actions" }));
    expect(await screen.findByRole("menuitem", { name: /Archive model/ })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });

  it("lists archived models separately", async () => {
    const { user } = renderApp("/models", { as: "editor" });
    expect(await screen.findByText("Iris Species Classifier")).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "Archived" }));
    expect(await screen.findByText("No archived models")).toBeInTheDocument();
    const db = getDb();
    db.setArchived(db.model("iris-classifier")!, true, "e@example.com");
    renderApp("/models?archived=1", { as: "editor" });
    expect(await screen.findByText("Iris Species Classifier")).toBeInTheDocument();
  });

  it("renders monitoring with the heatmap and latest report", async () => {
    renderApp("/models/iris-classifier/monitoring");
    await findHeading("Iris Species Classifier");
    expect(await screen.findByText("Feature drift heatmap")).toBeInTheDocument();
    expect(
      await screen.findByRole("figure", { name: /Feature by time drift heatmap/ }),
    ).toBeInTheDocument();
    expect(await screen.findByText("Open full report")).toBeInTheDocument();
  });

  it("labels a prediction inline", async () => {
    const { user } = renderApp("/models/iris-classifier/predictions", { as: "editor" });
    await screen.findByText("Prediction log");
    await user.click(screen.getByRole("radio", { name: "Unlabelled" }));
    const triggers = await screen.findAllByRole("combobox", { name: /Ground-truth label/ });
    await user.click(triggers[0]!);
    await user.click(await screen.findByRole("option", { name: "virginica" }));
    await waitFor(() => expect(getDb().model("iris-classifier")!.feedback.size).toBe(1));
  });

  it("saves the automation policy", async () => {
    const { user } = renderApp("/models/wine-cultivar-classifier/policy", { as: "editor" });
    await screen.findByText("Monitoring schedule");
    const save = screen.getByRole("button", { name: /Save policy/ });
    expect(save).toBeDisabled();
    await user.click(screen.getByRole("switch", { name: "Retrain on drift" }));
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    await user.click(save);
    await waitFor(() =>
      expect(getDb().model("wine-cultivar-classifier")!.policy.auto_retrain).toBe(true),
    );
    expect(getDb().events.at(-1)!.type).toBe("policy.updated");
  });

  it("edits the guardrails of the promotion gate", async () => {
    const { user } = renderApp("/models/iris-classifier/policy", { as: "editor" });
    expect(await screen.findByText("Guardrail metrics")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Log loss" })).toBeChecked();
    // The primary metric can't also be a guardrail.
    expect(screen.queryByRole("checkbox", { name: "Accuracy" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "F1 (macro)" }));
    await user.click(screen.getByRole("checkbox", { name: "ROC AUC" }));
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    await waitFor(() =>
      expect(getDb().model("iris-classifier")!.policy.guardrail_metrics).toEqual([
        "f1_macro",
        "log_loss",
      ]),
    );
    expect(getDb().events.at(-1)!.message).toBe("Changed: guardrail_metrics.");
  });

  it("hides guardrail settings when the API has none", async () => {
    const m = getDb().model("iris-classifier")!;
    delete m.policy.guardrail_metrics;
    delete m.policy.guardrail_tolerance;
    renderApp("/models/iris-classifier/policy", { as: "editor" });
    await screen.findByText("Monitoring schedule");
    expect(screen.queryByText("Guardrail metrics")).not.toBeInTheDocument();
    expect(
      screen.getByText("A candidate must beat the champion by this margin"),
    ).toBeInTheDocument();
  });

  it("makes the policy read-only for viewers", async () => {
    renderApp("/models/iris-classifier/policy", { as: "viewer" });
    expect(await screen.findByText(/read-only access/)).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Retrain on drift" })).toBeDisabled();
  });

  it("shows a not-found state for unknown models with a way back", async () => {
    renderApp("/models/nope");
    expect(await screen.findByText(/Model 'nope' not found/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to models/ })).toHaveAttribute("href", "/models");
  });

  it("leads from an unknown version back to the versions", async () => {
    renderApp("/models/iris-classifier/versions/99");
    expect(await screen.findByRole("link", { name: /Back to versions/ })).toHaveAttribute(
      "href",
      "/models/iris-classifier/versions",
    );
  });

  it("leads from an unknown tab back to the model", async () => {
    renderApp("/models/iris-classifier/bogus");
    expect(await screen.findByText("Page not found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to model/ })).toHaveAttribute(
      "href",
      "/models/iris-classifier",
    );
  });
});

describe("Versions", () => {
  it("renders version detail with metrics, confusion matrix and lineage", async () => {
    renderApp("/models/iris-classifier/versions/4");
    await findHeading("Version 4");
    expect(screen.getByRole("table", { name: /Confusion matrix/ })).toBeInTheDocument();
    expect(screen.getByText("Feature importance")).toBeInTheDocument();
    expect(screen.getByText("Training data")).toBeInTheDocument();
    expect(await screen.findByText("Lineage")).toBeInTheDocument();
    // The gate's verdict comes from the retrain job; the auto-promotion adds no separate reason.
    expect(await screen.findByText("Promotion gate · Beat the champion")).toBeInTheDocument();
    expect(screen.getByText(/beats champion 0.887/)).toBeInTheDocument();
    expect(screen.getByText("re-scored on this candidate's hold-out")).toBeInTheDocument();
    expect(screen.getByText(/after passing the gate\./)).toBeInTheDocument();
    expect(screen.queryByText(/Reason given/)).not.toBeInTheDocument();
    expect(await screen.findByText("Promotion trail")).toBeInTheDocument();
  });

  it("shows a failed guardrail on a rejected version", async () => {
    renderApp("/models/iris-classifier/versions/5");
    await findHeading("Version 5");
    expect(await screen.findByText("Promotion gate · Failed a guardrail")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Guardrail checks" });
    const logLoss = within(table).getByRole("row", { name: /Log loss/ });
    expect(within(logLoss).getByText("Failed")).toBeInTheDocument();
    expect(within(logLoss).getByText("≤ 0.050 higher")).toBeInTheDocument();
    expect(within(table).getByRole("row", { name: /ROC AUC/ })).toHaveTextContent("Passed");
    expect(screen.getAllByText("Rejected").length).toBeGreaterThanOrEqual(2); // badge + outcome
  });

  it("keeps the gate's decision apart from a manual promotion reason", async () => {
    renderApp("/models/breast-cancer-screening/versions/2");
    await findHeading("Version 2");
    expect(await screen.findByText(/^Promotion gate · /)).toBeInTheDocument();
    expect(screen.getByText("Reason given:")).toBeInTheDocument();
    expect(
      screen.getByText("Higher recall on malignant cases in validation review."),
    ).toBeInTheDocument();
  });

  it("compares versions with deltas and parameter diffs", async () => {
    const { user } = renderApp("/models/iris-classifier/compare?versions=3,5");
    await findHeading("Compare versions");
    expect(await screen.findByText("Metrics")).toBeInTheDocument();
    expect(
      screen.getAllByText("(worse)").length + screen.getAllByText("(better)").length,
    ).toBeGreaterThan(0);
    expect(screen.getAllByText("Differs:").length).toBeGreaterThan(0);
    await user.click(screen.getByRole("checkbox", { name: "Compare v4" }));
    await waitFor(() => expect(screen.getAllByText(/^v4$/).length).toBeGreaterThan(0));
  });

  it("starts with the champion and the newest other version, and asks for two", async () => {
    const { user } = renderApp("/models/iris-classifier/compare");
    expect(await screen.findByText("Metrics")).toBeInTheDocument();
    const checked = screen.getAllByRole("checkbox", { checked: true });
    expect(checked).toHaveLength(2);
    expect(document.title).toBe("Compare · iris-classifier · Models · Driftwise");
    await user.click(checked[0]!);
    expect(await screen.findByText("Select at least two versions")).toBeInTheDocument();
  });
});
