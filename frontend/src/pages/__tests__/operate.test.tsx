import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { FeatureDrift } from "@/lib/api/types";
import { getDb } from "@/mocks/db";
import { FeatureDriftCard } from "@/pages/monitoring/report-detail";
import { findHeading, renderApp, renderWithProviders } from "@/test/utils";

describe("Jobs", () => {
  it("lists jobs with live status and filters by status", async () => {
    const { user } = renderApp("/jobs");
    await findHeading("Jobs");
    expect(await screen.findAllByText("Drift check")).not.toHaveLength(0);
    await user.click(screen.getByRole("radio", { name: "failed" }));
    await waitFor(() => expect(screen.getAllByRole("row")).toHaveLength(2));
    expect(screen.getByText("Failed")).toBeInTheDocument();
  });

  it("launches a simulate-traffic job from the dialog", async () => {
    const { user } = renderApp("/jobs?launch=simulate_traffic", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("radio", { name: /Simulate traffic/ })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    await within(dialog).findByText("Drifted features");
    const before = getDb().jobs.length;
    await user.click(within(dialog).getByRole("button", { name: /Launch simulate traffic/ }));
    await waitFor(() => expect(getDb().jobs.length).toBe(before + 1));
    const job = getDb().jobs.at(-1)!;
    expect(job.type).toBe("simulate_traffic");
    expect((job.params as { drift_features: string[] }).drift_features).toHaveLength(2);
  });

  it("switches job types and submits a training job with hyper-parameters", async () => {
    const { user } = renderApp("/jobs?launch=train", { as: "admin" });
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Trees")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("radio", { name: /^Drift check/ }));
    expect(await within(dialog).findByLabelText("Minimum samples")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("radio", { name: /^Train/ }));
    await user.click(within(dialog).getByRole("button", { name: /Launch train/ }));
    await waitFor(() => expect(getDb().jobs.at(-1)!.type).toBe("train"));
  });

  it("shows job detail with decision, logs and parameters", async () => {
    const retrain = getDb().jobs.find((j) => j.type === "retrain_pipeline")!;
    renderApp(`/jobs/${retrain.id}`);
    await findHeading(/Retrain pipeline/);
    expect(await screen.findByText(/Promotion gate · Beat the champion/)).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Guardrail checks" })).toBeInTheDocument();
    const log = screen.getByRole("log");
    expect(within(log).getByText(/dataset drift: true/)).toBeInTheDocument();
    expect(screen.getByText("Parameters")).toBeInTheDocument();
  });

  it("streams a running job and cancels it", async () => {
    const running = getDb().jobs.find((j) => j.status === "running")!;
    const { user } = renderApp(`/jobs/${running.id}`, { as: "editor" });
    await findHeading(/Train/);
    expect(await screen.findByText("Streaming")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Cancel job/ }));
    expect(await screen.findByText("Cancellation requested")).toBeInTheDocument();
    expect(getDb().jobs.find((j) => j.id === running.id)!.cancel_requested).toBe(true);
  });

  it("shows failures with the error message", async () => {
    const failed = getDb().jobs.find((j) => j.status === "failed")!;
    renderApp(`/jobs/${failed.id}`);
    expect(await screen.findByText("Job failed")).toBeInTheDocument();
    expect(screen.getAllByText(/failed to converge/).length).toBeGreaterThan(0);
  });
});

describe("Monitoring", () => {
  it("renders the fleet table and per-model chart", async () => {
    renderApp("/monitoring");
    await findHeading("Monitoring");
    expect(await screen.findByText("Fleet")).toBeInTheDocument();
    const table = await screen.findByRole("table", { name: /Monitoring summary/ });
    expect(await within(table).findByText("Wine Cultivar Classifier")).toBeInTheDocument();
    expect(within(table).getByText("Warning")).toBeInTheDocument();
    // The schedule comes from the policies (every story model checks every 6 hours).
    expect(await screen.findByText("Scheduled checks every 6h")).toBeInTheDocument();
  });

  it("shows an em dash, not 0 / 0, for a model that was never checked", async () => {
    const db = getDb();
    db.createModel({ name: "fresh-model", display_name: "Fresh Model", dataset: "iris" }, "t");
    renderApp("/monitoring");
    const table = await screen.findByRole("table", { name: /Monitoring summary/ });
    const row = (await within(table).findByText("Fresh Model")).closest("tr")!;
    const cells = within(row).getAllByRole("cell");
    expect(cells[3]).toHaveTextContent("—");
    expect(row).not.toHaveTextContent("0 / 0");
  });

  it("renders a drift report with per-feature cards and prediction drift", async () => {
    const report = getDb().reports.find((r) => r.model === "iris-classifier" && r.datasetDrift)!;
    const { user } = renderApp(`/monitoring/reports/${report.id}`);
    await findHeading(`Drift report #${report.id}`);
    expect(screen.getByText("Dataset drift")).toBeInTheDocument();
    expect(screen.getAllByText("petal_length").length).toBeGreaterThan(0);
    expect(screen.getByText("Prediction drift")).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: /Drifted/ }));
    expect(screen.queryByText("sepal_width")).not.toBeInTheDocument();
  });

  it("renders categorical (prediction) drift from class proportions without class names", () => {
    // The real backend sends class → proportion stats and histogram labels for the prediction;
    // the card must not assume numeric stats (it used to crash before the model had loaded).
    const f: FeatureDrift = {
      feature: "prediction",
      ks_statistic: 0.07,
      p_value: 0.38,
      psi: 0.024,
      js_distance: 0.066,
      drifted: false,
      reference_stats: { setosa: 0.33, versicolor: 0.33, virginica: 0.34 },
      current_stats: { setosa: 0.32, versicolor: 0.28, virginica: 0.4 },
      histogram: {
        bin_edges: [-0.5, 0.5, 1.5, 2.5],
        labels: ["setosa", "versicolor", "virginica"],
        reference: [0.33, 0.33, 0.34],
        current: [0.32, 0.28, 0.4],
      },
    };
    renderWithProviders(
      <FeatureDriftCard
        f={f}
        thresholds={{ ks_pvalue: 0.01, psi: 0.25, psi_min_for_ks: 0.1, drift_share: 0.5 }}
      />,
    );
    expect(screen.getByText("prediction")).toBeInTheDocument();
    expect(screen.queryByText("Statistic")).not.toBeInTheDocument();
  });
});

describe("Playground", () => {
  it("predicts from the schema-driven form and records feedback", async () => {
    const { user } = renderApp("/playground?model=iris-classifier", { as: "editor" });
    await findHeading("Playground");
    const input = await screen.findByRole("spinbutton", { name: /petal_length/ });
    await user.clear(input);
    await user.type(input, "1.4");
    const width = screen.getByRole("spinbutton", { name: /petal_width/ });
    await user.clear(width);
    await user.type(width, "0.2");
    await user.click(screen.getByRole("button", { name: /Predict/ }));
    const probs = await screen.findByRole("list", { name: "Class probabilities" });
    expect(within(probs).getByText("setosa")).toBeInTheDocument();
    expect(await screen.findAllByText("setosa")).not.toHaveLength(0);
    await user.click(screen.getByRole("button", { name: /Correct/ }));
    expect(await screen.findByText(/feedback recorded/)).toBeInTheDocument();
    expect(getDb().model("iris-classifier")!.live[0]!.label).toBe("setosa");
  });

  it("shows code snippets with the current inputs", async () => {
    const { user } = renderApp("/playground?model=wine-cultivar-classifier");
    await findHeading("Playground");
    expect(await screen.findByText(/X-API-Key: \$DRIFTWISE_API_KEY/)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Python" }));
    expect(await screen.findByText(/import os, requests/)).toBeInTheDocument();
  });

  it("explains a refused model artifact (untrusted_model) in a toast", async () => {
    localStorage.setItem(
      "driftwise.mock.fail",
      JSON.stringify({ "POST /models/iris-classifier/predict": "untrusted_model" }),
    );
    const { user } = renderApp("/playground?model=iris-classifier", { as: "editor" });
    await findHeading("Playground");
    await screen.findByRole("spinbutton", { name: /petal_length/ });
    await user.click(screen.getByRole("button", { name: /Predict/ }));
    expect(await screen.findByText("Prediction failed")).toBeInTheDocument();
    expect(screen.getByText(/didn't pass Driftwise's integrity checks/)).toBeInTheDocument();
  });

  it("explains why viewers cannot predict", async () => {
    renderApp("/playground", { as: "viewer" });
    await findHeading("Playground");
    const btn = await screen.findByRole("button", { name: /Predict/ });
    expect(btn).toHaveAttribute("aria-disabled", "true");
    // Said inline too, not only in a hover tooltip.
    expect(btn).toHaveAccessibleDescription(/sending predictions needs the Editor role/);
  });

  it("offers a way back from a job that doesn't exist", async () => {
    renderApp("/jobs/99999");
    expect(await screen.findByText("Not found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /All jobs/ })).toHaveAttribute("href", "/jobs");
    expect(screen.queryByRole("button", { name: /Try again/ })).not.toBeInTheDocument();
  });
});
