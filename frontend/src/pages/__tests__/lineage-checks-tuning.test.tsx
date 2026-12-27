import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { buildLanes } from "@/lib/lineage";
import type { LineageGraph } from "@/lib/api/types";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const off = (key: string) => (getDb().features.find((f) => f.key === key)!.enabled = false);

/** Finish every job in the mock queue (the seeded running one too). */
function finishJobs() {
  const db = getDb();
  const t0 = Date.now();
  for (let i = 1; i <= 15; i++) db.tick(t0 + i * 10 * 60_000);
}

describe("buildLanes", () => {
  const graph: LineageGraph = {
    model_name: "m",
    version: null,
    truncated: false,
    generated_at: "2026-12-27T00:00:00Z",
    nodes: [
      ["dataset:1", "dataset"],
      ["feedback:2", "feedback"],
      ["job:5", "job"],
      ["run:abc", "run"],
      ["version:2", "version"],
      ["version:1", "version"],
      ["predictions:1", "predictions"],
      ["drift_report:9", "drift_report"],
    ].map(([id, kind]) => ({
      id: id!,
      kind: kind as LineageGraph["nodes"][number]["kind"],
      label: id!,
      timestamp: null,
      link: null,
      status: null,
      details: {},
    })),
    edges: [
      { source: "dataset:1", target: "job:5", kind: "trained" },
      { source: "feedback:2", target: "job:5", kind: "trained" },
      { source: "job:5", target: "run:abc", kind: "logged" },
      { source: "run:abc", target: "version:2", kind: "registered" },
      { source: "drift_report:9", target: "job:5", kind: "triggered" },
      { source: "dataset:1", target: "version:1", kind: "trained" },
      { source: "version:1", target: "predictions:1", kind: "served" },
      { source: "predictions:1", target: "drift_report:9", kind: "checked" },
    ],
  };

  it("makes one lane per version, newest first, with every step", () => {
    const [v2, v1] = buildLanes(graph);
    expect(v2!.version.id).toBe("version:2");
    expect(v2!.data.map((n) => n.id)).toEqual(["dataset:1", "feedback:2"]);
    expect([v2!.job?.id, v2!.run?.id, v2!.triggeredBy?.id]).toEqual([
      "job:5",
      "run:abc",
      "drift_report:9",
    ]);
    expect(v2!.predictions).toBeNull();
    // A version without job or run is trained straight from its data.
    expect(v1!.data.map((n) => n.id)).toEqual(["dataset:1"]);
    expect([v1!.job, v1!.run]).toEqual([null, null]);
    expect(v1!.reports.map((n) => n.id)).toEqual(["drift_report:9"]);
  });
});

describe("Lineage", () => {
  it("traces a version on its page, as boxes and as a list", async () => {
    const { user } = renderApp("/models/iris-classifier/versions/4");
    await findHeading("Version 4");
    const card = (await screen.findByText("Lineage")).closest(".rounded-xl") as HTMLElement;
    const list = await within(card).findByRole("region", { name: "Lineage of v4" });
    expect(within(list).getByRole("link", { name: "iris-reference" })).toHaveAttribute(
      "href",
      expect.stringMatching(/^\/datasets\/\d+$/),
    );
    expect(
      within(list).getByRole("link", { name: /^Retrain pipeline job #\d+$/ }),
    ).toBeInTheDocument();
    expect(within(list).getByRole("link", { name: /^Drift report #\d+$/ })).toBeInTheDocument();
    expect(within(list).getByText("Labelled predictions")).toBeInTheDocument();
    expect(within(list).getAllByText(/predictions$/).length).toBeGreaterThan(0);
    await user.click(within(card).getByRole("radio", { name: "List" }));
    expect(within(card).getByRole("radio", { name: "List" })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    await expectNoA11yViolations(card);
  });

  it("adds a lineage layer to the system map", async () => {
    const { user, router } = renderApp("/map?model=iris-classifier");
    await findHeading("System map");
    const layer = await screen.findByRole("switch", { name: "Lineage layer" });
    await user.click(layer);
    expect(router.state.location.search).toContain("layer=lineage");
    const heading = await screen.findByRole("heading", { level: 2, name: /^Lineage of / });
    const section = heading.closest("section")!;
    expect(
      await within(section).findAllByRole("region", { name: /^Lineage of v\d+$/ }),
    ).not.toHaveLength(0);
    await expectNoA11yViolations(section);
  });

  it("asks for a model on the map of the whole fleet", async () => {
    renderApp("/map?layer=lineage");
    expect(await screen.findByText(/Choose a model above to trace/)).toBeInTheDocument();
  });

  it("is gone when switched off", async () => {
    off("lineage");
    const page = renderApp("/models/iris-classifier/versions/4");
    await findHeading("Version 4");
    expect(screen.getByText("Training data")).toBeInTheDocument();
    expect(screen.queryByText("Lineage")).not.toBeInTheDocument();
    page.unmount();
    renderApp("/map?model=iris-classifier&layer=lineage");
    await findHeading("System map");
    expect(screen.queryByRole("switch", { name: "Lineage layer" })).not.toBeInTheDocument();
  });
});

describe("Data checks", () => {
  const retrain = () =>
    getDb().jobs.find((j) => j.model_name === "iris-classifier" && j.type === "retrain_pipeline")!;

  it("shows the checks of a training job", async () => {
    renderApp(`/jobs/${retrain().id}`);
    const card = (await screen.findByText("Data checks")).closest(".rounded-xl") as HTMLElement;
    expect(within(card).getByText("Warnings")).toBeInTheDocument();
    const checks = within(card).getByRole("list", { name: "Checks" });
    expect(within(checks).getByText(/^Ranges/)).toBeInTheDocument();
    expect(within(checks).getAllByText(/lie outside/).length).toBeGreaterThan(0);
    expect(within(card).getByText(/lets training go on and warns/)).toBeInTheDocument();
    await expectNoA11yViolations(card);
  });

  it("shows a blocked training and its reason", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    m.policy.data_check_policy = "block";
    m.injected = { features: { petal_length: 1, petal_width: 1 }, at: Date.now() };
    const job = db.enqueue({
      type: "train",
      model: m,
      params: {},
      createdBy: "t",
      trigger: "manual",
    });
    finishJobs();
    renderApp(`/jobs/${job.id}`);
    expect(await screen.findByText("Blocked training")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Data checks failed and the policy blocks training/,
    );
  });

  it("checks a dataset from its page", async () => {
    const ds = getDb().datasets.find(
      (d) => d.model_name === "iris-classifier" && d.kind === "training",
    )!;
    const { user } = renderApp(`/datasets/${ds.id}`, { as: "editor" });
    await findHeading(ds.name);
    await user.click(await screen.findByRole("button", { name: "Check against the reference" }));
    const card = (await screen.findByText("Data checks")).closest(".rounded-xl") as HTMLElement;
    expect(within(card).getByText(/rows of this file/)).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Check again" })).toBeInTheDocument();
  });

  it("shows the reference's last check, and sets the policy", async () => {
    const ref = getDb().datasets.find(
      (d) => d.model_name === "iris-classifier" && d.kind === "reference",
    )!;
    const first = renderApp(`/datasets/${ref.id}`, { as: "viewer" });
    const card = (await screen.findByText("Data checks")).closest(".rounded-xl") as HTMLElement;
    expect(within(card).getByRole("link", { name: /^job #\d+$/ })).toBeInTheDocument();
    first.unmount();

    const { user } = renderApp("/models/iris-classifier/policy", { as: "editor" });
    const select = await screen.findByRole("combobox", { name: "Data checks before training" });
    expect(select).toHaveTextContent("Warn and train");
    await user.click(select);
    await user.click(await screen.findByRole("option", { name: "Block the training" }));
    await user.click(screen.getByRole("button", { name: /Save/ }));
    await waitFor(() =>
      expect(getDb().model("iris-classifier")!.policy.data_check_policy).toBe("block"),
    );
  });
});

describe("Try all algorithms", () => {
  beforeEach(() => {
    getDb().jobs = getDb().jobs.filter((j) => j.status !== "running");
  });

  it("launches a tune job from the dialog", async () => {
    const { user } = renderApp("/jobs?launch=tune", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("radio", { name: /Try all algorithms/ })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    await user.click(within(dialog).getByRole("checkbox", { name: "Gradient boosting" }));
    await user.click(within(dialog).getByRole("radio", { name: "Random" }));
    await user.click(within(dialog).getByRole("button", { name: "Launch try all algorithms" }));
    await waitFor(() => expect(getDb().jobs.at(-1)!.type).toBe("tune"));
    expect(getDb().jobs.at(-1)!.params).toMatchObject({
      algorithms: ["random_forest", "logistic_regression"],
      search: "random",
      max_trials: 4,
      time_budget_s: 300,
    });
  });

  it("shows the leaderboard of a finished tune job", async () => {
    const db = getDb();
    const job = db.enqueue({
      type: "tune",
      model: db.model("wine-cultivar-classifier")!,
      params: { max_trials: 2 },
      createdBy: "t",
      trigger: "manual",
    });
    finishJobs();
    renderApp(`/jobs/${job.id}`);
    const table = await screen.findByRole("table", { name: "Tuning trials" });
    expect(within(table).getAllByRole("row")).toHaveLength(1 + 6);
    expect(within(table).getByText("(best)")).toBeInTheDocument();
    expect(screen.getByText(/^Best:/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: `v${job.result!.version}` })).toBeInTheDocument();
    await expectNoA11yViolations(table.closest(".rounded-xl") as HTMLElement);
  });

  it("is not offered when switched off", async () => {
    off("tuning");
    renderApp("/jobs?launch=tune", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    await waitFor(() =>
      expect(within(dialog).getByRole("radio", { name: /^Train/ })).toHaveAttribute(
        "aria-checked",
        "true",
      ),
    );
    await waitFor(() =>
      expect(
        within(dialog).queryByRole("radio", { name: /Try all algorithms/ }),
      ).not.toBeInTheDocument(),
    );
  });
});
