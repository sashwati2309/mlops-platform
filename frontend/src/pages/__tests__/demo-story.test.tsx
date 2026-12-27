import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { isRecentStory } from "@/components/models/demo-story";
import type { DemoStory } from "@/lib/api/types";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const MODEL = "/models/iris-classifier";

describe("Simulate drift (demo story)", () => {
  beforeEach(() => {
    localStorage.setItem("driftwise.mock.jobSpeed", "50");
    getDb().jobs = getDb().jobs.filter((j) => j.status !== "running" && j.status !== "queued");
  });

  it("asks first, says it is simulated, then follows the four steps", async () => {
    const { user } = renderApp(MODEL, { as: "editor" });
    await findHeading("Iris Species Classifier");
    await user.click(await screen.findByRole("button", { name: "Simulate drift" }));

    const dialog = await screen.findByRole("alertdialog", { name: /Simulate drift on/ });
    expect(within(dialog).getByText("Simulated")).toBeInTheDocument();
    expect(within(dialog).getByText(/Nothing comes from real users/)).toBeInTheDocument();
    expect(within(dialog).getByText(/The retrain is real/)).toBeInTheDocument();
    await expectNoA11yViolations(dialog);
    await user.click(within(dialog).getByRole("radio", { name: "Extreme" }));
    await user.click(within(dialog).getByRole("button", { name: "Start simulation" }));

    const panel = await screen.findByRole("heading", { name: /Simulated drift/, level: 2 });
    const card = panel.closest("[aria-live]") as HTMLElement;
    expect(within(card).getByText(/600 made-up requests with drift 100 %/)).toBeInTheDocument();
    expect(within(card).getAllByRole("listitem")).toHaveLength(4);
    await waitFor(
      () => expect(within(card).getByText(/the story is complete/)).toBeInTheDocument(),
      { timeout: 15_000 },
    );
    expect(within(card).getByText(/Drift found/)).toBeInTheDocument();
    expect(within(card).getByRole("link", { name: "Open the drift report" })).toBeInTheDocument();
    expect(getDb().events.some((e) => e.type === "demo.started")).toBe(true);
    await expectNoA11yViolations(card);
  }, 25_000);

  it("refuses a second story within the cooldown", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    db.enqueue({
      type: "demo_story",
      model: m,
      params: { n: 600, drift: 0.7, drift_features: [], retrain: true },
      createdBy: "editor@driftwise.dev",
      trigger: "manual",
    });
    db.jobs.at(-1)!.status = "succeeded";
    const { user } = renderApp(MODEL, { as: "editor" });
    await user.click(await screen.findByRole("button", { name: "Simulate drift" }));
    await user.click(await screen.findByRole("button", { name: "Start simulation" }));
    expect(
      await screen.findByText(
        /A demo story ran for this model a moment ago. Try again in [45] min/,
      ),
    ).toBeInTheDocument();
  });

  it("is for editors only, and gone when switched off", async () => {
    const viewer = renderApp(MODEL, { as: "viewer" });
    expect(await screen.findByRole("button", { name: "Simulate drift" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    viewer.unmount();
    getDb().features.find((f) => f.key === "simulate_drift")!.enabled = false;
    renderApp(MODEL, { as: "editor" });
    await findHeading("Iris Species Classifier");
    await screen.findByRole("button", { name: "Run drift check" });
    expect(screen.queryByRole("button", { name: "Simulate drift" })).not.toBeInTheDocument();
  });

  it("starts from the system map, which narrows to the chosen model", async () => {
    const { user, router } = renderApp("/map", { as: "editor" });
    await findHeading("System map");
    await user.click(await screen.findByRole("button", { name: /Simulate drift/ }));
    await user.click(await screen.findByRole("menuitem", { name: "Iris Species Classifier" }));
    expect(router.state.location.search).toBe("?model=iris-classifier");
    const dialog = await screen.findByRole("alertdialog", { name: /Simulate drift on/ });
    await user.click(within(dialog).getByRole("button", { name: "Start simulation" }));
    expect(
      await screen.findByRole("heading", { name: /Simulated drift in progress/, level: 2 }),
    ).toBeInTheDocument();
  });

  it("marks the drift report of a story as simulated", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    const job = db.enqueue({
      type: "demo_story",
      model: m,
      params: { n: 600, drift: 0.7, drift_features: [], retrain: false },
      createdBy: "editor@driftwise.dev",
      trigger: "manual",
    });
    db.tick(Date.now() + 60_000, 1);
    db.tick(Date.now() + 120_000, 1);
    const reportId = db.jobs.find((j) => j.id === job.id)!.result!.report_id;
    renderApp(`/monitoring/reports/${reportId}`);
    expect(await screen.findByText("Simulated traffic.")).toBeInTheDocument();
  });

  it("shows a story while it runs and for half an hour after", () => {
    const story = { status: "finished", created_at: new Date().toISOString() } as DemoStory;
    expect(isRecentStory(story)).toBe(true);
    expect(isRecentStory(story, Date.now() + 31 * 60_000)).toBe(false);
    expect(isRecentStory({ ...story, status: "running" }, Date.now() + 99 * 60_000)).toBe(true);
    expect(isRecentStory(null)).toBe(false);
  });
});
