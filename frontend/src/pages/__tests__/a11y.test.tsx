import { screen } from "@testing-library/react";
import { describe, it } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

/** axe-core audits of key pages (WCAG 2.x A/AA rules that jsdom can evaluate). */
describe("accessibility", () => {
  it("login", async () => {
    renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await screen.findByText("Demo workspace");
    await expectNoA11yViolations();
  });

  it("overview", async () => {
    renderApp("/");
    await findHeading("Overview");
    await screen.findByText("Iris Species Classifier");
    await expectNoA11yViolations();
  });

  it("models list and model detail tabs", async () => {
    const { unmount } = renderApp("/models");
    await screen.findByText("Iris Species Classifier", undefined, { timeout: 8000 });
    await expectNoA11yViolations();
    unmount();
    for (const tab of ["", "/versions", "/monitoring", "/predictions", "/policy"]) {
      const r = renderApp(`/models/iris-classifier${tab}`);
      await findHeading("Iris Species Classifier");
      await new Promise((res) => setTimeout(res, 300));
      await expectNoA11yViolations();
      r.unmount();
    }
  });

  it("playground", async () => {
    renderApp("/playground?model=iris-classifier");
    await findHeading("Playground");
    await screen.findByRole("spinbutton", { name: /petal_length/ });
    await expectNoA11yViolations();
  });

  it("job detail and drift report", async () => {
    const job = getDb().jobs.find((j) => j.type === "retrain_pipeline")!;
    const r1 = renderApp(`/jobs/${job.id}`);
    await findHeading(/Retrain pipeline/);
    await expectNoA11yViolations();
    r1.unmount();
    const report = getDb().reports.at(-1)!;
    renderApp(`/monitoring/reports/${report.id}`);
    await findHeading(/Drift report/);
    await expectNoA11yViolations();
  });

  it("settings pages", async () => {
    for (const p of ["profile", "appearance", "api-keys", "users", "system"]) {
      const r = renderApp(`/settings/${p}`);
      await screen.findByRole("navigation", { name: "Settings" }, { timeout: 8000 });
      await new Promise((res) => setTimeout(res, 200));
      await expectNoA11yViolations();
      r.unmount();
    }
  });

  it("datasets, experiments, jobs, monitoring and activity lists", async () => {
    for (const [path, heading] of [
      ["/datasets", "Datasets"],
      ["/experiments", "Experiments"],
      ["/jobs", "Jobs"],
      ["/monitoring", "Monitoring"],
      ["/activity", "Activity"],
    ] as const) {
      const r = renderApp(path);
      await findHeading(heading);
      await new Promise((res) => setTimeout(res, 300));
      await expectNoA11yViolations();
      r.unmount();
    }
  });
});
