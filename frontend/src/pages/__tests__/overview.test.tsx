import { screen, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import type { Policy } from "@/lib/api/types";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { findHeading, renderApp } from "@/test/utils";

describe("Overview", () => {
  it("renders KPIs, the closed loop and model health", async () => {
    renderApp("/");
    expect(await findHeading("Overview")).toBeInTheDocument();
    expect(await screen.findByText("Predictions · 24h")).toBeInTheDocument();
    expect(screen.getByText("Live accuracy · 7d")).toBeInTheDocument();
    expect(await screen.findByText("Closed loop")).toBeInTheDocument();
    const health = screen.getByRole("heading", { name: "Model health" }).closest("section")!;
    expect(await within(health).findByText("Iris Species Classifier")).toBeInTheDocument();
    expect(within(health).getByText("Breast Cancer Screening")).toBeInTheDocument();
    expect(within(health).getByText("Wine Cultivar Classifier")).toBeInTheDocument();
    expect(screen.getByText("Recent activity")).toBeInTheDocument();
  });

  it("derives the autopilot badge and check schedule from the policies", async () => {
    renderApp("/");
    const loop = (await screen.findByText("Closed loop")).closest("div.overflow-hidden")!;
    // Seeded story: iris retrains and promotes, breast cancer retrains but needs review, wine
    // doesn't retrain automatically — so autopilot is partial, never a blanket "on".
    expect(
      await within(loop as HTMLElement).findByText("Autopilot · 2 of 3 models"),
    ).toBeInTheDocument();
    expect(within(loop as HTMLElement).getByText("3 models · every 6h")).toBeInTheDocument();
    expect(screen.queryByText("Autopilot on")).not.toBeInTheDocument();
  });

  it("says autopilot is off and checks are paused when every policy is disabled", async () => {
    server.use(
      http.get("*/api/v1/models/:name/policy", ({ params }) =>
        HttpResponse.json<Partial<Policy>>({
          model_name: String(params.name),
          enabled: false,
          drift_check_interval_minutes: 60,
          auto_retrain: true,
          auto_promote: true,
        }),
      ),
    );
    renderApp("/");
    expect(await screen.findByText("Autopilot off")).toBeInTheDocument();
    expect(screen.getByText("3 models · paused")).toBeInTheDocument();
  });

  it("only shows drift chips for models that have been checked", async () => {
    server.use(
      http.get("*/api/v1/overview", () => {
        const data = getDb().overview();
        data.models[2] = { ...data.models[2]!, last_drift_check_at: null, drift_status: "unknown" };
        return HttpResponse.json(data);
      }),
    );
    renderApp("/");
    const chips = await screen.findByRole("list", { name: "Drift status by model" });
    expect(
      within(chips)
        .getAllByRole("link")
        .map((l) => l.textContent),
    ).toEqual(["Iris", "Breast"]);
  });

  it("hides write actions from viewers behind an explanation", async () => {
    renderApp("/", { as: "viewer" });
    await findHeading("Overview");
    const launch = await screen.findByText("Launch job");
    expect(launch.closest("[data-permission-denied]")).not.toBeNull();
  });
});
