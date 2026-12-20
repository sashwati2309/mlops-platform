import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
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

  it("hides write actions from viewers behind an explanation", async () => {
    renderApp("/", { as: "viewer" });
    await findHeading("Overview");
    const launch = await screen.findByText("Launch job");
    expect(launch.closest("[data-permission-denied]")).not.toBeNull();
  });
});
