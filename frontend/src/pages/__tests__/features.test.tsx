import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const off = (key: string) => {
  getDb().features.find((f) => f.key === key)!.enabled = false;
};

describe("Feature switches", () => {
  it("lets an admin switch a part off: the menu entry goes and the change is logged", async () => {
    const { user } = renderApp("/settings/features", { as: "admin" });
    const nav = await screen.findByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "Playground" })).toBeInTheDocument();
    const toggle = await screen.findByRole("switch", { name: "Playground" });
    expect(toggle).toBeChecked();
    await expectNoA11yViolations();
    await user.click(toggle);
    expect(await screen.findByText("Playground switched off")).toBeInTheDocument();
    await waitFor(() =>
      expect(within(nav).queryByRole("link", { name: "Playground" })).not.toBeInTheDocument(),
    );
    expect(getDb().events.at(-1)).toMatchObject({
      type: "feature.changed",
      payload: { feature: "playground", enabled: false },
    });
  });

  it("replaces the pages of a part that is off", async () => {
    off("experiments");
    renderApp("/experiments", { as: "viewer" });
    expect(await findHeading("Experiments page is switched off")).toBeInTheDocument();
    expect(screen.getByText(/Ask an admin/)).toBeInTheDocument();
  });

  it("hides buttons that lead to a part that is off", async () => {
    off("playground");
    renderApp("/");
    await findHeading("Overview");
    await waitFor(() =>
      expect(screen.queryByRole("link", { name: "Playground" })).not.toBeInTheDocument(),
    );
  });

  it("shows but does not change a part that the server fixes", async () => {
    getDb().features.find((f) => f.key === "playground")!.locked = true;
    renderApp("/settings/features", { as: "admin" });
    expect(await screen.findByRole("switch", { name: "Playground" })).toBeDisabled();
    expect(screen.getByText("Fixed by the server")).toBeInTheDocument();
  });

  it("is for admins only", async () => {
    renderApp("/settings/features", { as: "editor" });
    expect(await screen.findByText("Only admins can switch features.")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Features" })).not.toBeInTheDocument();
  });

  it("keeps the pages working when the list of features can't be read", async () => {
    server.use(http.get("*/api/v1/system/features", () => HttpResponse.json({}, { status: 500 })));
    renderApp("/playground");
    expect(await findHeading("Playground")).toBeInTheDocument();
  });
});
