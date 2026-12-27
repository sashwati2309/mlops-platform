import { screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const row = (label: string) => screen.getByText(label, { selector: "dt" }).nextSibling;

describe("Model card", () => {
  beforeEach(() => {
    URL.createObjectURL = vi.fn(() => "blob:card");
    URL.revokeObjectURL = vi.fn();
  });

  it("opens from the version page and shows the recorded facts", async () => {
    const { user } = renderApp("/models/iris-classifier/versions/4", { as: "viewer" });
    await user.click(await screen.findByRole("link", { name: "Model card" }));
    expect(await findHeading(/Iris Species Classifier · version 4/)).toBeInTheDocument();
    expect(screen.getByText(/Tells the grading line/)).toBeInTheDocument();
    expect(row("Gate decision")).toHaveTextContent(/^Passed: Candidate accuracy/);
    expect(row("Approved")).toHaveTextContent(/Automatically by the gate, in a job of Autopilot/);
    expect(screen.getByRole("columnheader", { name: /Champion then \(v3\)/ })).toBeInTheDocument();
    await expectNoA11yViolations();
  });

  it("says when something was not recorded", async () => {
    getDb().jobs = [];
    renderApp("/models/wine-cultivar-classifier/versions/1/card");
    await findHeading(/version 1/);
    expect(row("Gate decision")).toHaveTextContent("not recorded");
    expect(screen.getByText(/Comparison with the champion at that time/)).toHaveTextContent(
      "not recorded",
    );
  });

  it("lets an editor change the texts, not a viewer", async () => {
    const first = renderApp("/models/iris-classifier/versions/4/card", { as: "viewer" });
    expect(await screen.findByRole("button", { name: "Edit texts" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    first.unmount();
    const { user } = renderApp("/models/iris-classifier/versions/4/card", { as: "editor" });
    await user.click(await screen.findByRole("button", { name: "Edit texts" }));
    const field = screen.getByRole("textbox", { name: "Known limits" });
    await user.clear(field);
    await user.type(field, "Not tested in the rain.");
    await expectNoA11yViolations();
    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(await screen.findByText("Not tested in the rain.")).toBeInTheDocument();
    expect(getDb().events.at(-1)).toMatchObject({
      type: "model.card_updated",
      payload: { fields: ["limitations"] },
    });
  });

  it("downloads Markdown with the session's token", async () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const { user } = renderApp("/models/iris-classifier/versions/4/card");
    await user.click(await screen.findByRole("button", { name: "Markdown" }));
    await waitFor(() => expect(click).toHaveBeenCalled());
    expect((click.mock.contexts[0] as HTMLAnchorElement).download).toBe(
      "iris-classifier-v4-card.md",
    );
    click.mockRestore();
  });

  it("is gone when switched off", async () => {
    getDb().features.find((f) => f.key === "model_cards")!.enabled = false;
    const { unmount } = renderApp("/models/iris-classifier/versions/4/card");
    expect(await findHeading("Model cards is switched off")).toBeInTheDocument();
    unmount();
    renderApp("/models/iris-classifier/versions/4");
    await findHeading("Version 4");
    await waitFor(() =>
      expect(screen.queryByRole("link", { name: "Model card" })).not.toBeInTheDocument(),
    );
  });
});
