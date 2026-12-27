import { screen, waitFor, within } from "@testing-library/react";
import { http } from "msw";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { mockErrorResponse } from "@/mocks/errors";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

describe("Why this prediction?", () => {
  it("explains the row that was scored in the playground", async () => {
    const { user } = renderApp("/playground?model=iris-classifier", { as: "editor" });
    const before = getDb().model("iris-classifier")!.live.length;
    const length = await screen.findByRole("spinbutton", { name: /petal_length/ });
    await user.clear(length);
    await user.type(length, "1.4");
    await user.click(screen.getByRole("button", { name: "Predict" }));
    const why = await screen.findByRole("button", { name: "Why this prediction?" });
    // Editing the form afterwards does not change what is explained.
    await user.clear(length);
    await user.type(length, "6");
    await user.click(why);
    const list = await screen.findByRole("list", { name: "Effect of each input" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows).toHaveLength(4);
    expect(within(list).getByText("petal_length = 1.4")).toBeInTheDocument();
    expect(rows[0]).toHaveTextContent(/[+−]\d+\.\d pp/);
    expect(getDb().model("iris-classifier")!.live.length).toBe(before + 1);
    await expectNoA11yViolations();
  });

  it("explains a logged prediction and sums up small effects", async () => {
    const { user } = renderApp("/models/breast-cancer-screening/predictions", { as: "editor" });
    await user.click((await screen.findAllByRole("button", { name: /^Details of/ }))[0]!);
    const dialog = await screen.findByRole("dialog");
    const list = await within(dialog).findByRole("list", { name: "Effect of each input" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(9);
    const more = within(dialog).getByRole("button", { name: /Show all \d+ inputs/ });
    await expectNoA11yViolations();
    await user.click(more);
    expect(within(list).getAllByRole("listitem").length).toBeGreaterThan(9);
  });

  it("shows viewers the inputs only", async () => {
    const { user } = renderApp("/models/iris-classifier/predictions", { as: "viewer" });
    await user.click((await screen.findAllByRole("button", { name: /^Details of/ }))[0]!);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/needs the Editor role/)).toBeInTheDocument();
    expect(within(dialog).getByText("petal_length")).toBeInTheDocument();
  });

  it("shows an error with a way to try again", async () => {
    server.use(
      http.post("*/api/v1/models/:name/explain", () => mockErrorResponse("internal_error"), {
        once: true,
      }),
    );
    const { user } = renderApp("/models/iris-classifier/predictions", { as: "editor" });
    await user.click((await screen.findAllByRole("button", { name: /^Details of/ }))[0]!);
    await user.click(await screen.findByRole("button", { name: /try again|retry/i }));
    expect(await screen.findByRole("list", { name: "Effect of each input" })).toBeInTheDocument();
  });

  it("is gone when switched off", async () => {
    getDb().features.find((f) => f.key === "explanations")!.enabled = false;
    const { user } = renderApp("/playground?model=iris-classifier", { as: "editor" });
    await findHeading("Playground");
    await screen.findByRole("spinbutton", { name: /petal_length/ });
    await user.click(screen.getByRole("button", { name: "Predict" }));
    await screen.findByRole("list", { name: "Class probabilities" });
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Why this prediction?" }),
      ).not.toBeInTheDocument(),
    );
  });
});
