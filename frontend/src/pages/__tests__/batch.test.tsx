import { screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const PAGE = "/models/iris-classifier/batch";
const HEADER = "note,sepal_length,sepal_width,petal_length,petal_width";
const csv = (...rows: string[]) =>
  new File([[HEADER, ...rows].join("\n")], "flowers.csv", { type: "text/csv" });

describe("Batch predictions", () => {
  let saved: Blob | undefined;
  beforeEach(() => {
    localStorage.setItem("driftwise.mock.jobSpeed", "50");
    URL.createObjectURL = vi.fn((blob: Blob) => ((saved = blob), "blob:x"));
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    getDb().jobs = getDb().jobs.filter((j) => j.status !== "running");
  });

  it("scores a file and downloads the result", async () => {
    const { user } = renderApp(PAGE, { as: "editor" });
    await findHeading("Batch predictions");
    expect(await screen.findByText("No batches yet")).toBeInTheDocument();
    const before = getDb().model("iris-classifier")!.live.length;
    await user.upload(
      await screen.findByLabelText("CSV file"),
      csv("=1+1,5.1,3.5,1.4,0.2", "-2,6.7,3,5.6,", "ok,6.7,3,5.6,2.2"),
    );
    expect(await screen.findByText("All 4 feature columns found")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Score file" }));
    const list = await screen.findByRole("list", { name: "Recent batches" });
    expect(within(list).getByRole("link", { name: "flowers.csv" })).toBeInTheDocument();
    const button = await within(list).findByRole(
      "button",
      { name: /^Download the result/ },
      { timeout: 6000 },
    );
    expect(within(list).getByText(/1 without a prediction/)).toBeInTheDocument();
    await expectNoA11yViolations();
    await user.click(button);
    await waitFor(() => expect(saved).toBeDefined());
    const lines = (await saved!.text()).split("\n");
    expect(lines[0]).toBe(
      `${HEADER},prediction,probability_setosa,probability_versicolor,probability_virginica,model_version,error`,
    );
    expect(lines[1]).toMatch(/^'=1\+1,5.1,3.5,1.4,0.2,setosa,/);
    expect(lines[2]).toBe("-2,6.7,3,5.6,,,,,,,petal_width is empty");
    expect(getDb().model("iris-classifier")!.live.length).toBe(before);
  }, 15_000);

  it("refuses a file without the model's inputs", async () => {
    const { user } = renderApp(PAGE, { as: "editor" });
    await user.upload(
      await screen.findByLabelText("CSV file"),
      new File(["a,b\n1,2"], "x.csv", { type: "text/csv" }),
    );
    expect(await screen.findByText("4 required columns missing")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Score file" })).toBeDisabled();
  });

  it("lets viewers look but not score or download", async () => {
    renderApp(PAGE, { as: "viewer" });
    expect(await screen.findByRole("button", { name: "Score file" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });

  it("is reachable from the playground, and gone when switched off", async () => {
    const first = renderApp("/playground?model=iris-classifier");
    expect(await screen.findByRole("link", { name: "Score a file" })).toHaveAttribute("href", PAGE);
    first.unmount();
    getDb().features.find((f) => f.key === "batch_scoring")!.enabled = false;
    renderApp(PAGE);
    expect(await findHeading("Batch predictions is switched off")).toBeInTheDocument();
  });
});
