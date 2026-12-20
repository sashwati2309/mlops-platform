import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { findHeading, renderApp } from "@/test/utils";

describe("Experiments", () => {
  it("lists experiments and runs, filters by experiment", async () => {
    const { user } = renderApp("/experiments");
    await findHeading("Experiments");
    expect(await screen.findByText("rf-sweep-d6-n200")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /driftwise\/wine-cultivar-classifier/ }));
    await waitFor(() => expect(screen.queryByText("rf-sweep-d6-n200")).not.toBeInTheDocument());
    expect(screen.getByText("wine-cultivar-classifier-v2")).toBeInTheDocument();
  });

  it("shows run detail with history, params and artifacts", async () => {
    const run = getDb().runs.find((r) => r.run_name === "iris-classifier-v4")!;
    renderApp(`/runs/${run.run_id}`);
    await findHeading("iris-classifier-v4");
    expect(screen.getByText("Metric history")).toBeInTheDocument();
    expect(screen.getByText("model/MLmodel")).toBeInTheDocument();
    expect(screen.getByText(/Registered as iris-classifier v4/)).toBeInTheDocument();
  });
});

describe("Datasets", () => {
  it("lists datasets and validates an upload against the schema", async () => {
    const { user } = renderApp("/datasets?upload=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog", undefined, { timeout: 8000 });
    const bad = new File(["sepal_length,sepal_width\n1,2\n"], "partial.csv", { type: "text/csv" });
    await user.upload(within(dialog).getByLabelText("CSV file"), bad);
    expect(await within(dialog).findByText(/partial.csv/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("combobox", { name: "Model" }));
    await user.click(await screen.findByRole("option", { name: "Iris Species Classifier" }));
    expect(await within(dialog).findByText(/2 required columns missing/)).toBeInTheDocument();
    expect(within(dialog).getByRole("button", { name: "Upload" })).toBeDisabled();

    const good = new File(
      ["sepal_length,sepal_width,petal_length,petal_width,species\n5.1,3.5,1.4,0.2,setosa\n"],
      "good.csv",
      { type: "text/csv" },
    );
    await user.upload(within(dialog).getByLabelText("CSV file"), good);
    expect(await within(dialog).findByText(/All 4 feature columns found/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Upload" }));
    // The name defaults to the first file's name and is kept when the file is replaced.
    await findHeading("partial");
    expect(getDb().datasets.at(-1)!.n_rows).toBe(1);
  });

  it("shows a dataset profile and sets it as reference", async () => {
    const ds = getDb().datasets.find((d) => d.kind === "training")!;
    const { user } = renderApp(`/datasets/${ds.id}`, { as: "editor" });
    await findHeading(ds.name);
    expect(screen.getByText("Feature profile")).toBeInTheDocument();
    expect(screen.getByText("Target distribution")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Set as reference/ }));
    const dialog = await screen.findByRole("alertdialog");
    await user.click(within(dialog).getByRole("button", { name: "Set as reference" }));
    await waitFor(() => expect(getDb().model("iris-classifier")!.referenceDatasetId).toBe(ds.id));
  });
});

describe("Activity", () => {
  it("groups events by day and filters by severity and type", async () => {
    const { user } = renderApp("/activity");
    await findHeading("Activity");
    expect(await screen.findByText("Today")).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "error" }));
    expect(await screen.findByText("Training job failed")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText("Data drift detected")).not.toBeInTheDocument());
  });
});
