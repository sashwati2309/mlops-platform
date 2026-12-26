import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getDb, resetDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { findHeading, renderApp } from "@/test/utils";

describe("Experiments", () => {
  it("lists experiments and runs, filters by experiment", async () => {
    const { user } = renderApp("/experiments");
    await findHeading("Experiments");
    expect(await screen.findByText("rf-sweep-d6-n200")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^wine-cultivar-classifier/ }));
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
    const dialog = await screen.findByRole("dialog");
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

  it("checks file type, size and rows before uploading and shows the limits", async () => {
    renderApp("/datasets?upload=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    const input = within(dialog).getByLabelText("CSV file");
    // Matches the API's extension allow-list (services/datasets.py).
    expect(input).toHaveAttribute("accept", ".csv,.txt");
    expect(within(dialog).getByText(/up to 50 MB and 1,000,000 rows/)).toBeInTheDocument();

    fireEvent.change(input, { target: { files: [new File(["a,b\n1,2\n"], "sheet.xlsx")] } });
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "Only CSV files can be uploaded (.csv or .txt), not .xlsx",
    );

    const big = new File(["a,b\n1,2\n"], "big.csv");
    Object.defineProperty(big, "size", { value: 60 * 1024 * 1024 });
    fireEvent.change(input, { target: { files: [big] } });
    expect(
      await within(dialog).findByText(/This file is 60.0 MB; the server accepts up to 50 MB/),
    ).toBeInTheDocument();

    const rows = new File(["a,b\n" + "1,2\n".repeat(1_000_001)], "rows.csv");
    fireEvent.change(input, { target: { files: [rows] } });
    expect(
      await within(dialog).findByText(/1,000,001 rows; one upload holds at most 1,000,000/),
    ).toBeInTheDocument();

    fireEvent.change(input, { target: { files: [new File(["a,b\n1,2\n"], "ok.txt")] } });
    expect(await within(dialog).findByText("ok.txt")).toBeInTheDocument();
    expect(within(dialog).queryByRole("alert")).not.toBeInTheDocument();
    expect(within(dialog).getByLabelText("Name")).toHaveValue("ok");
  });

  it("uses the server's upload limit when /system/info reports one", async () => {
    server.use(
      http.get("*/api/v1/system/info", () =>
        HttpResponse.json({
          app_name: "Driftwise",
          version: "1.0.0",
          environment: "test",
          demo_mode: false,
          mlflow_ui_url: "",
          object_store_console_url: "",
          max_upload_mb: 5,
        }),
      ),
    );
    renderApp("/datasets?upload=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    expect(await within(dialog).findByText(/up to 5 MB/)).toBeInTheDocument();
  });

  it("explains upload errors from the API", async () => {
    localStorage.setItem(
      "driftwise.mock.fail",
      JSON.stringify({ "POST /datasets": "too_many_rows" }),
    );
    const { user } = renderApp("/datasets?upload=1", { as: "editor" });
    const dialog = await screen.findByRole("dialog");
    fireEvent.change(within(dialog).getByLabelText("CSV file"), {
      target: { files: [new File(["a,b\n1,2\n"], "rows.csv")] },
    });
    await within(dialog).findByText("rows.csv");
    await user.click(within(dialog).getByRole("button", { name: "Upload" }));
    expect(await screen.findByText("Upload failed")).toBeInTheDocument();
    expect(
      screen.getByText(/at most 1,000,000\). Split it into smaller files/),
    ).toBeInTheDocument();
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
    // Once it is the reference, the page says so (from the model, not the dataset's kind).
    expect(
      await screen.findByText(/Drift reference for Iris Species Classifier/),
    ).toBeInTheDocument();
  });

  it("lets admins delete an unused dataset after confirming", async () => {
    const db = getDb();
    const ds = db.uploadDataset({
      name: "scratch",
      model_name: null,
      kind: "upload",
      csv: "a,b\n1,2\n",
      createdBy: "t",
    });
    const { user, router } = renderApp(`/datasets/${ds.id}`, { as: "admin" });
    await findHeading("scratch");
    await user.click(screen.getByRole("button", { name: /Delete/ }));
    const dialog = await screen.findByRole("alertdialog");
    await user.click(within(dialog).getByRole("button", { name: "Delete dataset" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/datasets"));
    expect(db.datasets.some((d) => d.id === ds.id)).toBe(false);
    expect(await screen.findByText("Deleted scratch")).toBeInTheDocument();
  });

  it("explains that a dataset in use as a reference can't be deleted", async () => {
    const ref = getDb().model("wine-cultivar-classifier")!.referenceDatasetId!;
    const name = getDb().datasets.find((d) => d.id === ref)!.name;
    const { user } = renderApp(`/datasets/${ref}`, { as: "admin" });
    await findHeading(name);
    await user.click(screen.getByRole("button", { name: /Delete/ }));
    const dialog = await screen.findByRole("alertdialog");
    expect(within(dialog).getByText(/server will refuse/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Delete dataset" }));
    expect(await screen.findByText("Couldn't delete the dataset")).toBeInTheDocument();
    expect(
      screen.getByText(/is the reference dataset of wine-cultivar-classifier/),
    ).toBeInTheDocument();
  });

  it("keeps dataset deletion for admins", async () => {
    const ds = getDb().datasets.find((d) => d.kind === "training")!;
    renderApp(`/datasets/${ds.id}`, { as: "editor" });
    await findHeading(ds.name);
    const del = screen.getByRole("button", { name: /Delete/ });
    expect(del.closest("[data-permission-denied]")).not.toBeNull();
  });

  it("warns about columns ignored for training", async () => {
    const db = getDb();
    const ds = db.uploadDataset({
      name: "with-text",
      model_name: null,
      kind: "upload",
      csv: "x,colour,label\n1,red,a\n2,blue,b\n3,red,a\n",
      createdBy: "t",
    });
    ds.ignored_columns = ["colour"];
    renderApp(`/datasets/${ds.id}`);
    await findHeading("with-text");
    expect(screen.getByRole("note")).toHaveTextContent("1 column is ignored for training: colour.");
  });
});

describe("Activity", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
  });

  it("starts a new day at midnight in the viewer's time zone", async () => {
    vi.stubEnv("TZ", "Asia/Kolkata");
    expect(new Date().getTimezoneOffset()).toBe(-330);
    renderApp("/activity");
    await findHeading("Activity");
    await screen.findAllByRole("heading", { level: 2 });
    const days = screen.getAllByRole("region").map((el) => el.getAttribute("aria-label"));
    expect(days.length).toBeGreaterThan(3);
    expect(new Set(days).size).toBe(days.length);
  });

  it("groups events by day and filters by severity and type", async () => {
    // Noon: just after midnight the newest demo event is still "Yesterday".
    vi.useFakeTimers({ toFake: ["Date"], now: new Date().setHours(12, 0, 0, 0) });
    resetDb();
    const { user } = renderApp("/activity");
    await findHeading("Activity");
    expect(await screen.findByText("Today")).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "error" }));
    expect(await screen.findByText("Training job failed")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText("Data drift detected")).not.toBeInTheDocument());
  });
});
