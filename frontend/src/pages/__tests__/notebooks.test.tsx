import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { datasetSnippet, modelSnippet, notebookFile } from "@/components/common/notebook-link";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const URL = "http://127.0.0.1:8888";

function switchOn(url: string | null = URL) {
  const db = getDb();
  db.features.find((f) => f.key === "notebooks")!.enabled = true;
  db.notebookUrl = url;
}

describe("Notebooks (JupyterLab links)", () => {
  it("opens a model in a notebook in a new tab, never embedded", async () => {
    switchOn();
    const { user } = renderApp("/models/iris-classifier", { as: "viewer" });
    await findHeading("Iris Species Classifier");
    await user.click(screen.getByRole("button", { name: "More actions" }));
    await user.click(await screen.findByRole("menuitem", { name: "Open in notebook" }));

    const dialog = await screen.findByRole("dialog", { name: /in a notebook/ });
    expect(within(dialog).getByText(/does not use your console sign-in/)).toBeInTheDocument();
    expect(within(dialog).getByText(/client.model\("iris-classifier"\)/)).toBeInTheDocument();
    const link = within(dialog).getByRole("link", { name: /Open JupyterLab/ });
    expect(link).toHaveAttribute(
      "href",
      `${URL}/lab/tree/examples/01-explore-a-drift-report.ipynb`,
    );
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.querySelector("iframe")).toBeNull();
    await expectNoA11yViolations(dialog);
  });

  it("offers a dataset's profile, and a link on the System page", async () => {
    switchOn();
    const ds = getDb().datasets.find((d) => d.kind === "training")!;
    const first = renderApp(`/datasets/${ds.id}`);
    await findHeading(ds.name);
    await first.user.click(await screen.findByRole("button", { name: "Open in notebook" }));
    expect(await screen.findByText(new RegExp(`/datasets/${ds.id}`))).toBeInTheDocument();
    first.unmount();

    renderApp("/settings/system");
    expect(await screen.findByRole("link", { name: /JupyterLab/ })).toHaveAttribute(
      "href",
      `${URL}/lab`,
    );
  });

  it("shows nothing while switched off, or while no address is set", async () => {
    let asked = 0;
    server.use(
      http.get("*/api/v1/system/notebooks", () => {
        asked++;
        return HttpResponse.json({ url: URL });
      }),
    );
    const off = renderApp("/models/iris-classifier");
    await findHeading("Iris Species Classifier");
    await off.user.click(screen.getByRole("button", { name: "More actions" }));
    await screen.findByRole("menuitem", { name: /Compare latest versions/ });
    expect(screen.queryByRole("menuitem", { name: "Open in notebook" })).not.toBeInTheDocument();
    expect(asked).toBe(0); // the address is not even asked for
    off.unmount();
    server.resetHandlers();

    switchOn(null);
    let answered = false;
    server.use(
      http.get("*/api/v1/system/notebooks", () => {
        answered = true;
        return HttpResponse.json({ url: null });
      }),
    );
    const ds = getDb().datasets[0]!;
    renderApp(`/datasets/${ds.id}`);
    await findHeading(ds.name);
    await waitFor(() => expect(answered).toBe(true));
    expect(screen.queryByRole("button", { name: "Open in notebook" })).not.toBeInTheDocument();
  });

  it("writes code that names the model and the dataset safely", () => {
    expect(modelSnippet('odd"name')).toContain('client.model("odd\\"name")');
    expect(datasetSnippet(7)).toContain('client.request("GET", "/datasets/7")');
    expect(notebookFile(URL, "03-call-the-api.ipynb")).toBe(
      `${URL}/lab/tree/examples/03-call-the-api.ipynb`,
    );
  });
});
