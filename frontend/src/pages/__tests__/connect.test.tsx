import { screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const code = () => document.querySelector("pre code")!.textContent;

describe("Connect", () => {
  it("shows the address, the way to a key and code with a real row of the chosen model", async () => {
    const { user } = renderApp("/connect", { as: "editor" });
    await findHeading("Connect");
    expect(screen.getByText(`${window.location.origin}/api/v1`)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Create a key" })).toHaveAttribute(
      "href",
      "/settings/api-keys",
    );
    expect(screen.getByRole("link", { name: /API reference/ })).toHaveAttribute(
      "href",
      "/api/docs",
    );
    await screen.findByRole("tab", { name: "curl" });
    const curl = code()!;
    const body = JSON.parse(/-d '([\s\S]+)'$/.exec(curl)![1]!) as {
      instances: Record<string, number>[];
    };
    const model = getDb().models[0]!;
    expect(curl).toContain(`/api/v1/models/${model.name}/predict`);
    // The example really works.
    const res = await fetch(`/api/v1/models/${model.name}/predict`, {
      method: "POST",
      headers: { "X-API-Key": getDb().apiKeys[0]!.key, "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    expect(res.status).toBe(200);
    expect(Object.values(body.instances[0]!).some((v) => v !== 0)).toBe(true);
    await expectNoA11yViolations();

    await user.click(screen.getByRole("tab", { name: "Python" }));
    expect(code()).toContain(`client.predict("${model.name}"`);
    await user.click(screen.getByRole("tab", { name: "JavaScript" }));
    expect(code()).toContain("process.env.DRIFTWISE_API_KEY");

    await user.click(screen.getByRole("combobox", { name: "Model" }));
    const other = getDb().models[1]!;
    await user.click(await screen.findByRole("option", { name: other.displayName }));
    await waitFor(() => expect(code()).toContain(`/models/${other.name}/predict`));
  });

  it("tells viewers whom to ask for a key", async () => {
    renderApp("/connect", { as: "viewer" });
    expect(await screen.findByText(/Creating a key needs the Editor role/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Create a key" })).not.toBeInTheDocument();
  });

  it("explains itself without models and when they can't be loaded", async () => {
    server.use(http.get("*/api/v1/models", () => HttpResponse.json([])));
    const { unmount } = renderApp("/connect");
    expect(await screen.findByText("No models yet")).toBeInTheDocument();
    unmount();
    server.use(http.get("*/api/v1/models", () => HttpResponse.json({}, { status: 500 })));
    renderApp("/connect");
    expect(await screen.findByRole("button", { name: /Try again|Retry/ })).toBeInTheDocument();
  });

  it("is gone while it is switched off", async () => {
    getDb().features.find((f) => f.key === "connect")!.enabled = false;
    renderApp("/connect");
    expect(await findHeading("Connect page is switched off")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Connect" })).not.toBeInTheDocument();
  });
});
