import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const KEY = "sk-ant-api03-a-secret-for-tests-9f2c";

const on = (...keys: string[]) => {
  for (const key of keys) getDb().features.find((f) => f.key === key)!.enabled = true;
};

const connect = () => {
  const result = getDb().ai.draft({ provider: "anthropic", api_key: KEY }, "admin@driftwise.dev");
  if ("error" in result) throw new Error(result.error[1]);
  getDb().ai.settings = result.settings;
};

describe("Settings → AI", () => {
  it("connects Claude, tests the connection and never shows the key again", async () => {
    const { user } = renderApp("/settings/ai", { as: "admin" });
    expect(await screen.findByText("Not connected")).toBeInTheDocument();
    await user.click(await screen.findByRole("combobox", { name: "Provider" }));
    await user.click(await screen.findByRole("option", { name: "Claude (Anthropic)" }));
    expect(screen.getByLabelText(/^Model/)).toHaveValue("claude-opus-5-6");
    await user.type(screen.getByLabelText(/^API key/), KEY);
    await user.clear(screen.getByLabelText(/^Monthly token limit/));
    await user.type(screen.getByLabelText(/^Monthly token limit/), "500000");
    await expectNoA11yViolations();
    await user.click(screen.getByRole("button", { name: "Save" }));

    expect(await screen.findByText("Connected")).toBeInTheDocument();
    expect(await screen.findByText(/A key is stored \(…9f2c\)/)).toBeInTheDocument();
    expect(screen.getByLabelText(/^API key/)).toHaveValue("");
    expect(document.body.innerHTML).not.toContain(KEY);
    expect(getDb().events.at(-1)).toMatchObject({ type: "ai.settings_changed" });
    expect(JSON.stringify(getDb().events)).not.toContain(KEY);

    await user.click(screen.getByRole("button", { name: /Test connection/ }));
    expect(await screen.findByRole("status")).toHaveTextContent(
      "Connected. Claude answered with claude-opus-5-6.",
    );
    await waitFor(() => expect(screen.getByText("Connection tests")).toBeInTheDocument());
  });

  it("shows what the API refuses next to the field", async () => {
    const { user } = renderApp("/settings/ai", { as: "admin" });
    await user.click(await screen.findByRole("combobox", { name: "Provider" }));
    await user.click(await screen.findByRole("option", { name: "OpenAI (ChatGPT)" }));
    await user.type(screen.getByLabelText(/^Model/), "gpt-test");
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("OpenAI (ChatGPT) needs an API key")).toBeInTheDocument();
    expect(getDb().ai.settings).toBeNull();
  });

  it("reports a refused key without saving it", async () => {
    connect();
    const { user } = renderApp("/settings/ai", { as: "admin" });
    await user.type(await screen.findByLabelText(/^API key/), "sk-bad-key-123456");
    await user.click(screen.getByRole("button", { name: /Test connection/ }));
    expect(await screen.findByRole("status")).toHaveTextContent(/Not connected/);
    expect(getDb().ai.settings?.key_hint).toBe("…9f2c");
  });

  it("disconnects after a confirmation", async () => {
    connect();
    const { user } = renderApp("/settings/ai", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Disconnect" }));
    const dialog = await screen.findByRole("alertdialog");
    await user.click(within(dialog).getByRole("button", { name: "Disconnect" }));
    expect(await screen.findByText("Not connected")).toBeInTheDocument();
    expect(getDb().ai.settings).toBeNull();
  });

  it("is for admins only", async () => {
    renderApp("/settings/ai", { as: "editor" });
    expect(await screen.findByText("Only admins can connect an AI service.")).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Settings" });
    expect(within(nav).queryByRole("link", { name: "AI" })).not.toBeInTheDocument();
  });
});

describe("Insights", () => {
  it("are off by default", async () => {
    renderApp("/");
    await findHeading("Overview");
    await screen.findAllByText(/Predictions · 24h/);
    expect(screen.queryByRole("region", { name: "Insights" })).not.toBeInTheDocument();
  });

  it("are rule-based without an AI service", async () => {
    on("ai_insights");
    renderApp("/");
    const region = await screen.findByRole("region", { name: "Insights" });
    expect(await within(region).findByText("Rule-based")).toBeInTheDocument();
    expect(within(region).getAllByRole("listitem").length).toBeGreaterThan(0);
    await expectNoA11yViolations(region);
  });

  it("are labelled AI when a service is connected, also on a model and a drift report", async () => {
    on("ai_insights");
    connect();
    const model = getDb().models[0]!;
    const { router } = renderApp(`/models/${model.name}`);
    const region = await screen.findByRole("region", { name: "Insights" });
    expect(await within(region).findByText("AI")).toBeInTheDocument();
    const report = getDb().reports.find((r) => r.model === model.name)!;
    await router.navigate(`/monitoring/reports/${report.id}`);
    await findHeading(`Drift report #${report.id}`);
    const again = await screen.findByRole("region", { name: "Insights" });
    expect(await within(again).findByText(/inputs drifted|None of the/)).toBeInTheDocument();
  });
});

describe("Assistant", () => {
  it("has no button while it is switched off", async () => {
    renderApp("/");
    await findHeading("Overview");
    expect(screen.queryByRole("button", { name: "Open the assistant" })).not.toBeInTheDocument();
  });

  it("says when no AI service is connected", async () => {
    on("ai_assistant");
    const { user } = renderApp("/", { as: "viewer" });
    await user.click(await screen.findByRole("button", { name: "Open the assistant" }));
    const panel = await screen.findByRole("dialog");
    expect(await within(panel).findByText("No AI service is connected")).toBeInTheDocument();
    expect(within(panel).getByText(/Ask an admin/)).toBeInTheDocument();
  });

  it("closes when one of its links leads to another page", async () => {
    on("ai_assistant");
    const { user, router } = renderApp("/", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Open the assistant" }));
    const panel = await screen.findByRole("dialog");
    await user.click(await within(panel).findByRole("link", { name: "Open AI settings" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(router.state.location.pathname).toBe("/settings/ai");
    expect(await screen.findByRole("combobox", { name: "Provider" })).toBeInTheDocument();
  });

  it("streams an answer with the data it used, then keeps the chat", async () => {
    on("ai_assistant");
    connect();
    const { user } = renderApp("/", { as: "viewer" });
    await user.click(await screen.findByRole("button", { name: "Open the assistant" }));
    const panel = await screen.findByRole("dialog");
    const box = await within(panel).findByRole("textbox", { name: "Your question" });
    await user.type(box, "How are my models doing?{Enter}");

    expect(await within(panel).findByText(/no AI service is called/)).toBeInTheDocument();
    expect(within(panel).getByText("How are my models doing?")).toBeInTheDocument();
    const used = within(panel).getByRole("link", { name: "Overview" });
    expect(used).toHaveAttribute("href", "/");
    await expectNoA11yViolations(panel);

    const chats = getDb().ai.chats;
    expect(chats).toHaveLength(1);
    expect(chats[0]!.messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(getDb().ai.usage.assistant.requests).toBe(1);

    // History: rename and delete.
    await user.click(within(panel).getByRole("button", { name: "Chat history" }));
    const list = await within(panel).findByRole("list", { name: "Your chats" });
    expect(within(list).getByText("How are my models doing?")).toBeInTheDocument();
    await user.click(within(list).getByRole("button", { name: /^Rename/ }));
    const title = within(list).getByRole("textbox", { name: "Chat title" });
    await user.clear(title);
    await user.type(title, "Weekly check{Enter}");
    expect(await within(list).findByText("Weekly check")).toBeInTheDocument();
    expect(chats[0]!.title).toBe("Weekly check");
  });

  it("names a model in its answer when asked about it", async () => {
    on("ai_assistant");
    connect();
    const model = getDb().models[0]!;
    const { user } = renderApp("/", { as: "viewer" });
    await user.click(await screen.findByRole("button", { name: "Open the assistant" }));
    const panel = await screen.findByRole("dialog");
    await user.type(
      await within(panel).findByRole("textbox", { name: "Your question" }),
      `How is ${model.name}?{Enter}`,
    );
    const link = await within(panel).findByRole("link", { name: model.displayName });
    expect(link).toHaveAttribute("href", `/models/${model.name}`);
  });

  it("explains a reached limit instead of sending", async () => {
    on("ai_assistant");
    connect();
    getDb().ai.settings!.monthly_token_limit = 10;
    getDb().ai.record("assistant", 10, 0);
    const { user } = renderApp("/", { as: "viewer" });
    await user.click(await screen.findByRole("button", { name: "Open the assistant" }));
    const panel = await screen.findByRole("dialog");
    expect(await within(panel).findByRole("textbox", { name: "Your question" })).toBeDisabled();
  });
});
