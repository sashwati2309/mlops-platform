import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ALERT_EVENT_GROUPS } from "@/lib/event-types";
import { getDb } from "@/mocks/db";
import { renderApp } from "@/test/utils";

const URL_FIELD = "Webhook URL";
const row = async (name: string) =>
  (await screen.findByText(name, { selector: "div" })).closest("tr")!;

describe("Settings · Alerts", () => {
  it("is for admins only", async () => {
    renderApp("/settings/alerts", { as: "editor" });
    expect(await screen.findByText("Alert channels need the Admin role")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Alerts" })).not.toBeInTheDocument();
  });

  it("lists channels with what they send and how the last delivery went", async () => {
    renderApp("/settings/alerts", { as: "admin" });
    const chat = await row("#ml-alerts");
    expect(chat).toHaveTextContent("https://chat.example.com/…7f3a");
    expect(chat).toHaveTextContent("Warnings and errors · Drift, Job failures, Retraining");
    const incident = await row("Incident webhook");
    expect(incident).toHaveTextContent("signed");
    expect(incident).toHaveTextContent("HTTP 410");
    expect(within(incident).getByRole("switch")).not.toBeChecked();
  });

  it("adds a channel after checking the form", async () => {
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Add channel" }));
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText(URL_FIELD), "hooks.example.com");
    await user.click(within(dialog).getByRole("button", { name: "Add channel" }));
    expect(await within(dialog).findByText("Give the channel a name.")).toBeInTheDocument();
    expect(within(dialog).getByText(/Enter the full address/)).toBeInTheDocument();
    await user.type(within(dialog).getByLabelText("Name"), "on-call");
    await user.clear(within(dialog).getByLabelText(URL_FIELD));
    await user.type(within(dialog).getByLabelText(URL_FIELD), "https://hooks.example.com/abcd1234");
    await user.click(within(dialog).getByRole("checkbox", { name: "Job failures" }));
    await user.click(within(dialog).getByRole("button", { name: "Add channel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(await row("on-call")).toHaveTextContent("https://hooks.example.com/…1234");
    expect(getDb().alertChannels.at(-1)).toMatchObject({
      kind: "slack",
      min_severity: "warning",
      event_types: ["job."],
      has_secret: false,
    });
    expect(getDb().events.some((e) => e.type === "alert_channel.created")).toBe(true);
  });

  it("edits without touching the URL, and removes the secret on request", async () => {
    const db = getDb();
    db.alertChannels[1]!.event_types = ["model.rejected"]; // set through the API
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Edit Incident webhook" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByLabelText(URL_FIELD)).toHaveValue("");
    expect(within(dialog).getByRole("checkbox", { name: "model.rejected" })).toBeChecked();
    await user.click(within(dialog).getByRole("checkbox", { name: "Remove the signing secret" }));
    await user.click(within(dialog).getByRole("button", { name: "Save changes" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(db.alertChannels[1]).toMatchObject({
      url: "https://incidents.example.com/driftwise",
      has_secret: false,
      event_types: ["model.rejected"],
      min_severity: "error",
    });
  });

  it("offers a group for every kind of event, including the 1.1 ones", async () => {
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Add channel" }));
    const dialog = await screen.findByRole("dialog");
    const boxes = within(dialog).getAllByRole("checkbox");
    expect(boxes).toHaveLength(ALERT_EVENT_GROUPS.length);
    for (const label of [
      "Data checks",
      "Shadow tests",
      "AI connection",
      "Optional features",
      "Demo data",
      "Reference data",
      "Alert channels",
    ]) {
      expect(within(dialog).getByRole("checkbox", { name: label })).not.toBeChecked();
    }
    await user.type(within(dialog).getByLabelText("Name"), "experiments");
    await user.type(within(dialog).getByLabelText(URL_FIELD), "https://hooks.example.com/exp1");
    await user.click(within(dialog).getByRole("checkbox", { name: "Shadow tests" }));
    await user.click(within(dialog).getByRole("checkbox", { name: "Data checks" }));
    await user.click(within(dialog).getByRole("button", { name: "Add channel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(await row("experiments")).toHaveTextContent(
      "Warnings and errors · Data checks, Shadow tests",
    );
    expect(getDb().alertChannels.at(-1)?.event_types).toEqual(["data_checks.", "shadow."]);
  });

  it("shows the reason when the API refuses a channel", async () => {
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Add channel" }));
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Name"), "bad");
    await user.type(within(dialog).getByLabelText(URL_FIELD), "https://");
    await user.type(within(dialog).getByLabelText(URL_FIELD), ":x");
    await user.click(within(dialog).getByRole("button", { name: "Add channel" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Invalid alert channel");
  });

  it("sends a test and reports a refusal", async () => {
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    await user.click(await screen.findByRole("button", { name: "Send a test to #ml-alerts" }));
    expect(await screen.findByText("Test alert delivered to #ml-alerts")).toBeInTheDocument();
    getDb().alertChannels[0]!.url = "https://chat.example.com/fail";
    await user.click(screen.getByRole("button", { name: "Send a test to #ml-alerts" }));
    expect(await screen.findByText("#ml-alerts didn't accept the test")).toBeInTheDocument();
    await waitFor(async () => expect(await row("#ml-alerts")).toHaveTextContent("HTTP 404"));
  });

  it("switches a channel on and deletes it", async () => {
    const { user } = renderApp("/settings/alerts", { as: "admin" });
    const toggle = await screen.findByRole("switch", { name: "Send alerts to Incident webhook" });
    await user.click(toggle);
    await waitFor(() => expect(toggle).toBeChecked());
    await user.click(screen.getByRole("button", { name: "Delete Incident webhook" }));
    await user.click(await screen.findByRole("button", { name: "Delete channel" }));
    await waitFor(() => expect(screen.queryByText("Incident webhook")).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Delete #ml-alerts" }));
    await user.click(await screen.findByRole("button", { name: "Delete channel" }));
    expect(await screen.findByText("No alert channels yet")).toBeInTheDocument();
  });
});
