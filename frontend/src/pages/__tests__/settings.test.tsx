import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { renderApp } from "@/test/utils";

describe("Settings", () => {
  it("shows the profile and role cards", async () => {
    renderApp("/settings", { as: "editor" });
    expect(
      await screen.findByText("Jordan Patel", { selector: "h2" }, { timeout: 8000 }),
    ).toBeInTheDocument();
    expect(screen.getByText("editor@driftwise.dev", { selector: "p" })).toBeInTheDocument();
    expect(screen.getByText("Your role")).toBeInTheDocument();
  });

  it("changes theme and density", async () => {
    const { user } = renderApp("/settings/appearance");
    await user.click(await screen.findByRole("radio", { name: /Light/ }, { timeout: 8000 }));
    await waitFor(() => expect(document.documentElement).not.toHaveClass("dark"));
    await user.click(screen.getByRole("radio", { name: "Compact" }));
    expect(document.documentElement.dataset.density).toBe("compact");
  });

  it("creates an API key, shows it once, and revokes keys", async () => {
    const { user } = renderApp("/settings/api-keys", { as: "admin" });
    expect(
      await screen.findByText("ci-pipeline", undefined, { timeout: 8000 }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Create key/ }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Create key" }));
    expect(await within(dialog).findByText(/Give the key a name/)).toBeInTheDocument();
    await user.type(within(dialog).getByLabelText("Name"), "fraud-service");
    await user.click(within(dialog).getByRole("button", { name: "Create key" }));
    const key = await within(dialog).findByTestId("new-api-key");
    expect(key.textContent).toMatch(/^dw_[0-9a-f]{40}$/);
    await user.click(within(dialog).getByRole("button", { name: "Copy API key" }));
    // user-event installs a clipboard stub, so read back what the app wrote.
    expect(await navigator.clipboard.readText()).toBe(key.textContent);
    await user.click(within(dialog).getByRole("button", { name: /I've saved it/ }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    // The plaintext key is never shown again.
    expect(screen.queryByText(key.textContent!)).not.toBeInTheDocument();
    expect(await screen.findByText("fraud-service")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Revoke fraud-service" }));
    const confirm = await screen.findByRole("alertdialog");
    await user.click(within(confirm).getByRole("button", { name: "Revoke key" }));
    await waitFor(() =>
      expect(getDb().apiKeys.find((k) => k.name === "fraud-service")!.revoked_at).not.toBeNull(),
    );
  });

  it("blocks API keys for viewers", async () => {
    renderApp("/settings/api-keys", { as: "viewer" });
    expect(
      await screen.findByText("API keys need the Editor role", undefined, { timeout: 8000 }),
    ).toBeInTheDocument();
  });

  it("lets admins add users and change roles", async () => {
    const { user } = renderApp("/settings/users", { as: "admin" });
    expect(await screen.findByText("Sam Okafor", undefined, { timeout: 8000 })).toBeInTheDocument();
    await user.click(screen.getByRole("combobox", { name: "Role for Sam Okafor" }));
    await user.click(await screen.findByRole("option", { name: "Editor" }));
    await waitFor(() =>
      expect(getDb().users.find((u) => u.name === "Sam Okafor")!.role).toBe("editor"),
    );
    await user.click(screen.getByRole("switch", { name: "Deactivate Jordan Patel" }));
    await waitFor(() =>
      expect(getDb().users.find((u) => u.name === "Jordan Patel")!.is_active).toBe(false),
    );

    await user.click(screen.getByRole("button", { name: /Add user/ }));
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Name"), "Morgan Lee");
    await user.type(within(dialog).getByLabelText("Email"), "morgan@driftwise.dev");
    await user.type(within(dialog).getByLabelText("Temporary password"), "short");
    await user.click(within(dialog).getByRole("button", { name: "Add user" }));
    expect(await within(dialog).findByText("At least 8 characters")).toBeInTheDocument();
    await user.clear(within(dialog).getByLabelText("Temporary password"));
    await user.type(within(dialog).getByLabelText("Temporary password"), "longenough");
    await user.click(within(dialog).getByRole("button", { name: "Add user" }));
    await waitFor(() =>
      expect(getDb().users.some((u) => u.email === "morgan@driftwise.dev")).toBe(true),
    );
  });

  it("hides user management from non-admins", async () => {
    renderApp("/settings/users", { as: "editor" });
    expect(
      await screen.findByText("Admins only", undefined, { timeout: 8000 }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Users/ })).not.toBeInTheDocument();
  });

  it("shows system health and platform links", async () => {
    renderApp("/settings/system");
    expect(
      await screen.findByText("Application database", undefined, { timeout: 8000 }),
    ).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /MLflow UI/ })).toHaveAttribute(
      "href",
      "http://localhost:5000",
    );
    expect(screen.getByRole("link", { name: /Object storage console/ })).toHaveAttribute(
      "href",
      "http://localhost:9001/rustfs/console/",
    );
  });
});
