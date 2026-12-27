import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { getDb } from "@/mocks/db";
import { server } from "@/mocks/server";
import { renderApp } from "@/test/utils";

describe("Settings", () => {
  it("shows the profile and role cards", async () => {
    renderApp("/settings", { as: "editor" });
    expect(await screen.findByText("Jordan Patel", { selector: "h2" })).toBeInTheDocument();
    expect(screen.getByText("editor@driftwise.dev", { selector: "p" })).toBeInTheDocument();
    expect(screen.getByText("Your role")).toBeInTheDocument();
  });

  it("changes the own password and keeps the session on the fresh token", async () => {
    const { user } = renderApp("/settings/profile", { as: "editor" });
    await screen.findByRole("heading", { name: "Change password" });
    const current = screen.getByLabelText("Current password");
    const next = screen.getByLabelText("New password");
    const confirm = screen.getByLabelText("Confirm new password");
    // Client-side checks first: too short, same as current, mismatch.
    await user.type(current, "driftwise");
    await user.type(next, "short");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("At least 8 characters")).toBeInTheDocument();
    await user.clear(next);
    await user.type(next, "correct-Horse-battery-9");
    expect(screen.getByText("Strong.")).toBeInTheDocument();
    await user.type(confirm, "something-else");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("Passwords don't match")).toBeInTheDocument();
    // A wrong current password is reported on its field (API: 400 invalid_password).
    await user.clear(confirm);
    await user.type(confirm, "correct-Horse-battery-9");
    await user.clear(current);
    await user.type(current, "not-my-password");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("That isn't your current password")).toBeInTheDocument();
    await user.clear(current);
    await user.type(current, "driftwise");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("Password changed")).toBeInTheDocument();
    expect(getDb().users.find((u) => u.id === 2)!.password).toBe("correct-Horse-battery-9");
    // The stored token was swapped for the fresh one and still works.
    expect(localStorage.getItem("driftwise.token")).toMatch(/^mock\.2\..+\.1$/);
    expect(screen.getByLabelText("Current password")).toHaveValue("");
    expect(screen.getByText("Jordan Patel", { selector: "h2" })).toBeInTheDocument();
  });

  it("changes theme and density", async () => {
    const { user } = renderApp("/settings/appearance");
    await user.click(await screen.findByRole("radio", { name: /Light/ }));
    await waitFor(() => expect(document.documentElement).not.toHaveClass("dark"));
    await user.click(screen.getByRole("radio", { name: "Compact" }));
    expect(document.documentElement.dataset.density).toBe("compact");
  });

  it("creates an API key, shows it once, and revokes keys", async () => {
    const { user } = renderApp("/settings/api-keys", { as: "admin" });
    expect(await screen.findByText("ci-pipeline")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Create key/ }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Create key" }));
    expect(await within(dialog).findByText(/Give the key a name/)).toBeInTheDocument();
    await user.type(within(dialog).getByLabelText("Name"), "fraud-service");
    // The limited level is the starting point; the hint follows the choice.
    expect(within(dialog).getByText(/make predictions and send feedback/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("combobox", { name: "Access" }));
    await user.click(await screen.findByRole("option", { name: "Read" }));
    expect(within(dialog).getByText(/change nothing/)).toBeInTheDocument();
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
    const row = screen.getByRole("row", { name: /fraud-service/ });
    expect(within(row).getByRole("cell", { name: "Read" })).toBeInTheDocument();
    expect(within(row).getByText(/^until /)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Revoke fraud-service" }));
    const confirm = await screen.findByRole("alertdialog");
    await user.click(within(confirm).getByRole("button", { name: "Revoke key" }));
    await waitFor(() =>
      expect(getDb().apiKeys.find((k) => k.name === "fraud-service")!.revoked_at).not.toBeNull(),
    );
  });

  it("marks expired keys and lets a key live forever", async () => {
    const old = getDb().apiKeys.find((k) => k.name === "traffic-simulator")!;
    old.expires_at = new Date(Date.now() - 1000).toISOString();
    const { user } = renderApp("/settings/api-keys", { as: "admin" });
    const row = await screen.findByRole("row", { name: /traffic-simulator/ });
    expect(within(row).getByText("Expired")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Create key/ }));
    const dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Name"), "forever");
    await user.click(within(dialog).getByRole("combobox", { name: "Expires" }));
    await user.click(await screen.findByRole("option", { name: "Never" }));
    await user.click(within(dialog).getByRole("button", { name: "Create key" }));
    await within(dialog).findByTestId("new-api-key");
    expect(getDb().apiKeys.at(-1)).toMatchObject({ access: "predict", expires_at: null });
  });

  it("blocks API keys for viewers without asking the API (no 403)", async () => {
    const paths: string[] = [];
    const listener = ({ request }: { request: Request }) =>
      paths.push(new URL(request.url).pathname);
    server.events.on("request:start", listener);
    renderApp("/settings/api-keys", { as: "viewer" });
    expect(await screen.findByText("API keys need the Editor role")).toBeInTheDocument();
    server.events.removeListener("request:start", listener);
    expect(paths).not.toContain("/api/v1/api-keys");
  });

  it("lets admins add users and change roles", async () => {
    const { user } = renderApp("/settings/users", { as: "admin" });
    expect(await screen.findByText("Sam Okafor")).toBeInTheDocument();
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

  it("lets admins reset another user's password after confirming", async () => {
    const { user } = renderApp("/settings/users", { as: "admin" });
    expect(await screen.findByText("Sam Okafor")).toBeInTheDocument();
    // Admins change their own password on the profile page instead.
    expect(screen.getByRole("link", { name: /Change yours/ })).toHaveAttribute(
      "href",
      "/settings/profile",
    );
    await user.click(screen.getByRole("button", { name: "Reset password for Sam Okafor" }));
    const dialog = await screen.findByRole("dialog", { name: /Reset password for Sam Okafor/ });
    await user.click(within(dialog).getByRole("button", { name: "Reset password" }));
    expect(await within(dialog).findByText("At least 8 characters")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: /Generate/ }));
    const input = within(dialog).getByLabelText("New password");
    expect(input).toHaveAttribute("type", "text");
    const generated = (input as HTMLInputElement).value;
    expect(generated).toHaveLength(16);
    await user.click(within(dialog).getByRole("button", { name: "Reset password" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const sam = getDb().users.find((u) => u.name === "Sam Okafor")!;
    expect(sam.password).toBe(generated);
    expect(sam.tokenVersion).toBe(1);
    expect(await screen.findByText("Password reset for Sam Okafor")).toBeInTheDocument();
  });

  it("hides user management from non-admins", async () => {
    renderApp("/settings/users", { as: "editor" });
    expect(await screen.findByText("Admins only")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Users/ })).not.toBeInTheDocument();
  });

  it("shows system health and platform links", async () => {
    renderApp("/settings/system");
    expect(await screen.findByText("Application database")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /MLflow UI/ })).toHaveAttribute(
      "href",
      "http://localhost:5000",
    );
    expect(screen.getByRole("link", { name: /Object storage console/ })).toHaveAttribute(
      "href",
      "http://localhost:9001/rustfs/console/",
    );
  });

  it("leaves out platform links whose address is empty", async () => {
    server.use(
      http.get("*/api/v1/system/info", () =>
        HttpResponse.json({
          app_name: "Driftwise",
          version: "1.0.0",
          environment: "production",
          demo_mode: false,
          max_upload_mb: 50,
          mlflow_ui_url: "",
          object_store_console_url: "",
        }),
      ),
    );
    renderApp("/settings/system");
    expect(await screen.findByRole("link", { name: /API reference/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /MLflow UI|Object storage/ })).toBeNull();
  });
});
