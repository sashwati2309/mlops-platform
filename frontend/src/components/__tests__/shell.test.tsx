import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderApp } from "@/test/utils";

describe("App shell", () => {
  it("renders navigation, breadcrumbs, health and user menu", async () => {
    const { user } = renderApp("/models");
    await screen.findByRole("navigation", { name: "Main" });
    const nav = screen.getByRole("navigation", { name: "Main" });
    for (const label of [
      "Overview",
      "Models",
      "Experiments",
      "Datasets",
      "Jobs",
      "Monitoring",
      "Playground",
      "Activity",
      "Settings",
    ]) {
      expect(within(nav).getByRole("link", { name: new RegExp(label) })).toBeInTheDocument();
    }
    expect(within(nav).getByRole("link", { name: /Models/ })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(
      await screen.findByRole("link", { name: /All systems operational/ }),
    ).toBeInTheDocument();
    expect(await screen.findByText("Demo workspace")).toBeInTheDocument();
    // Unit tests run against a "real" API build (no VITE_API_MOCK): the note must not claim the
    // data resets — only the in-browser mock does.
    expect(screen.getByText("Sample models and traffic, seeded at start-up.")).toBeInTheDocument();
    expect(screen.queryByText(/resets on reload/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Account menu for Avery Chen/ }));
    expect(await screen.findByRole("menuitem", { name: /Sign out/ })).toBeInTheDocument();
  });

  it("collapses the sidebar and persists the choice", async () => {
    const { user } = renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.getByRole("button", { name: "Expand sidebar" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(localStorage.getItem("driftwise.sidebar")).toBe("collapsed");
  });

  it("opens the command palette with Ctrl+K and navigates", async () => {
    const { user, router } = renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    await user.keyboard("{Control>}k{/Control}");
    const dialog = await screen.findByRole("dialog", { name: "Command palette" });
    await user.type(within(dialog).getByRole("combobox"), "experiments");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(router.state.location.pathname).toBe("/experiments"));
  });

  it("switches theme from the palette and the theme menu", async () => {
    const { user } = renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    // Default is "system"; jsdom reports a light colour scheme.
    expect(document.documentElement).not.toHaveClass("dark");
    await user.click(screen.getByRole("button", { name: /Search or jump to/ }));
    const dialog = await screen.findByRole("dialog", { name: "Command palette" });
    await user.click(within(dialog).getByText(/Switch to dark theme/));
    await waitFor(() => expect(document.documentElement).toHaveClass("dark"));
    expect(localStorage.getItem("driftwise.theme")).toBe("dark");
    await user.click(screen.getByRole("button", { name: /Change theme/ }));
    await user.click(await screen.findByRole("menuitemradio", { name: /Light/ }));
    await waitFor(() => expect(document.documentElement).not.toHaveClass("dark"));
  });

  it("opens the mobile navigation sheet", async () => {
    const { user, router } = renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    await user.click(screen.getByRole("button", { name: "Open navigation" }));
    const sheet = await screen.findByRole("dialog", { name: "Navigation" });
    await user.click(within(sheet).getByRole("link", { name: /Jobs/ }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs"));
  });

  it("signs out from the user menu", async () => {
    const { user, router } = renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    await user.click(screen.getByRole("button", { name: /Account menu/ }));
    await user.click(await screen.findByRole("menuitem", { name: /Sign out/ }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(localStorage.getItem("driftwise.token")).toBeNull();
  });

  it("renders the 404 page for unknown routes", async () => {
    renderApp("/definitely/not/here");
    expect(await screen.findByText("This page drifted away")).toBeInTheDocument();
  });
});
