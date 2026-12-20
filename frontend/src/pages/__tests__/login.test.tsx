import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { tokenStore } from "@/lib/api/client";
import { findHeading, renderApp } from "@/test/utils";

describe("Login", () => {
  it("redirects unauthenticated users to /login and back after signing in", async () => {
    const { user, router } = renderApp("/models", { as: null });
    expect(await findHeading(/Sign in to Driftwise/)).toBeInTheDocument();
    expect(router.state.location.search).toContain("next=%2Fmodels");

    await user.type(screen.getByLabelText("Email"), "editor@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "driftwise");
    await user.click(screen.getByRole("button", { name: /Sign in/ }));

    expect(await findHeading("Models")).toBeInTheDocument();
    expect(tokenStore.get()).toMatch(/^mock\.2\./);
  });

  it("validates the form before calling the API", async () => {
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.click(screen.getByRole("button", { name: /Sign in/ }));
    expect(await screen.findByText("Email is required")).toBeInTheDocument();
    expect(screen.getByText("Password is required")).toBeInTheDocument();
  });

  it("shows the API error for bad credentials", async () => {
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.type(screen.getByLabelText("Email"), "admin@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "nope");
    await user.click(screen.getByRole("button", { name: /Sign in/ }));
    expect(await screen.findByText("Incorrect email or password.")).toBeInTheDocument();
  });

  it("fills demo credentials from the demo panel", async () => {
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.click(await screen.findByRole("button", { name: /viewer/i }));
    await waitFor(() => expect(screen.getByLabelText("Email")).toHaveValue("viewer@driftwise.dev"));
    expect(screen.getByLabelText("Password")).toHaveValue("driftwise");
  });
});
