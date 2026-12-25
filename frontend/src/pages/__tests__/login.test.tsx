import { screen, waitFor } from "@testing-library/react";
import { http } from "msw";
import { describe, expect, it } from "vitest";
import { tokenStore } from "@/lib/api/client";
import { mockErrorResponse } from "@/mocks/errors";
import { server } from "@/mocks/server";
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
    // Each tile says what the role can do.
    expect(await screen.findByRole("button", { name: /admin.*Full access/i })).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: /viewer/i }));
    await waitFor(() => expect(screen.getByLabelText("Email")).toHaveValue("viewer@driftwise.dev"));
    expect(screen.getByLabelText("Password")).toHaveValue("driftwise");
  });
});

describe("Login errors", () => {
  it("pauses sign-in with a Retry-After countdown after repeated failures", async () => {
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.type(screen.getByLabelText("Email"), "admin@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "nope");
    const submit = screen.getByRole("button", { name: /Sign in/ });
    // The mock throttles like the API: 5 failures, then 429 rate_limited + Retry-After.
    for (let i = 0; i < 5; i++) {
      await user.click(submit);
      await screen.findByText("Incorrect email or password.");
    }
    await user.click(submit);
    const alert = await screen.findByText(/Too many failed sign-in attempts/);
    expect(alert).toHaveTextContent(/try again in\s*\d:\d\d/i);
    const locked = screen.getByRole("button", { name: /Try again in \d:\d\d/ });
    expect(locked).toBeDisabled();
    expect(screen.queryByText("Incorrect email or password.")).not.toBeInTheDocument();
  });

  it("re-enables the form when the countdown runs out", async () => {
    server.use(
      http.post("*/api/v1/auth/login", () =>
        mockErrorResponse("rate_limited", {
          headers: { "Retry-After": "1" },
        }),
      ),
    );
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.type(screen.getByLabelText("Email"), "admin@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "driftwise");
    await user.click(screen.getByRole("button", { name: /Sign in/ }));
    expect(await screen.findByRole("button", { name: "Try again in 0:01" })).toBeDisabled();
    expect(await screen.findByRole("button", { name: /Sign in/ })).toBeEnabled();
    expect(screen.queryByText(/Too many failed/)).not.toBeInTheDocument();
  });

  it("shows friendly messages for other error codes", async () => {
    server.use(http.post("*/api/v1/auth/login", () => mockErrorResponse("internal_error")));
    const { user } = renderApp("/login", { as: null });
    await findHeading(/Sign in/);
    await user.type(screen.getByLabelText("Email"), "admin@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "driftwise");
    await user.click(screen.getByRole("button", { name: /Sign in/ }));
    expect(await screen.findByText(/unexpected error. Try again/)).toBeInTheDocument();
  });

  it("explains a session revoked by a password change", async () => {
    // A mock token ending in ".revoked" is answered with 401 token_revoked, like the API.
    localStorage.setItem("driftwise.token", "mock.1.revoked");
    const { router } = renderApp("/models", { as: null });
    expect(await findHeading(/Sign in/)).toBeInTheDocument();
    expect(router.state.location.search).toContain("expired=revoked");
    expect(screen.getByText(/Your password was changed/)).toBeInTheDocument();
  });
});
