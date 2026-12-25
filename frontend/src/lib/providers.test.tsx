import { QueryClient, useMutation } from "@tanstack/react-query";
import { act, render, renderHook, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { Providers } from "@/App";
import { server } from "@/mocks/server";
import { findHeading, renderApp } from "@/test/utils";
import { ApiError } from "./api/client";
import { invalidateAfterJob, isJobActive } from "./api/hooks";
import type { Job } from "./api/types";
import { createQueryClient } from "./query-client";
import { ThemeProvider, useTheme } from "./theme";

describe("auth session", () => {
  it("sends users with a stale token to /login with an expiry notice", async () => {
    // User 4 is deactivated, so /auth/me answers 401.
    localStorage.setItem("driftwise.token", "mock.4.stale");
    const { router } = renderApp("/jobs", { as: null });
    expect(await findHeading(/Sign in/)).toBeInTheDocument();
    expect(router.state.location.search).toContain("expired=1");
    expect(screen.getByText(/Your session expired/)).toBeInTheDocument();
  });

  it("redirects signed-in users away from /login", async () => {
    const { router } = renderApp("/login?next=/datasets", { as: "admin" });
    await findHeading("Datasets");
    expect(router.state.location.pathname).toBe("/datasets");
  });

  it("ignores unsafe next parameters", async () => {
    const { user, router } = renderApp("/login?next=//evil.example.com", { as: null });
    await findHeading(/Sign in/);
    await user.type(screen.getByLabelText("Email"), "admin@driftwise.dev");
    await user.type(screen.getByLabelText("Password"), "driftwise");
    await user.click(screen.getByRole("button", { name: /Sign in/ }));
    await findHeading("Overview");
    expect(router.state.location.pathname).toBe("/");
  });

  it("shows a recoverable error when the API is down", async () => {
    server.use(
      http.get("*/api/v1/overview", () =>
        HttpResponse.json(
          { error: { code: "internal", message: "Database unavailable" } },
          { status: 503 },
        ),
      ),
    );
    renderApp("/");
    expect(await screen.findByText("Database unavailable")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Try again/ })).toBeInTheDocument();
  });
});

describe("query client", () => {
  it("does not retry 4xx and toasts mutation errors without their own handler", async () => {
    const qc = createQueryClient({ test: true });
    const retry = qc.getDefaultOptions().queries!.retry as unknown;
    expect(retry).toBe(false);
    const prod = createQueryClient();
    const prodRetry = prod.getDefaultOptions().queries!.retry as (n: number, e: unknown) => boolean;
    expect(prodRetry(0, new ApiError(404, "not_found", "x"))).toBe(false);
    expect(prodRetry(0, new ApiError(503, "down", "x"))).toBe(true);
    expect(prodRetry(2, new ApiError(503, "down", "x"))).toBe(false);

    function Thrower() {
      const m = useMutation({
        mutationFn: async () => Promise.reject(new ApiError(409, "conflict", "Already exists")),
      });
      return (
        <button type="button" onClick={() => m.mutate()}>
          go
        </button>
      );
    }
    render(
      <Providers queryClient={qc}>
        <Thrower />
      </Providers>,
    );
    screen.getByRole("button", { name: "go" }).click();
    expect(await screen.findByText("Already exists")).toBeInTheDocument();
  });

  it("invalidates everything a finished job may have changed", () => {
    const qc = new QueryClient();
    const spy = vi.spyOn(qc, "invalidateQueries");
    invalidateAfterJob(qc, { model_name: "iris-classifier" } as Job);
    expect(spy).toHaveBeenCalledWith({ queryKey: ["models", "iris-classifier"] });
    expect(spy.mock.calls.length).toBeGreaterThanOrEqual(6);
    expect(isJobActive({ status: "running" })).toBe(true);
    expect(isJobActive({ status: "failed" })).toBe(false);
  });
});

describe("theme", () => {
  it("defaults to the system preference when nothing is stored", () => {
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    localStorage.removeItem("driftwise.theme");
    const { result } = renderHook(() => useTheme(), { wrapper: ThemeProvider });
    expect(result.current.theme).toBe("system");
    expect(result.current.resolvedTheme).toBe("light");
  });

  it("follows the system preference and persists explicit choices", async () => {
    const listeners: ((e: { matches: boolean }) => void)[] = [];
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: true,
      addEventListener: (_: string, cb: (e: { matches: boolean }) => void) => listeners.push(cb),
      removeEventListener: vi.fn(),
    }));
    localStorage.setItem("driftwise.theme", "system");
    const { result } = renderHook(() => useTheme(), { wrapper: ThemeProvider });
    expect(result.current.theme).toBe("system");
    expect(result.current.resolvedTheme).toBe("dark");
    act(() => listeners.forEach((l) => l({ matches: false })));
    await waitFor(() => expect(result.current.resolvedTheme).toBe("light"));
    act(() => result.current.toggleTheme());
    expect(result.current.theme).toBe("dark");
    expect(localStorage.getItem("driftwise.theme")).toBe("dark");
    act(() => result.current.setDensity("compact"));
    expect(document.documentElement.dataset.density).toBe("compact");
  });

  it("requires a provider", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    expect(() => renderHook(() => useTheme())).toThrow(/ThemeProvider/);
    spy.mockRestore();
  });
});
