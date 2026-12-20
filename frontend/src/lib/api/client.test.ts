import { http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/server";
import {
  ApiError,
  buildUrl,
  errorMessage,
  request,
  setUnauthorizedHandler,
  tokenStore,
} from "./client";
import { api } from "./endpoints";

describe("buildUrl", () => {
  it("prefixes the API path and drops empty params", () => {
    expect(buildUrl("/jobs", { model: "iris", status: undefined, limit: 10, q: "" })).toBe(
      "/api/v1/jobs?model=iris&limit=10",
    );
    expect(buildUrl("/healthz", undefined, "")).toBe("/healthz");
  });
});

describe("request", () => {
  it("sends the bearer token and parses JSON", async () => {
    tokenStore.set("mock.1.test");
    const me = await api.me();
    expect(me.email).toBe("admin@driftwise.dev");
  });

  it("parses the error envelope into ApiError", async () => {
    tokenStore.set("mock.1.test");
    const err = await api.getModel("does-not-exist").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(404);
    expect((err as ApiError).code).toBe("not_found");
    expect((err as ApiError).isNotFound).toBe(true);
  });

  it("calls the unauthorized handler on 401", async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    await expect(api.me()).rejects.toMatchObject({ status: 401 });
    expect(handler).toHaveBeenCalledTimes(1);
    setUnauthorizedHandler(null);
  });

  it("does not redirect on a failed login", async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    await expect(
      api.login({ email: "admin@driftwise.dev", password: "wrong" }),
    ).rejects.toMatchObject({ code: "invalid_credentials" });
    expect(handler).not.toHaveBeenCalled();
    setUnauthorizedHandler(null);
  });

  it("maps network failures to a friendly ApiError", async () => {
    server.use(http.get("*/api/v1/system/info", () => HttpResponse.error()));
    const err = await api.systemInfo().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).isNetwork).toBe(true);
    expect(errorMessage(err)).toMatch(/Could not reach/);
  });

  it("handles 204, non-JSON and non-envelope errors", async () => {
    server.use(
      http.get("*/api/v1/empty", () => new HttpResponse(null, { status: 204 })),
      http.get(
        "*/api/v1/text",
        () => new HttpResponse("hello", { headers: { "Content-Type": "text/plain" } }),
      ),
      http.get("*/api/v1/legacy", () =>
        HttpResponse.json({ detail: "Legacy failure" }, { status: 500 }),
      ),
    );
    expect(await request("/empty")).toBeUndefined();
    expect(await request("/text")).toBe("hello");
    await expect(request("/legacy")).rejects.toMatchObject({
      status: 500,
      message: "Legacy failure",
    });
  });

  it("describes unknown errors", () => {
    expect(errorMessage(new Error("boom"))).toBe("boom");
    expect(errorMessage("weird")).toBe("Something went wrong.");
  });
});
