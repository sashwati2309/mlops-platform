import { http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/server";
import {
  ApiError,
  buildUrl,
  parseRetryAfter,
  request,
  setUnauthorizedHandler,
  tokenStore,
} from "./client";
import { api } from "./endpoints";
import { errorMessage } from "./errors";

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

  it("ignores a 401 for a token that was replaced while the request was in flight", async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    tokenStore.set("mock.1.revoked");
    server.use(
      http.get("*/api/v1/auth/me", async () => {
        // The password was changed meanwhile and a fresh token stored.
        tokenStore.set("mock.1.fresh");
        return HttpResponse.json(
          { error: { code: "token_revoked", message: "Token revoked" } },
          { status: 401 },
        );
      }),
    );
    await expect(api.me()).rejects.toMatchObject({ code: "token_revoked" });
    expect(handler).not.toHaveBeenCalled();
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

  it("passes the 401 to the unauthorized handler so it can tell revoked from expired", async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    tokenStore.set("mock.1.revoked");
    await expect(api.me()).rejects.toMatchObject({ status: 401, code: "token_revoked" });
    expect(handler).toHaveBeenCalledWith(expect.objectContaining({ code: "token_revoked" }));
    setUnauthorizedHandler(null);
  });

  it("reads Retry-After into ApiError.retryAfter", async () => {
    server.use(
      http.get("*/api/v1/busy", () =>
        HttpResponse.json(
          { error: { code: "rate_limited", message: "Slow down", details: {} } },
          { status: 429, headers: { "Retry-After": "42" } },
        ),
      ),
    );
    await expect(request("/busy")).rejects.toMatchObject({ code: "rate_limited", retryAfter: 42 });
  });
});

describe("parseRetryAfter", () => {
  it("accepts delta-seconds, HTTP dates and the envelope's retry_after", () => {
    const now = Date.parse("2026-12-18T14:20:00Z");
    expect(parseRetryAfter("299")).toBe(299);
    expect(parseRetryAfter("Fri, 18 Dec 2026 14:21:30 GMT", {}, now)).toBe(90);
    expect(parseRetryAfter("Fri, 18 Dec 2026 14:00:00 GMT", {}, now)).toBe(0);
    expect(parseRetryAfter(null, { retry_after: 12.2 })).toBe(13);
    expect(parseRetryAfter("soon", { retry_after: "x" })).toBeNull();
    expect(parseRetryAfter(null)).toBeNull();
  });
});
