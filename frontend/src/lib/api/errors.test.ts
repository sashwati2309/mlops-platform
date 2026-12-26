import { describe, expect, it } from "vitest";
import { ApiError } from "./client";
import { describeError, ERROR_DESCRIBERS, errorMessage, formatWait } from "./errors";

const err = (
  status: number,
  code: string,
  message = "server text",
  retryAfter: number | null = null,
) => new ApiError(status, code, message, {}, retryAfter);

describe("describeError", () => {
  it("counts down Retry-After for rate limiting", () => {
    expect(describeError(err(429, "rate_limited", "Too many", 299))).toEqual({
      title: "Too many attempts",
      message: "Too many failed attempts. Try again in 4 min 59 s.",
    });
    expect(errorMessage(err(429, "rate_limited", "Too many"))).toBe(
      "Too many failed attempts. Wait a few minutes, then try again.",
    );
  });

  it("explains request and upload limits with the server's numbers", () => {
    expect(
      describeError(err(413, "payload_too_large", "Request body is larger than 51 MB")),
    ).toEqual({
      title: "Too large to send",
      message:
        "The server refused the request because it is too large (limit 51 MB). Upload a smaller file or a sample of the data.",
    });
    expect(errorMessage(err(413, "payload_too_large", "nope"))).not.toContain("limit");
    expect(errorMessage(err(422, "file_too_large", "File is larger than 50 MB"))).toBe(
      "This file is over the 50 MB upload limit. Upload a smaller CSV or a sample of the data.",
    );
    expect(errorMessage(err(422, "too_many_rows", "At most 1,000,000 rows are supported"))).toBe(
      "This file has more rows than one upload supports (at most 1,000,000). Split it into smaller files or upload a sample.",
    );
    expect(describeError(err(422, "unsupported_file_type", "Only CSV (got '.xlsx')")).message).toBe(
      "Only CSV files can be uploaded (.csv or .txt). Export the data as CSV and try again.",
    );
  });

  it("covers session, integrity and availability codes", () => {
    expect(describeError(err(401, "token_revoked")).title).toBe("Signed out");
    expect(errorMessage(err(401, "token_revoked"))).toMatch(/password was changed/);
    expect(errorMessage(err(401, "token_expired"))).toMatch(/session expired/);
    expect(describeError(err(500, "untrusted_model")).title).toBe("Model failed integrity checks");
    expect(errorMessage(err(500, "untrusted_model"))).toMatch(/API log/);
    expect(describeError(err(503, "registry_unavailable")).title).toBe(
      "Model registry unavailable",
    );
    expect(errorMessage(err(0, "network_error"))).toMatch(/Could not reach the Driftwise API/);
    expect(errorMessage(err(403, "account_disabled"))).toMatch(/workspace admin/);
  });

  it("keeps the server's specific wording where it carries the detail", () => {
    const e = err(422, "schema_mismatch", "Missing columns: petal_width");
    expect(describeError(e)).toEqual({
      title: "Columns don't match the model",
      message: "Missing columns: petal_width",
    });
    expect(describeError(err(403, "forbidden", "This action requires the editor role"))).toEqual({
      title: "Not allowed",
      message: "This action requires the editor role",
    });
  });

  it("explains session-only routes, wrong passwords and datasets still in use", () => {
    expect(describeError(err(403, "session_required", "API keys cannot do this"))).toEqual({
      title: "Sign in to do this",
      message:
        "API keys can't manage API keys, users, alert channels or passwords. Sign in to the console with your account and try again.",
    });
    expect(describeError(err(400, "invalid_password")).title).toBe("Current password is incorrect");
    expect(
      describeError(err(409, "dataset_in_use", "Dataset 7 is the reference of iris-classifier")),
    ).toEqual({
      title: "Dataset in use",
      message: "Dataset 7 is the reference of iris-classifier",
    });
  });

  it("falls back to the HTTP status for unknown codes", () => {
    expect(describeError(err(401, "weird"))).toMatchObject({ title: "Session ended" });
    expect(describeError(err(404, "weird", "Gone"))).toEqual({
      title: "Not found",
      message: "Gone",
    });
    expect(describeError(err(409, "weird")).title).toBe("Conflict");
    expect(describeError(err(413, "weird")).title).toBe("Too large to send");
    expect(describeError(err(429, "weird", "x", 5)).message).toMatch(/5 s/);
    expect(describeError(err(503, "weird", "Database unavailable"))).toEqual({
      title: "Server error",
      message: "Database unavailable",
    });
    expect(describeError(err(400, "weird")).title).toBe("Request failed");
  });

  it("describes non-API errors", () => {
    expect(describeError(new Error("boom"))).toEqual({
      title: "Something went wrong",
      message: "boom",
    });
    expect(errorMessage("weird")).toBe("Something went wrong.");
  });

  it("gives every mapped code a title and a message", () => {
    for (const [code, describe] of Object.entries(ERROR_DESCRIBERS)) {
      const d = describe(err(400, code, "x"));
      expect(d.title, code).toBeTruthy();
      expect(d.message, code).toBeTruthy();
    }
  });
});

describe("formatWait", () => {
  it("formats seconds, minutes and hours", () => {
    expect(formatWait(0)).toBe("0 s");
    expect(formatWait(44.2)).toBe("45 s");
    expect(formatWait(60)).toBe("1 min");
    expect(formatWait(299)).toBe("4 min 59 s");
    expect(formatWait(3600)).toBe("1 h");
    expect(formatWait(3720)).toBe("1 h 2 min");
  });
});
