/**
 * Backend error responses for the mock layer, worded like the real API (backend/src/driftwise),
 * so the console's error handling can be exercised in tests, mock mode and Playwright.
 *
 * - `mockErrorResponse(code)` builds the response the API would send for a code.
 * - `localStorage["driftwise.mock.fail"]` (mock mode only) forces failures: a JSON object mapping
 *   `"<METHOD> <path suffix>"` to an error code, e.g.
 *   `{"POST /predict": "untrusted_model", "POST /datasets": "too_many_rows"}`.
 */
import { HttpResponse } from "msw";

interface MockError {
  status: number;
  message: string;
  details?: Record<string, unknown>;
  headers?: Record<string, string>;
}

/** Retry-After the mock sends with `rate_limited` (the API's default window is 300 s). */
export const MOCK_RETRY_AFTER_S = 299;

export const MOCK_ERRORS: Readonly<Record<string, MockError>> = {
  rate_limited: {
    status: 429,
    message: "Too many failed sign-in attempts; try again later",
    details: { retry_after: MOCK_RETRY_AFTER_S },
    headers: { "Retry-After": String(MOCK_RETRY_AFTER_S) },
  },
  payload_too_large: { status: 413, message: "Request body is larger than 51 MB" },
  token_revoked: { status: 401, message: "Your password was changed; please sign in again" },
  token_expired: { status: 401, message: "Your session has expired" },
  api_key_expired: { status: 401, message: "This API key expired; create a new one" },
  session_required: {
    status: 403,
    message: "This endpoint requires a signed-in session; API keys cannot use it",
  },
  unsupported_file_type: {
    status: 422,
    message: "Only CSV files can be uploaded (got '.xlsx')",
    details: { allowed: [".csv", ".txt"] },
  },
  file_too_large: { status: 422, message: "File is larger than 50 MB" },
  too_many_rows: { status: 422, message: "At most 1,000,000 rows are supported per upload" },
  untrusted_model: {
    status: 500,
    message: "The model artifact failed Driftwise's integrity checks; see the server log",
  },
  registry_unavailable: { status: 503, message: "The model registry (MLflow) is unavailable" },
  internal_error: { status: 500, message: "An unexpected error occurred" },
};

export function mockErrorResponse(code: string, overrides: Partial<MockError> = {}): Response {
  const spec = { ...(MOCK_ERRORS[code] ?? MOCK_ERRORS.internal_error!), ...overrides };
  return HttpResponse.json(
    { error: { code, message: spec.message, details: spec.details ?? {} } },
    { status: spec.status, headers: spec.headers },
  );
}

const FAIL_KEY = "driftwise.mock.fail";

/** Error code forced for this request by `localStorage["driftwise.mock.fail"]`, if any. */
export function forcedFailure(request: Request): string | null {
  let rules: Record<string, string>;
  try {
    const raw = globalThis.localStorage?.getItem(FAIL_KEY);
    if (!raw) return null;
    rules = JSON.parse(raw) as Record<string, string>;
  } catch {
    return null;
  }
  const path = new URL(request.url).pathname;
  for (const [rule, code] of Object.entries(rules)) {
    const [method, suffix] = rule.split(" ", 2);
    if (method === request.method && suffix && path.endsWith(suffix)) return code;
  }
  return null;
}
