import { API_BASE_URL } from "@/lib/env";
import { STORAGE_KEYS } from "@/lib/constants";
import type { ErrorEnvelope } from "./types";

/** API prefix from SPEC §7. System liveness endpoints (/healthz, /readyz, /metrics) live outside it. */
export const API_PREFIX = "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  /** Stable machine-readable code from the error envelope, e.g. `rate_limited` (SPEC §7). */
  readonly code: string;
  readonly details: Record<string, unknown>;
  /** Seconds until a retry may succeed (`Retry-After` on 429/503), or null. */
  readonly retryAfter: number | null;

  constructor(
    status: number,
    code: string,
    message: string,
    details: Record<string, unknown> = {},
    retryAfter: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.retryAfter = retryAfter;
  }

  get isUnauthorized(): boolean {
    return this.status === 401;
  }
  get isForbidden(): boolean {
    return this.status === 403;
  }
  get isNotFound(): boolean {
    return this.status === 404;
  }
  get isNetwork(): boolean {
    return this.status === 0;
  }
}

// --- token storage ---------------------------------------------------------

export const tokenStore = {
  get(): string | null {
    try {
      return localStorage.getItem(STORAGE_KEYS.token);
    } catch {
      return null;
    }
  },
  set(token: string): void {
    localStorage.setItem(STORAGE_KEYS.token, token);
  },
  clear(): void {
    localStorage.removeItem(STORAGE_KEYS.token);
  },
};

type UnauthorizedHandler = (error: ApiError) => void;
let onUnauthorized: UnauthorizedHandler | null = null;

/**
 * Registered by the AuthProvider: clears session state and redirects to /login. It receives the
 * 401 so the sign-in page can say why (expired vs revoked by a password change).
 */
export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  onUnauthorized = handler;
}

// --- request helpers -------------------------------------------------------

export type QueryParams = Record<string, string | number | boolean | null | undefined>;

export function buildUrl(path: string, params?: QueryParams, prefix = API_PREFIX): string {
  const url = `${API_BASE_URL}${prefix}${path}`;
  if (!params) return url;
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    search.set(k, String(v));
  }
  const qs = search.toString();
  return qs ? `${url}?${qs}` : url;
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  params?: QueryParams;
  signal?: AbortSignal;
  /** Override the /api/v1 prefix (e.g. "" for /healthz). */
  prefix?: string;
  /** Skip the global 401 handler (used by the login call itself). */
  skipAuthRedirect?: boolean;
  /** `Accept` header; JSON unless a stream is expected. */
  accept?: string;
}

/**
 * `Retry-After` as seconds: either delta-seconds ("299") or an HTTP date. Falls back to the
 * envelope's `details.retry_after` (the backend sends both).
 */
export function parseRetryAfter(
  header: string | null,
  details: Record<string, unknown> = {},
  now = Date.now(),
): number | null {
  if (header) {
    const trimmed = header.trim();
    if (/^\d+$/.test(trimmed)) return Number(trimmed);
    const at = Date.parse(trimmed);
    if (!Number.isNaN(at)) return Math.max(0, Math.ceil((at - now) / 1000));
  }
  const fromBody = details.retry_after;
  return typeof fromBody === "number" && Number.isFinite(fromBody) && fromBody >= 0
    ? Math.ceil(fromBody)
    : null;
}

async function parseError(res: Response): Promise<ApiError> {
  let code = `http_${res.status}`;
  let message = res.statusText || "Request failed";
  let details: Record<string, unknown> = {};
  try {
    const data = (await res.json()) as Partial<ErrorEnvelope> & { detail?: unknown };
    if (data.error) {
      code = data.error.code ?? code;
      message = data.error.message ?? message;
      details = data.error.details ?? {};
    } else if (typeof data.detail === "string") {
      message = data.detail;
    }
  } catch {
    // non-JSON body — keep defaults
  }
  return new ApiError(
    res.status,
    code,
    message,
    details,
    parseRetryAfter(res.headers.get("Retry-After"), details),
  );
}

/** Sends an authenticated request and returns the successful response; throws `ApiError` otherwise. */
export async function send(path: string, options: RequestOptions): Promise<Response> {
  const { method = "GET", body, params, signal, prefix, skipAuthRedirect } = options;
  const headers: Record<string, string> = { Accept: options.accept ?? "application/json" };
  const token = tokenStore.get();
  if (token) headers.Authorization = `Bearer ${token}`;

  let payload: BodyInit | undefined;
  if (body instanceof FormData) {
    payload = body;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }

  let res: Response;
  try {
    res = await fetch(buildUrl(path, params, prefix), { method, headers, body: payload, signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(
      0,
      "network_error",
      "Could not reach the Driftwise API. Check that the server is running.",
    );
  }

  if (!res.ok) {
    const error = await parseError(res);
    // A 401 for a token that has since been replaced (e.g. a request still in flight when the
    // password was changed and a fresh token stored) says nothing about the current session.
    if (error.isUnauthorized && !skipAuthRedirect && tokenStore.get() === token)
      onUnauthorized?.(error);
    throw error;
  }
  return res;
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const res = await send(path, options);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  if (!text) return undefined as T;
  const contentType = res.headers.get("content-type") ?? "";
  return (contentType.includes("json") ? JSON.parse(text) : text) as T;
}

/** Fetches a file with the session's token (a plain link can't send it) and saves it. */
export async function downloadFile(path: string, filename: string, params?: QueryParams) {
  const blob = await (await send(path, { params })).blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  // Not at once: some browsers read the address only after the click handler has returned.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export const http = {
  get: <T>(path: string, params?: QueryParams, opts?: Omit<RequestOptions, "params" | "method">) =>
    request<T>(path, { ...opts, params, method: "GET" }),
  post: <T>(path: string, body?: unknown, opts?: Omit<RequestOptions, "body" | "method">) =>
    request<T>(path, { ...opts, body, method: "POST" }),
  put: <T>(path: string, body?: unknown) => request<T>(path, { body, method: "PUT" }),
  patch: <T>(path: string, body?: unknown) => request<T>(path, { body, method: "PATCH" }),
  delete: <T = void>(path: string) => request<T>(path, { method: "DELETE" }),
};
