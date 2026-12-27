/**
 * MSW request handlers for every endpoint in SPEC §7, backed by the in-memory MockDb.
 * Shared by the browser worker (mock/demo mode, Playwright) and the Node server (Vitest).
 */
import {
  delay,
  http,
  HttpResponse,
  type DefaultBodyType,
  type HttpResponseResolver,
  type PathParams,
} from "msw";
import type * as T from "@/lib/api/types";
import { UPLOAD_LIMITS } from "@/lib/constants";
import { isKnownEventFilter } from "@/lib/event-types";
import { checkUploadFile, parseCsvPreview } from "@/pages/datasets/csv";
import type { DatasetDef } from "./data/datasets";
import {
  cannedAnswer,
  insightsResponse,
  modelNotes,
  overviewNotes,
  pieces,
  reportNotes,
  sseStream,
} from "./ai";
import { APP_VERSION, getDb, type AlertChannelRec, type MockDb } from "./db";
import { forcedFailure, MOCK_RETRY_AFTER_S, mockErrorResponse } from "./errors";
import { keepBusy, liveSnapshot } from "./live";
import { rngFor } from "./prng";

const API = "*/api/v1";

type Ctx = { db: MockDb; user: T.User; request: Request; params: PathParams };

/** How the request authenticated: a console session (JWT) or an `X-API-Key`. */
type Via = "session" | "api_key";

/**
 * Routes the API only accepts from a signed-in session, never from an API key (W4 contract §2): a
 * leaked key must not be able to mint more keys, manage users or change a password.
 */
const SESSION_ONLY =
  /\/api\/v1\/(api-keys|users|alert-channels|auth\/password|ai\/settings|ai\/usage|assistant)(\/|$)/;

/** Write routes open to `predict` keys (`@predict_access` in the API); other writes need `full`. */
const PREDICT_ROUTES = /\/(predict|feedback|explain|batch-predictions)$/;
const ACCESS_RANK: Record<T.ApiKeyAccess, number> = { read: 0, predict: 1, full: 2 };

function error(
  status: number,
  code: string,
  message: string,
  details: Record<string, unknown> = {},
  headers?: Record<string, string>,
) {
  return HttpResponse.json({ error: { code, message, details } }, { status, headers });
}

const modelArchived = (name: string) =>
  error(409, "model_archived", `Model '${name}' is archived. Restore it first.`);

const notFound = (what: string) => error(404, "not_found", `${what} not found.`);

/**
 * `mock.<userId>.<random>[.<tokenVersion>]`. A password change bumps the user's `tokenVersion`, so
 * every older token is revoked — like the API's `password_changed_at` check.
 */
function tokenFor(userId: number, version = 0) {
  const base = `mock.${userId}.${rngFor("tok", userId, version).hex(24)}`;
  return version ? `${base}.${version}` : base;
}

/**
 * Test hook mirroring the API's 401 codes: a mock token whose last part is `expired` or `revoked`
 * (e.g. `mock.1.revoked`) is answered like an expired JWT or one issued before a password change.
 */
function tokenProblem(request: Request): Response | null {
  const auth = request.headers.get("authorization") ?? "";
  if (!auth.startsWith("Bearer mock.")) return null;
  const last = auth.split(".").at(-1);
  if (last === "revoked") return mockErrorResponse("token_revoked");
  if (last === "expired") return mockErrorResponse("token_expired");
  return null;
}

/** A bearer token issued before the user's last password change. */
function revokedByPasswordChange(db: MockDb, request: Request): boolean {
  const auth = request.headers.get("authorization") ?? "";
  if (!auth.startsWith("Bearer mock.")) return false;
  const parts = auth.slice(7).split(".");
  const user = db.users.find((u) => u.id === Number(parts[1]));
  const version = Number(parts[3] ?? 0) || 0;
  return !!user && version < (user.tokenVersion ?? 0);
}

function currentUser(
  db: MockDb,
  request: Request,
): { user: T.User; via: Via; access?: T.ApiKeyAccess } | null {
  const auth = request.headers.get("authorization");
  if (auth?.startsWith("Bearer ")) {
    const parts = auth.slice(7).split(".");
    const id = Number(parts[1]);
    const user = db.users.find((u) => u.id === id && u.is_active);
    if (parts[0] === "mock" && user) return { user: stripPassword(user), via: "session" };
    return null;
  }
  const key = request.headers.get("x-api-key");
  if (key) {
    const rec = db.apiKeys.find((k) => k.key === key && !k.revoked_at);
    if (rec) {
      rec.last_used_at = new Date().toISOString();
      const user = db.users.find((u) => u.id === rec.userId);
      return user ? { user: stripPassword(user), via: "api_key", access: rec.access } : null;
    }
  }
  return null;
}

function expiredKey(db: MockDb, request: Request): boolean {
  const key = request.headers.get("x-api-key");
  const rec = key && db.apiKeys.find((k) => k.key === key && !k.revoked_at);
  return !!rec && !!rec.expires_at && Date.parse(rec.expires_at) <= Date.now();
}

function accessProblem(request: Request, access: T.ApiKeyAccess): Response | null {
  const path = new URL(request.url).pathname;
  const needed: T.ApiKeyAccess =
    request.method === "GET" ? "read" : PREDICT_ROUTES.test(path) ? "predict" : "full";
  if (ACCESS_RANK[access] >= ACCESS_RANK[needed]) return null;
  return error(
    403,
    "insufficient_scope",
    `This action needs an API key with ${needed} access; this key has ${access}`,
    { required_access: needed, key_access: access },
  );
}

function stripPassword(u: T.User & { password?: string; tokenVersion?: number }): T.User {
  const { password: _p, tokenVersion: _v, ...rest } = u;
  return rest;
}

function publicChannel({ url: _u, ...rest }: AlertChannelRec): T.AlertChannel {
  return rest;
}

function urlHint(url: string) {
  const { protocol, host, pathname, search } = new URL(url);
  return `${protocol}//${host}/…${(pathname + search).length > 8 ? url.slice(-4) : ""}`;
}

/** The checks of the API that the console can run into (it has more, see `services/alerts.py`). */
function channelProblem(body: T.UpdateAlertChannelRequest): Response | null {
  const fields: Record<string, string> = {};
  if (body.name !== undefined && !body.name.trim()) fields.name = "must not be empty";
  if (body.url !== undefined && !(/^https?:\/\//.test(body.url) && URL.canParse(body.url))) {
    fields.url = "must start with http:// or https://";
  }
  const unknown = (body.event_types ?? []).filter((t) => !isKnownEventFilter(t));
  if (unknown.length) fields.event_types = `unknown: ${unknown.join(", ")}`;
  const problems = Object.entries(fields);
  if (!problems.length) return null;
  return error(
    422,
    "invalid_alert_channel",
    `Invalid alert channel: ${problems.map((p) => p.join(" ")).join("; ")}`,
    { fields },
  );
}

function channelEvent(
  db: MockDb,
  rec: AlertChannelRec,
  action: "created" | "updated" | "deleted",
  actor: string,
  message: string,
) {
  db.addEvent({
    type: `alert_channel.${action}`,
    severity: "info",
    model_name: null,
    title: `Alert channel '${rec.name}' ${action}`,
    message,
    payload: { alert_channel_id: rec.id },
    actor,
  });
}

const ROLE_RANK: Record<T.Role, number> = { viewer: 0, editor: 1, admin: 2 };

/** Login throttling, same defaults as the API (`LOGIN_MAX_ATTEMPTS`, `LOGIN_WINDOW_SECONDS`). */
const LOGIN_MAX_ATTEMPTS = 5;
const LOGIN_WINDOW_S = 300;

/** Realistic latency in the browser; instant in tests. */
async function networkDelay() {
  if (import.meta.env.MODE === "test") return;
  await delay(90 + Math.random() * 220);
}

/**
 * Wrap a resolver with auth + role checks and the job engine tick.
 * `role: null` = public endpoint.
 */
function route<P extends PathParams = PathParams, B extends DefaultBodyType = DefaultBodyType>(
  role: T.Role | null,
  resolver: (ctx: Ctx & { params: P; body: B }) => Response | Promise<Response>,
): HttpResponseResolver<P, B> {
  return async ({ request, params }) => {
    await networkDelay();
    const forced = forcedFailure(request);
    if (forced) return mockErrorResponse(forced);
    const db = getDb();
    db.tick();
    let user: T.User | null = null;
    if (role !== null) {
      const problem = tokenProblem(request);
      if (problem) return problem;
      if (expiredKey(db, request)) return mockErrorResponse("api_key_expired");
      if (revokedByPasswordChange(db, request)) return mockErrorResponse("token_revoked");
      const auth = currentUser(db, request);
      if (!auth) return error(401, "unauthorized", "Authentication required. Sign in again.");
      user = auth.user;
      if (auth.via === "api_key" && SESSION_ONLY.test(new URL(request.url).pathname))
        return mockErrorResponse("session_required");
      const denied = auth.access && accessProblem(request, auth.access);
      if (denied) return denied;
      if (ROLE_RANK[user.role] < ROLE_RANK[role]) {
        return error(
          403,
          "forbidden",
          `This action requires the ${role} role (you are ${user.role}).`,
          { required_role: role },
        );
      }
    }
    let body = undefined as B;
    if (request.method !== "GET" && request.method !== "DELETE") {
      const ct = request.headers.get("content-type") ?? "";
      if (ct.includes("application/json")) body = (await request.json().catch(() => ({}))) as B;
    }
    return resolver({ db, user: user as T.User, request, params: params as P, body });
  };
}

function intParam(url: URL, key: string, fallback: number, max = 500) {
  const v = Number(url.searchParams.get(key));
  return Number.isFinite(v) && v > 0 ? Math.min(max, v) : fallback;
}

function paginate<X>(items: X[], url: URL): T.Paginated<X> {
  const limit = intParam(url, "limit", 50);
  const offset = Math.max(0, Number(url.searchParams.get("offset") ?? 0) || 0);
  return { items: items.slice(offset, offset + limit), total: items.length };
}

/** Like `require_feature` in the API. */
function featureOff(db: MockDb, key: T.FeatureKey): Response | null {
  const feature = db.features.find((f) => f.key === key);
  if (feature?.enabled) return null;
  return error(
    403,
    "feature_disabled",
    `${feature?.label ?? key} is switched off in this workspace`,
    { feature: key },
  );
}

/** The API's `schema_error` for rows with missing or non-numeric features. */
function badRow(def: DatasetDef, rows: Record<string, unknown>[]): Response | null {
  const names = def.features.map((f) => f.name);
  for (const [i, row] of rows.entries()) {
    const missing = names.filter((n) => row[n] === undefined || row[n] === null);
    const nonNumeric = names.filter((n) => row[n] !== undefined && typeof row[n] !== "number");
    if (missing.length || nonNumeric.length)
      return error(422, "schema_error", `Row ${i} does not match the model's schema.`, {
        row: i,
        missing,
        non_numeric: nonNumeric,
      });
  }
  return null;
}

/** A shorter version of the document the API writes (`services/model_cards.py`). */
function cardMarkdown(card: T.ModelCard): string {
  const missing = "not recorded";
  return [
    `# Model card: ${card.display_name} v${card.version}`,
    ...[
      ["Purpose", card.text.purpose || card.description],
      ["Intended use", card.text.intended_use],
      ["Known limits", card.text.limitations],
      ["Algorithm", card.algorithm],
      [
        "Scores on held-back data",
        Object.entries(card.metrics)
          .map(([k, v]) => `- ${k}: ${v.toFixed(4)}`)
          .join("\n"),
      ],
      ["Gate decision", card.gate?.message],
    ].map(([title, text]) => `## ${title}\n\n${text || missing}`),
    "",
  ].join("\n\n");
}

const NAME_RE = /^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$/;

export const handlers = [
  // --- system (public) -------------------------------------------------------
  http.get(
    "*/healthz",
    route(null, () => HttpResponse.json({ status: "ok" })),
  ),
  http.get(
    "*/readyz",
    route(null, () =>
      HttpResponse.json({ status: "ready", components: { database: "up", mlflow: "up" } }),
    ),
  ),
  http.get(
    "*/metrics",
    route(null, ({ db }) => {
      const lines = [
        "# HELP driftwise_predictions_total Predictions served",
        "# TYPE driftwise_predictions_total counter",
        ...db.models.map(
          (m) => `driftwise_predictions_total{model="${m.name}"} ${db.predictions24h(m)}`,
        ),
        "# HELP driftwise_drift_share Latest dataset drift share",
        "# TYPE driftwise_drift_share gauge",
        ...db.models.map(
          (m) => `driftwise_drift_share{model="${m.name}"} ${db.summary(m).drift_share ?? 0}`,
        ),
      ];
      return new HttpResponse(lines.join("\n") + "\n", {
        headers: { "Content-Type": "text/plain; version=0.0.4" },
      });
    }),
  ),
  http.get(
    `${API}/system/info`,
    route(null, () =>
      HttpResponse.json<T.SystemInfo>({
        app_name: "Driftwise",
        version: APP_VERSION,
        environment: "demo",
        demo_mode: true,
        mlflow_ui_url: "http://localhost:5000",
        object_store_console_url: "http://localhost:9001/rustfs/console/",
        max_upload_mb: UPLOAD_LIMITS.maxMb,
      }),
    ),
  ),
  http.get(
    `${API}/system/notebooks`,
    route(
      "viewer",
      ({ db }) =>
        featureOff(db, "notebooks") ?? HttpResponse.json<T.NotebookLink>({ url: db.notebookUrl }),
    ),
  ),
  http.get(
    `${API}/system/features`,
    route("viewer", ({ db }) => HttpResponse.json(db.features)),
  ),
  http.patch(
    `${API}/system/features/:key`,
    route<PathParams, { enabled: boolean }>("admin", ({ db, params, body, user }) => {
      const f = db.features.find((x) => x.key === params.key);
      if (!f) return error(404, "not_found", `Feature '${String(params.key)}' not found`);
      if (f.locked)
        return error(
          409,
          "feature_locked",
          `${f.label} is fixed by the server setting DRIFTWISE_FEATURES`,
        );
      if (f.enabled !== body.enabled) {
        Object.assign(f, {
          enabled: body.enabled,
          updated_at: new Date().toISOString(),
          updated_by: user.email,
        });
        db.addEvent({
          type: "feature.changed",
          severity: "info",
          model_name: null,
          title: `${f.label} switched ${f.enabled ? "on" : "off"}`,
          message: "",
          payload: { feature: f.key, enabled: f.enabled },
          actor: user.email,
        });
      }
      return HttpResponse.json(f);
    }),
  ),
  http.get(
    `${API}/system/health`,
    route("viewer", ({ db }) => {
      const running = db.jobs.find((j) => j.status === "running");
      const queued = db.jobs.filter((j) => j.status === "queued").length;
      return HttpResponse.json<T.SystemHealth>({
        status: "healthy",
        version: APP_VERSION,
        uptime_s: Math.round((Date.now() - db.bootMs) / 1000) + 3 * 86400 + 4 * 3600,
        components: {
          database: { status: "up", latency_ms: 1.3, detail: "PostgreSQL 16.6 · pool 3/20" },
          mlflow: { status: "up", latency_ms: 8.7, detail: "MLflow 3.7 · registry reachable" },
          worker: {
            status: "up",
            latency_ms: null,
            detail: running
              ? `Running job #${running.id}${queued ? ` · ${queued} queued` : ""}`
              : "Idle · heartbeat 2s ago",
          },
        },
      });
    }),
  ),

  // --- auth & users ----------------------------------------------------------
  http.post(
    `${API}/auth/login`,
    route<PathParams, T.LoginRequest>(null, ({ db, body }) => {
      // Like the API: after LOGIN_MAX_ATTEMPTS (5) failures for an email within the 300 s
      // window, answer 429 rate_limited with Retry-After until the oldest failure expires.
      const email = String(body?.email ?? "").toLowerCase();
      const now = Date.now();
      const failures = (db.loginFailures[email] ?? []).filter(
        (t) => now - t < LOGIN_WINDOW_S * 1000,
      );
      if (failures.length >= LOGIN_MAX_ATTEMPTS) {
        const retryAfter = Math.min(
          MOCK_RETRY_AFTER_S,
          Math.ceil((failures[0]! + LOGIN_WINDOW_S * 1000 - now) / 1000),
        );
        return mockErrorResponse("rate_limited", {
          details: { retry_after: retryAfter },
          headers: { "Retry-After": String(retryAfter) },
        });
      }
      const user = db.users.find((u) => u.email.toLowerCase() === email);
      if (!user || body.password !== user.password) {
        db.loginFailures[email] = [...failures, now];
        return error(401, "invalid_credentials", "Incorrect email or password.");
      }
      delete db.loginFailures[email];
      if (!user.is_active)
        return error(403, "inactive_user", "This account has been deactivated. Contact an admin.");
      user.last_login_at = new Date().toISOString();
      return HttpResponse.json<T.LoginResponse>({
        access_token: tokenFor(user.id, user.tokenVersion),
        token_type: "bearer",
        expires_in: 720 * 60,
        user: stripPassword(user),
      });
    }),
  ),
  http.get(
    `${API}/auth/me`,
    route("viewer", ({ user }) => HttpResponse.json(user)),
  ),
  http.post(
    `${API}/auth/password`,
    route<PathParams, Partial<T.ChangePasswordRequest>>("viewer", ({ db, body, user }) => {
      const rec = db.users.find((u) => u.id === user.id)!;
      const next = String(body?.new_password ?? "");
      if (body?.current_password !== rec.password)
        return error(400, "invalid_password", "Current password is incorrect.");
      if (next.length < 8)
        return error(422, "validation_error", "Password must be at least 8 characters.", {
          field: "new_password",
        });
      if (next === rec.password)
        return error(
          422,
          "validation_error",
          "The new password must differ from the current one.",
          {
            field: "new_password",
          },
        );
      rec.password = next;
      rec.tokenVersion = (rec.tokenVersion ?? 0) + 1;
      return HttpResponse.json<T.LoginResponse>({
        access_token: tokenFor(rec.id, rec.tokenVersion),
        token_type: "bearer",
        expires_in: 720 * 60,
        user: stripPassword(rec),
      });
    }),
  ),
  http.get(
    `${API}/users`,
    route("admin", ({ db }) => HttpResponse.json(db.users.map(stripPassword))),
  ),
  http.post(
    `${API}/users`,
    route<PathParams, T.CreateUserRequest>("admin", ({ db, body, user }) => {
      if (!body?.email?.includes("@"))
        return error(422, "validation_error", "A valid email is required.", { field: "email" });
      if (db.users.some((u) => u.email.toLowerCase() === body.email.toLowerCase()))
        return error(409, "conflict", "A user with this email already exists.");
      if (!body.password || body.password.length < 8)
        return error(422, "validation_error", "Password must be at least 8 characters.", {
          field: "password",
        });
      const rec = {
        id: Math.max(...db.users.map((u) => u.id)) + 1,
        email: body.email,
        name: body.name || body.email.split("@")[0]!,
        role: body.role ?? "viewer",
        is_active: true,
        created_at: new Date().toISOString(),
        last_login_at: null,
        password: body.password,
      };
      db.users.push(rec);
      db.addEvent({
        type: "user.created",
        severity: "info",
        model_name: null,
        title: "User created",
        message: `${rec.name} (${rec.role}) was added to the workspace.`,
        payload: { user_id: rec.id },
        actor: user.email,
      });
      return HttpResponse.json(stripPassword(rec), { status: 201 });
    }),
  ),
  http.patch(
    `${API}/users/:id`,
    route<{ id: string }, T.UpdateUserRequest>("admin", ({ db, params, body, user }) => {
      const rec = db.users.find((u) => u.id === Number(params.id));
      if (!rec) return notFound("User");
      if (
        rec.id === user.id &&
        ((body.role && body.role !== "admin") || body.is_active === false)
      ) {
        return error(409, "conflict", "You can't demote or deactivate your own account.");
      }
      Object.assign(rec, {
        ...(body.name !== undefined && { name: body.name }),
        ...(body.role && { role: body.role }),
        ...(body.is_active !== undefined && { is_active: body.is_active }),
        ...(body.password && {
          password: body.password,
          // An admin reset revokes that user's existing sessions.
          tokenVersion: (rec.tokenVersion ?? 0) + 1,
        }),
      });
      return HttpResponse.json(stripPassword(rec));
    }),
  ),
  http.delete(
    `${API}/users/:id`,
    route<{ id: string }>("admin", ({ db, params, user }) => {
      const id = Number(params.id);
      if (id === user.id) return error(409, "conflict", "You can't delete your own account.");
      const idx = db.users.findIndex((u) => u.id === id);
      if (idx < 0) return notFound("User");
      db.users.splice(idx, 1);
      return new HttpResponse(null, { status: 204 });
    }),
  ),
  http.get(
    `${API}/api-keys`,
    route("editor", ({ db, user }) => {
      const keys = db.apiKeys.filter((k) => user.role === "admin" || k.userId === user.id);
      return HttpResponse.json(keys.map(({ key: _k, userId: _u, ...rest }) => rest));
    }),
  ),
  http.post(
    `${API}/api-keys`,
    route<PathParams, Partial<T.CreateApiKeyRequest>>("editor", ({ db, body, user }) => {
      const name = String(body?.name ?? "").trim();
      if (!name) return error(422, "validation_error", "Name is required.", { field: "name" });
      const r = rngFor("newkey", name, Date.now());
      const key = `dw_${r.hex(40)}`;
      const rec = {
        id: Math.max(0, ...db.apiKeys.map((k) => k.id)) + 1,
        name,
        prefix: key.slice(0, 8),
        created_at: new Date().toISOString(),
        last_used_at: null,
        revoked_at: null,
        access: body.access ?? "full",
        expires_at: body.expires_in_days
          ? new Date(Date.now() + body.expires_in_days * 86_400_000).toISOString()
          : null,
        user_email: user.email,
        key,
        userId: user.id,
      };
      db.apiKeys.push(rec);
      db.addEvent({
        type: "api_key.created",
        severity: "info",
        model_name: null,
        title: "API key created",
        message: `${name} (${rec.prefix}…) for ${user.email}`,
        payload: { api_key_id: rec.id },
        actor: user.email,
      });
      const { userId: _u, ...out } = rec;
      return HttpResponse.json<T.ApiKeyCreated>(out, { status: 201 });
    }),
  ),
  http.delete(
    `${API}/api-keys/:id`,
    route<{ id: string }>("editor", ({ db, params, user }) => {
      const rec = db.apiKeys.find((k) => k.id === Number(params.id));
      if (!rec || (user.role !== "admin" && rec.userId !== user.id)) return notFound("API key");
      rec.revoked_at ??= new Date().toISOString();
      db.addEvent({
        type: "api_key.revoked",
        severity: "warning",
        model_name: null,
        title: "API key revoked",
        message: `${rec.name} (${rec.prefix}…) revoked`,
        payload: { api_key_id: rec.id },
        actor: user.email,
      });
      return new HttpResponse(null, { status: 204 });
    }),
  ),

  // --- alert channels ----------------------------------------------------------
  http.get(
    `${API}/alert-channels`,
    route("admin", ({ db }) => HttpResponse.json(db.alertChannels.map(publicChannel))),
  ),
  http.post(
    `${API}/alert-channels`,
    route<PathParams, T.CreateAlertChannelRequest>("admin", ({ db, body, user }) => {
      const invalid = channelProblem(body);
      if (invalid) return invalid;
      const now = new Date().toISOString();
      const rec: AlertChannelRec = {
        id: Math.max(0, ...db.alertChannels.map((c) => c.id)) + 1,
        name: body.name.trim(),
        kind: body.kind ?? "webhook",
        url: body.url,
        url_hint: urlHint(body.url),
        has_secret: !!body.secret,
        min_severity: body.min_severity ?? "warning",
        event_types: [...(body.event_types ?? [])].sort(),
        enabled: body.enabled ?? true,
        created_by: user.email,
        created_at: now,
        updated_at: now,
        last_success_at: null,
        last_error: null,
        last_error_at: null,
      };
      db.alertChannels.push(rec);
      channelEvent(db, rec, "created", user.email, `${rec.kind} · ${rec.url_hint}`);
      return HttpResponse.json(publicChannel(rec), { status: 201 });
    }),
  ),
  http.patch(
    `${API}/alert-channels/:id`,
    route<{ id: string }, T.UpdateAlertChannelRequest>("admin", ({ db, params, body, user }) => {
      const rec = db.alertChannels.find((c) => c.id === Number(params.id));
      if (!rec) return notFound("Alert channel");
      const invalid = channelProblem(body);
      if (invalid) return invalid;
      const { secret, url, ...rest } = body;
      Object.assign(rec, rest, { updated_at: new Date().toISOString() });
      if (url !== undefined) Object.assign(rec, { url, url_hint: urlHint(url) });
      if (secret !== undefined) rec.has_secret = secret !== "";
      if (url !== undefined || secret !== undefined) {
        Object.assign(rec, { last_error: null, last_error_at: null });
      }
      channelEvent(db, rec, "updated", user.email, Object.keys(body).sort().join(", "));
      return HttpResponse.json(publicChannel(rec));
    }),
  ),
  http.delete(
    `${API}/alert-channels/:id`,
    route<{ id: string }>("admin", ({ db, params, user }) => {
      const rec = db.alertChannels.find((c) => c.id === Number(params.id));
      if (!rec) return notFound("Alert channel");
      db.alertChannels = db.alertChannels.filter((c) => c !== rec);
      channelEvent(db, rec, "deleted", user.email, "");
      return new HttpResponse(null, { status: 204 });
    }),
  ),
  http.post(
    `${API}/alert-channels/:id/test`,
    route<{ id: string }>("admin", ({ db, params }) => {
      const rec = db.alertChannels.find((c) => c.id === Number(params.id));
      if (!rec) return notFound("Alert channel");
      // Nothing leaves the browser: a URL with "fail" in it plays an endpoint that is gone.
      const failure = /fail/.test(rec.url) ? "HTTP 404" : null;
      const now = new Date().toISOString();
      rec.last_error = failure;
      if (failure) rec.last_error_at = now;
      else Object.assign(rec, { last_success_at: now, last_error_at: null });
      return HttpResponse.json<T.AlertTestResult>({ ok: !failure, error: failure });
    }),
  ),

  // --- overview --------------------------------------------------------------
  http.get(
    `${API}/overview`,
    route("viewer", ({ db }) => HttpResponse.json(db.overview())),
  ),

  http.get(
    `${API}/live`,
    route("viewer", ({ db, request }) => {
      if (!db.features.some((f) => ["live", "system_map"].includes(f.key) && f.enabled))
        return error(403, "feature_disabled", "Live page is switched off in this workspace", {
          feature: "live",
        });
      const model = new URL(request.url).searchParams.get("model") || undefined;
      if (model && !db.model(model)) return notFound(`Model '${model}'`);
      if (import.meta.env.MODE !== "test") keepBusy(db);
      return HttpResponse.json(liveSnapshot(db, model));
    }),
  ),

  // --- models & versions -----------------------------------------------------
  http.get(
    `${API}/models`,
    route("viewer", ({ db, request }) => {
      const archived = new URL(request.url).searchParams.get("archived") === "true";
      const rows = db.models.filter((m) => (m.archivedMs !== null) === archived);
      return HttpResponse.json(rows.map((m) => db.summary(m)));
    }),
  ),
  http.post(
    `${API}/models`,
    route<PathParams, T.CreateModelRequest>("editor", ({ db, body, user }) => {
      if (!body?.name || !NAME_RE.test(body.name)) {
        return error(
          422,
          "validation_error",
          "Name must be 3–64 lowercase letters, digits or hyphens.",
          { field: "name" },
        );
      }
      if (db.model(body.name))
        return error(409, "conflict", `A model named '${body.name}' already exists.`);
      let upload: Parameters<MockDb["createModel"]>[2];
      let ignored: string[] | undefined;
      const uploadId = /^dataset:(\d+)$/.exec(body.dataset ?? "")?.[1];
      if (uploadId) {
        const ds = db.datasets.find((d) => d.id === Number(uploadId));
        if (!ds) return notFound(`Dataset #${uploadId}`);
        const learnt = db.defFromUpload(ds, body.target);
        if ("error" in learnt)
          return error(422, "validation_error", learnt.error, { field: "dataset" });
        upload = { dataset: ds, def: learnt.def };
        ignored = learnt.ignored;
        ds.ignored_columns = ignored;
      } else if (!["iris", "wine", "breast_cancer"].includes(body.dataset)) {
        return error(422, "invalid_dataset", `Unknown dataset '${body.dataset}'.`, {
          allowed: ["iris", "wine", "breast_cancer", "dataset:<id>"],
        });
      }
      const m = db.createModel(body, user.email, upload);
      let initialJob: number | null = null;
      if (body.train_now !== false) {
        initialJob = db.enqueue({
          type: "train",
          model: m,
          params: { algorithm: body.algorithm ?? "random_forest", include_feedback: false },
          createdBy: user.email,
          trigger: "manual",
        }).id;
      }
      return HttpResponse.json<T.ModelDetail>(
        {
          ...db.detail(m),
          initial_job_id: initialJob,
          ...(ignored !== undefined && { ignored_columns: ignored }),
        },
        { status: 201 },
      );
    }),
  ),
  http.get(
    `${API}/models/:name`,
    route<{ name: string }>("viewer", ({ db, params }) => {
      const m = db.model(params.name);
      return m ? HttpResponse.json(db.detail(m)) : notFound(`Model '${params.name}'`);
    }),
  ),
  http.patch(
    `${API}/models/:name`,
    route<{ name: string }, T.UpdateModelRequest>("editor", ({ db, params, body }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (body.display_name !== undefined) m.displayName = body.display_name;
      if (body.description !== undefined) m.description = body.description;
      m.updatedMs = Date.now();
      return HttpResponse.json(db.detail(m));
    }),
  ),
  http.post(
    `${API}/models/:name/archive`,
    route<{ name: string }>("editor", ({ db, params, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const busy = db.jobs.find(
        (j) => j.model_name === m.name && ["queued", "running"].includes(j.status),
      );
      if (busy && m.archivedMs === null)
        return error(
          409,
          "model_busy",
          `Job #${busy.id} of this model is still ${busy.status}. Wait for it or cancel it, then archive the model.`,
        );
      db.setArchived(m, true, user.email);
      return HttpResponse.json(db.detail(m));
    }),
  ),
  http.post(
    `${API}/models/:name/restore`,
    route<{ name: string }>("editor", ({ db, params, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      db.setArchived(m, false, user.email);
      return HttpResponse.json(db.detail(m));
    }),
  ),
  http.get(
    `${API}/models/:name/versions`,
    route<{ name: string }>("viewer", ({ db, params }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      return HttpResponse.json([...m.versions].reverse().map((v) => db.version(m, v)));
    }),
  ),
  http.get(
    `${API}/models/:name/versions/:v`,
    route<{ name: string; v: string }>("viewer", ({ db, params }) => {
      const m = db.model(params.name);
      const v = m?.versions.find((x) => x.version === Number(params.v));
      if (!m || !v) return notFound(`Version ${params.v} of '${params.name}'`);
      return HttpResponse.json(db.version(m, v, true));
    }),
  ),
  // --- shadow tests (X-09) ------------------------------------------------------
  http.get(
    `${API}/models/:name/shadow-tests`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const off = featureOff(db, "shadow");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const url = new URL(request.url);
      const version = Number(url.searchParams.get("version") ?? 0);
      const status = url.searchParams.get("status");
      const items = db.shadowTests
        .filter((t) => t.modelName === m.name)
        .map((t) => db.shadowTest(t))
        .filter((t) => (!version || t.version === version) && (!status || t.status === status))
        .sort((a, b) => b.id - a.id);
      return HttpResponse.json(paginate(items, url));
    }),
  ),
  http.post(
    `${API}/models/:name/shadow-tests`,
    route<{ name: string }, T.ShadowTestCreate>("editor", ({ db, params, body, user }) => {
      const off = featureOff(db, "shadow");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      if (!(body.sample_rate > 0 && body.sample_rate <= 1))
        return error(422, "validation_error", "sample_rate must be above 0 and at most 1.");
      if (body.max_requests != null && !(body.max_requests >= 1))
        return error(422, "validation_error", "max_requests must be at least 1.");
      if (body.ends_at && Date.parse(body.ends_at) <= Date.now())
        return error(422, "invalid_shadow_test", "ends_at must be in the future");
      const v = m.versions.find((x) => x.version === body.version);
      if (!v) return notFound(`Version ${body.version} of '${m.name}'`);
      const champion = m.versions.find((x) => x.aliases.includes("champion"));
      if (!champion)
        return error(409, "no_champion", `Model '${m.name}' has no champion to compare with`);
      if (champion.version === v.version)
        return error(
          409,
          "shadow_is_champion",
          `v${v.version} is the champion; shadow-test another version`,
        );
      const running = db.runningShadow(m);
      if (running)
        return error(
          409,
          "shadow_running",
          `Shadow test #${running.id} of v${running.version} is still running; stop it first`,
          { test_id: running.id },
        );
      const rec = db.startShadow(m, body, user.email);
      return HttpResponse.json(db.shadowTest(rec), { status: 201 });
    }),
  ),
  http.get(
    `${API}/models/:name/shadow-tests/:id`,
    route<{ name: string; id: string }>("viewer", ({ db, params }) => {
      const off = featureOff(db, "shadow");
      if (off) return off;
      const rec = db.shadowTests.find(
        (t) => t.modelName === params.name && t.id === Number(params.id),
      );
      if (!rec) return notFound(`Shadow test ${params.id} of '${params.name}'`);
      return HttpResponse.json(db.shadowTest(rec));
    }),
  ),
  http.post(
    `${API}/models/:name/shadow-tests/:id/stop`,
    route<{ name: string; id: string }>("editor", ({ db, params, user }) => {
      const off = featureOff(db, "shadow");
      if (off) return off;
      const rec = db.shadowTests.find(
        (t) => t.modelName === params.name && t.id === Number(params.id),
      );
      if (!rec) return notFound(`Shadow test ${params.id} of '${params.name}'`);
      if (rec.status !== "running")
        return error(409, "shadow_not_running", `Shadow test #${rec.id} is already ${rec.status}`);
      db.finishShadow(rec, "manual", user.email);
      return HttpResponse.json(db.shadowTest(rec));
    }),
  ),
  http.get(
    `${API}/models/:name/shadow-tests/:id/rows`,
    route<{ name: string; id: string }>("viewer", ({ db, params, request }) => {
      const off = featureOff(db, "shadow");
      if (off) return off;
      const rec = db.shadowTests.find(
        (t) => t.modelName === params.name && t.id === Number(params.id),
      );
      if (!rec) return notFound(`Shadow test ${params.id} of '${params.name}'`);
      const url = new URL(request.url);
      const rows = db.shadowRowList(rec, url.searchParams.get("disagreements") === "true");
      return HttpResponse.json(paginate(rows, url));
    }),
  ),
  http.get(
    `${API}/models/:name/versions/:v/card`,
    route<{ name: string; v: string }>("viewer", ({ db, params, request }) => {
      const off = featureOff(db, "model_cards");
      if (off) return off;
      const m = db.model(params.name);
      const v = m?.versions.find((x) => x.version === Number(params.v));
      if (!m || !v) return notFound(`Version ${params.v} of '${params.name}'`);
      const card = db.card(m, v);
      if (new URL(request.url).searchParams.get("format") !== "md") return HttpResponse.json(card);
      return new HttpResponse(cardMarkdown(card), {
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Content-Disposition": `attachment; filename="${m.name}-v${v.version}-card.md"`,
        },
      });
    }),
  ),
  http.get(
    `${API}/models/:name/lineage`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const off = featureOff(db, "lineage");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const raw = new URL(request.url).searchParams.get("version");
      const version = raw === null ? undefined : Number(raw);
      if (version !== undefined && !m.versions.some((v) => v.version === version))
        return notFound(`Version ${raw} of '${m.name}'`);
      return HttpResponse.json(db.lineage(m, version));
    }),
  ),
  http.put(
    `${API}/models/:name/card`,
    route<{ name: string }, Partial<T.ModelCardTexts>>("editor", ({ db, params, body, user }) => {
      const off = featureOff(db, "model_cards");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const fields = (["purpose", "intended_use", "limitations"] as const).filter(
        (f) => body?.[f] !== undefined && body[f] !== m.card[f],
      );
      if (fields.length) {
        for (const f of fields) m.card[f] = body[f]!.trim();
        m.card.updated_at = new Date().toISOString();
        m.card.updated_by = user.email;
        db.addEvent({
          type: "model.card_updated",
          severity: "info",
          model_name: m.name,
          title: `Model card of ${m.displayName} edited`,
          message: "",
          payload: { fields },
          actor: user.email,
        });
      }
      return HttpResponse.json(m.card);
    }),
  ),
  http.post(
    `${API}/models/:name/versions/:v/promote`,
    route<{ name: string; v: string }, T.PromoteRequest>("editor", ({ db, params, body, user }) => {
      const m = db.model(params.name);
      const v = m?.versions.find((x) => x.version === Number(params.v));
      if (!m || !v) return notFound(`Version ${params.v} of '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      if (v.status === "rejected" && !body?.reason) {
        return error(422, "reason_required", "Promoting a rejected version requires a reason.", {
          field: "reason",
        });
      }
      return HttpResponse.json(
        db.version(m, db.promote(m, v.version, user.email, body?.reason ?? null)),
      );
    }),
  ),
  http.post(
    `${API}/models/:name/rollback`,
    route<{ name: string }, T.RollbackRequest>("editor", ({ db, params, body, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const v = db.rollback(m, body?.version, user.email, body?.reason ?? null);
      if (!v) return error(409, "no_previous", "There is no previous champion to roll back to.");
      return HttpResponse.json(db.version(m, v));
    }),
  ),
  http.get(
    `${API}/models/:name/compare`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const wanted = (new URL(request.url).searchParams.get("versions") ?? "")
        .split(",")
        .map(Number)
        .filter(Boolean);
      const versions = wanted
        .map((n) => m.versions.find((v) => v.version === n))
        .filter((v): v is NonNullable<typeof v> => !!v);
      if (versions.length < 2)
        return error(
          422,
          "validation_error",
          "Pass at least two existing versions, e.g. ?versions=3,4.",
        );
      return HttpResponse.json<T.CompareResponse>({
        versions: versions.map((v) => db.version(m, v, true)),
      });
    }),
  ),

  // --- experiments & runs ----------------------------------------------------
  http.get(
    `${API}/experiments`,
    route("viewer", ({ db }) => HttpResponse.json(db.experiments())),
  ),
  http.get(
    `${API}/runs`,
    route("viewer", ({ db, request }) => {
      const url = new URL(request.url);
      const model = url.searchParams.get("model");
      const exp = url.searchParams.get("experiment_id");
      const limit = intParam(url, "limit", 100);
      const runs = db.runs
        .filter((r) => (!model || r.model_name === model) && (!exp || r.experiment_id === exp))
        .sort((a, b) => b.startMs - a.startMs)
        .slice(0, limit)
        .map((r) => db.run(r));
      return HttpResponse.json(runs);
    }),
  ),
  http.get(
    `${API}/runs/:runId`,
    route<{ runId: string }>("viewer", ({ db, params }) => {
      const r = db.runs.find((x) => x.run_id === params.runId);
      return r ? HttpResponse.json(db.run(r, true)) : notFound("Run");
    }),
  ),

  // --- jobs ------------------------------------------------------------------
  http.get(
    `${API}/jobs`,
    route("viewer", ({ db, request }) => {
      const url = new URL(request.url);
      const model = url.searchParams.get("model");
      const status = url.searchParams.get("status");
      const type = url.searchParams.get("type");
      const items = db.jobs
        .filter(
          (j) =>
            (!model || j.model_name === model) &&
            (!status || j.status === status) &&
            (!type || j.type === type),
        )
        .sort((a, b) => b.createdMs - a.createdMs)
        .map((j) => db.job(j));
      return HttpResponse.json(paginate(items, url));
    }),
  ),
  http.post(
    `${API}/jobs`,
    route<PathParams, T.CreateJobRequest>("editor", ({ db, body, user }) => {
      const valid: T.LaunchableJobType[] = [
        "train",
        "drift_check",
        "retrain_pipeline",
        "simulate_traffic",
        "seed_demo",
        "accuracy_check",
        "tune",
      ];
      if (!body || !valid.includes(body.type))
        return error(422, "validation_error", "Unknown job type.", { field: "type" });
      if (body.type === "accuracy_check") {
        const off = featureOff(db, "accuracy_alerts");
        if (off) return off;
      }
      if (body.type === "tune") {
        const off = featureOff(db, "tuning");
        if (off) return off;
        const p = (body.params ?? {}) as T.TuneJobParams;
        const bad =
          (p.algorithms !== undefined && !p.algorithms.length) ||
          (p.max_trials !== undefined && (p.max_trials < 1 || p.max_trials > 20)) ||
          (p.time_budget_s !== undefined && (p.time_budget_s < 10 || p.time_budget_s > 3600));
        if (bad) return error(422, "invalid_params", "Invalid params for a tune job");
      }
      const m = db.model(body.model_name);
      if (!m) return notFound(`Model '${body.model_name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      if (body.type === "simulate_traffic") {
        const p = body.params as T.SimulateTrafficJobParams;
        if (p.drift !== undefined && (p.drift < 0 || p.drift > 1))
          return error(422, "validation_error", "drift must be between 0 and 1.", {
            field: "params.drift",
          });
      }
      const job = db.enqueue({
        type: body.type,
        model: m,
        params: body.params ?? {},
        createdBy: user.email,
        trigger: "manual",
      });
      return HttpResponse.json(db.job(job), { status: 201 });
    }),
  ),
  http.get(
    `${API}/jobs/:id`,
    route<{ id: string }>("viewer", ({ db, params }) => {
      const j = db.jobs.find((x) => x.id === Number(params.id));
      return j ? HttpResponse.json(db.job(j)) : notFound(`Job #${params.id}`);
    }),
  ),
  http.post(
    `${API}/jobs/:id/cancel`,
    route<{ id: string }>("editor", ({ db, params }) => {
      const existing = db.jobs.find((x) => x.id === Number(params.id));
      if (!existing) return notFound(`Job #${params.id}`);
      if (!["queued", "running"].includes(existing.status))
        return error(409, "conflict", `Job #${existing.id} already ${existing.status}.`);
      return HttpResponse.json(db.job(db.cancelJob(existing.id)!));
    }),
  ),

  // --- serving, predictions & feedback --------------------------------------
  http.post(
    `${API}/models/:name/predict`,
    route<{ name: string }, T.PredictRequest>("editor", ({ db, params, body, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const champ = m.versions.find((v) => v.aliases.includes("champion"));
      if (!champ)
        return error(
          409,
          "no_champion",
          `Model '${m.name}' has no champion version yet. Train and promote one first.`,
        );
      const instances = body?.instances ?? [];
      if (!instances.length)
        return error(422, "validation_error", "instances must contain at least one row.");
      const invalid = badRow(m.def, instances);
      if (invalid) return invalid;
      const names = m.def.features.map((f) => f.name);
      const source: T.PredictionSource = request.headers.get("x-api-key") ? "api" : "ui";
      const started = performance.now();
      const preds = instances.map((row) =>
        db.predictOne(m, Object.fromEntries(names.map((n) => [n, row[n]!])), source),
      );
      const latency = Math.max(
        preds.reduce((a, p) => a + p.latency_ms, 0) / preds.length,
        performance.now() - started,
      );
      return HttpResponse.json<T.PredictResponse>({
        model_name: m.name,
        model_version: champ.version,
        predictions: preds.map((p) => ({
          id: p.id,
          prediction: p.prediction,
          class_index: p.class_index,
          probabilities: body.return_probabilities === false ? null : p.probabilities,
        })),
        latency_ms: Math.round(latency * 100) / 100,
      });
    }),
  ),
  http.post(
    `${API}/batch-predictions`,
    route("editor", async ({ db, request, user }) => {
      const off = featureOff(db, "batch_scoring");
      if (off) return off;
      const form = await request.formData();
      const file = form.get("file") as File | null;
      const m = db.model(String(form.get("model_name")));
      if (!file) return error(422, "validation_error", "A CSV file is required.");
      if (!m) return notFound(`Model '${String(form.get("model_name"))}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const wanted = Number(form.get("version") ?? 0);
      const v = m.versions.find((x) =>
        wanted ? x.version === wanted : x.aliases.includes("champion"),
      );
      if (!v && wanted) return notFound(`Version ${wanted} of '${m.name}'`);
      if (!v) return error(409, "no_champion", `Model '${m.name}' has no champion version yet.`);
      const problem = checkUploadFile(file);
      if (problem) return error(422, "invalid_csv", problem);
      const { columns, rows } = parseCsvPreview(await file.text(), Infinity);
      const missing = m.def.features.map((f) => f.name).filter((f) => !columns.includes(f));
      if (missing.length)
        return error(
          422,
          "schema_mismatch",
          `The CSV does not match the model schema: missing columns: ${missing.join(", ")}`,
          { missing },
        );
      if (!rows.length) return error(422, "empty_file", "The CSV has no data rows");
      const id = crypto.randomUUID();
      db.batchFiles.set(id, { columns, rows });
      const job = db.enqueue({
        type: "batch_predict",
        model: m,
        params: { file: id, filename: file.name, n_rows: rows.length, version: v.version },
        createdBy: user.email,
        trigger: "manual",
      });
      return HttpResponse.json(db.job(job), { status: 201 });
    }),
  ),
  http.get(
    `${API}/batch-predictions/:id/download`,
    route<{ id: string }>("editor", ({ db, params }) => {
      const off = featureOff(db, "batch_scoring");
      if (off) return off;
      const job = db.jobs.find((j) => j.id === Number(params.id) && j.type === "batch_predict");
      if (!job) return notFound(`Batch prediction #${params.id}`);
      if (job.status !== "succeeded")
        return error(409, "result_not_ready", `Job ${job.id} has no result (it is ${job.status})`);
      const p = job.params as T.BatchPredictJobParams;
      return new HttpResponse(db.batchResults.get(p.file), {
        headers: { "Content-Type": "text/csv; charset=utf-8" },
      });
    }),
  ),
  http.post(
    `${API}/models/:name/explain`,
    route<{ name: string }, T.ExplainRequest>("editor", ({ db, params, body }) => {
      const off = featureOff(db, "explanations");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const v = m.versions.find((x) =>
        body?.version ? x.version === body.version : x.aliases.includes("champion"),
      );
      if (!v && body?.version) return notFound(`Version ${body.version} of '${m.name}'`);
      if (!v) return error(409, "no_champion", `Model '${m.name}' has no champion version yet.`);
      const invalid = badRow(m.def, [body!.instance]);
      return invalid ?? HttpResponse.json(db.explain(m, body!.instance, v.version));
    }),
  ),
  http.get(
    `${API}/models/:name/predictions`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const url = new URL(request.url);
      const labeledRaw = url.searchParams.get("labeled");
      const labeled = labeledRaw === null || labeledRaw === "" ? undefined : labeledRaw === "true";
      return HttpResponse.json(
        db.predictions(m, {
          limit: intParam(url, "limit", 50),
          offset: Math.max(0, Number(url.searchParams.get("offset") ?? 0) || 0),
          labeled,
        }),
      );
    }),
  ),
  http.post(
    `${API}/predictions/:id/feedback`,
    route<{ id: string }, T.FeedbackRequest>("editor", ({ db, params, body }) => {
      try {
        const p = db.feedback(params.id, String(body?.label ?? ""));
        return p ? HttpResponse.json(p) : notFound("Prediction");
      } catch (e) {
        return error(422, "validation_error", (e as Error).message, { field: "label" });
      }
    }),
  ),
  http.post(
    `${API}/models/:name/feedback`,
    route<{ name: string }, T.BatchFeedbackRequest>("editor", ({ db, params, body }) => {
      if (!db.model(params.name)) return notFound(`Model '${params.name}'`);
      let updated = 0;
      for (const item of body?.items ?? []) {
        try {
          if (db.feedback(item.prediction_id, item.label)) updated++;
        } catch {
          /* skip invalid label */
        }
      }
      return HttpResponse.json({ updated });
    }),
  ),
  http.get(
    `${API}/models/:name/traffic`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const url = new URL(request.url);
      return HttpResponse.json(
        db.traffic(
          m,
          intParam(url, "hours", 24, 24 * 14),
          intParam(url, "bucket_minutes", 60, 1440),
        ),
      );
    }),
  ),
  http.get(
    `${API}/models/:name/performance`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      return HttpResponse.json(db.performance(m, intParam(new URL(request.url), "days", 14, 90)));
    }),
  ),

  // --- monitoring ------------------------------------------------------------
  http.get(
    `${API}/models/:name/accuracy`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const off = featureOff(db, "accuracy_alerts");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      return HttpResponse.json(
        db.accuracyStatus(m, intParam(new URL(request.url), "days", 14, 365)),
      );
    }),
  ),
  http.get(
    `${API}/models/:name/drift/reports`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const limit = intParam(new URL(request.url), "limit", 50);
      return HttpResponse.json(
        db.reports
          .filter((r) => r.model === m.name)
          .reverse()
          .slice(0, limit)
          .map((r) => db.reportSummary(r)),
      );
    }),
  ),
  http.get(
    `${API}/drift/reports/:id`,
    route<{ id: string }>("viewer", ({ db, params }) => {
      const r = db.reports.find((x) => x.id === Number(params.id));
      return r ? HttpResponse.json(db.report(r)) : notFound(`Drift report #${params.id}`);
    }),
  ),
  http.post(
    `${API}/models/:name/drift/check`,
    route<{ name: string }, T.DriftCheckJobParams>("editor", ({ db, params, body, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const job = db.enqueue({
        type: "drift_check",
        model: m,
        params: body ?? {},
        createdBy: user.email,
        trigger: "manual",
      });
      return HttpResponse.json(db.job(job), { status: 201 });
    }),
  ),
  http.post(
    `${API}/models/:name/demo-story`,
    route<{ name: string }, T.DemoStoryRequest>("editor", ({ db, params, body, user }) => {
      const off = featureOff(db, "simulate_drift");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      if (m.archivedMs !== null) return modelArchived(m.name);
      const n = body?.n ?? 600;
      const drift = body?.drift ?? 0.7;
      const features = [...new Set(body?.drift_features ?? [])];
      if (!Number.isInteger(n) || n < 1 || n > 5000 || drift < 0.1 || drift > 1)
        return error(422, "validation_error", "Request validation failed");
      const unknown = features.filter((f) => !m.def.features.some((d) => d.name === f));
      if (unknown.length)
        return error(422, "invalid_params", "Unknown drift features", { unknown });
      const active = db.jobs.find(
        (j) =>
          j.model_name === m.name &&
          j.type === "demo_story" &&
          (j.status === "queued" || j.status === "running"),
      );
      if (active)
        return error(
          409,
          "demo_story_running",
          `A demo story for ${m.displayName} is already running (job ${active.id})`,
          { job_id: active.id },
        );
      const wait = db.demoStoryCooldownLeft(m);
      if (wait)
        return HttpResponse.json(
          {
            error: {
              code: "demo_story_cooldown",
              message: `A demo story ran for ${m.displayName} a moment ago; try again in ${wait} s`,
              details: { retry_after: wait },
            },
          },
          { status: 429, headers: { "Retry-After": String(wait) } },
        );
      if (!m.versions.some((v) => v.aliases.includes("champion")))
        return error(409, "no_champion", `Model '${m.name}' has no champion yet`);
      const job = db.enqueue({
        type: "demo_story",
        model: m,
        params: { n, drift, drift_features: features, retrain: body?.retrain ?? true },
        createdBy: user.email,
        trigger: "manual",
      });
      db.addEvent({
        type: "demo.started",
        severity: "info",
        model_name: m.name,
        title: `Simulated drift started for ${m.displayName}`,
        message: `${n} made-up requests with drift ${Math.round(drift * 100)}%${
          features.length ? ` on ${features.join(", ")}` : " on every input"
        }. Nothing here comes from real users.`,
        payload: { job_id: job.id, simulated: true, n, drift },
        actor: user.email,
      });
      return HttpResponse.json(db.demoStory(m), { status: 202 });
    }),
  ),
  http.get(
    `${API}/models/:name/demo-story`,
    route<{ name: string }>("viewer", ({ db, params }) => {
      const off = featureOff(db, "simulate_drift");
      if (off) return off;
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      // `null` until a story ran: not an error, like the real API.
      return HttpResponse.json(db.demoStory(m));
    }),
  ),
  http.get(
    `${API}/models/:name/drift/timeline`,
    route<{ name: string }>("viewer", ({ db, params, request }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const days = intParam(new URL(request.url), "days", 30, 365);
      const cutoff = Date.now() - days * 86_400_000;
      return HttpResponse.json<T.DriftTimelinePoint[]>(
        db.reports
          .filter((r) => r.model === m.name && r.t >= cutoff)
          .map((r) => ({
            report_id: r.id,
            created_at: new Date(r.t).toISOString(),
            drift_share: r.share,
            dataset_drift: r.datasetDrift,
            features: Object.fromEntries(r.features.map((f) => [f.feature, f.psi])),
          })),
      );
    }),
  ),
  http.get(
    `${API}/monitoring/summary`,
    route("viewer", ({ db }) => {
      return HttpResponse.json<T.MonitoringSummaryRow[]>(
        db.models
          .filter((m) => m.archivedMs === null)
          .map((m) => {
            const s = db.summary(m);
            const last = db.reports.filter((r) => r.model === m.name).at(-1);
            return {
              model_name: m.name,
              display_name: m.displayName,
              drift_status: s.drift_status,
              drift_share: s.drift_share,
              last_check_at: s.last_drift_check_at,
              n_drifted: last?.nDrifted ?? 0,
              n_features: m.def.features.length,
            };
          }),
      );
    }),
  ),

  // --- datasets --------------------------------------------------------------
  http.get(
    `${API}/datasets`,
    route("viewer", ({ db, request }) => {
      const model = new URL(request.url).searchParams.get("model");
      return HttpResponse.json(
        db.datasets
          .filter((d) => !model || d.model_name === model)
          .sort((a, b) => b.createdMs - a.createdMs)
          .map(publicDataset),
      );
    }),
  ),
  http.post(
    `${API}/datasets`,
    route("editor", async ({ db, request, user }) => {
      const form = await request.formData();
      const file = form.get("file");
      const name = String(form.get("name") ?? "").trim();
      const modelName = (form.get("model_name") as string | null) || null;
      const kind = ((form.get("kind") as string | null) || "upload") as T.DatasetKind;
      // Duck-typed: the File class differs between browsers, undici and jsdom.
      if (!file || typeof file === "string" || typeof (file as Blob).text !== "function") {
        return error(422, "validation_error", "A CSV file is required.", { field: "file" });
      }
      if (!name) return error(422, "validation_error", "Name is required.", { field: "name" });
      // Same limits as the API (services/datasets.py): extension allow-list, size, row count.
      const fileName = (file as File).name ?? "upload.csv";
      const ext = /\.[^./\\]+$/.exec(fileName)?.[0].toLowerCase() ?? "";
      if (!UPLOAD_LIMITS.extensions.includes(ext) && ext !== "")
        return mockErrorResponse("unsupported_file_type", {
          message: `Only CSV files can be uploaded (got '${ext}')`,
        });
      if ((file as Blob).size > UPLOAD_LIMITS.maxMb * 1024 * 1024)
        return mockErrorResponse("file_too_large", {
          message: `File is larger than ${UPLOAD_LIMITS.maxMb} MB`,
        });
      const csv = await (file as Blob).text();
      if (csv.split(/\r?\n/).filter((l) => l.trim()).length - 1 > UPLOAD_LIMITS.maxRows)
        return mockErrorResponse("too_many_rows");
      const header = (csv.split(/\r?\n/)[0] ?? "")
        .split(",")
        .map((c) => c.trim().replace(/^"|"$/g, ""));
      if (header.length < 2)
        return error(422, "invalid_csv", "The file has no header row or only one column.");
      if (modelName) {
        const m = db.model(modelName);
        if (!m) return notFound(`Model '${modelName}'`);
        const missing = m.def.features.map((f) => f.name).filter((f) => !header.includes(f));
        if (missing.length)
          return error(
            422,
            "schema_error",
            `CSV is missing ${missing.length} required column(s) for ${modelName}.`,
            { missing },
          );
      }
      const ds = db.uploadDataset({
        name,
        model_name: modelName,
        kind,
        csv,
        createdBy: user.email,
      });
      if (ds.model_name && kind !== "reference" && db.featureOn("data_checks")) db.checkDataset(ds); // a first look for the dataset page, as the API does
      return HttpResponse.json(publicDataset(ds), { status: 201 });
    }),
  ),
  http.get(
    `${API}/datasets/:id`,
    route<{ id: string }>("viewer", ({ db, params }) => {
      const ds = db.datasets.find((d) => d.id === Number(params.id));
      if (!ds) return notFound(`Dataset #${params.id}`);
      return HttpResponse.json<T.DatasetDetail>({
        ...publicDataset(ds),
        profile: db.datasetProfile(ds),
        preview: db.datasetRows(ds).slice(0, 50),
        checks: db.featureOn("data_checks") ? (ds.checks ?? null) : null,
      });
    }),
  ),
  http.post(
    `${API}/datasets/:id/checks`,
    route<{ id: string }>("editor", ({ db, params }) => {
      const off = featureOff(db, "data_checks");
      if (off) return off;
      const ds = db.datasets.find((d) => d.id === Number(params.id));
      if (!ds) return notFound(`Dataset #${params.id}`);
      const report = db.checkDataset(ds);
      if (report === "no_model")
        return error(
          409,
          "no_model",
          "This dataset belongs to no model, so there is no reference to check it against",
        );
      if (report === "no_reference")
        return error(409, "no_reference", "The model has no reference dataset to check against");
      return HttpResponse.json(report);
    }),
  ),
  http.delete(
    `${API}/datasets/:id`,
    route<{ id: string }>("admin", ({ db, params, user }) => {
      const idx = db.datasets.findIndex((d) => d.id === Number(params.id));
      if (idx < 0) return notFound(`Dataset #${params.id}`);
      const ds = db.datasets[idx]!;
      const users = db.models.filter((m) => m.referenceDatasetId === ds.id).map((m) => m.name);
      if (users.length)
        return error(
          409,
          "dataset_in_use",
          `Dataset '${ds.name}' is the reference dataset of ${users.join(", ")}; set another reference first.`,
          { models: users },
        );
      db.datasets.splice(idx, 1);
      db.addEvent({
        type: "dataset.deleted",
        severity: "info",
        model_name: ds.model_name,
        title: "Dataset deleted",
        message: `${ds.name} (${ds.n_rows.toLocaleString("en-US")} rows) was deleted.`,
        payload: { dataset_id: ds.id },
        actor: user.email,
      });
      return new HttpResponse(null, { status: 204 });
    }),
  ),
  http.post(
    `${API}/models/:name/reference`,
    route<{ name: string }, { dataset_id: number }>("editor", ({ db, params, body, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const ds = db.datasets.find((d) => d.id === Number(body?.dataset_id));
      if (!ds) return notFound("Dataset");
      const missing = m.def.features.map((f) => f.name).filter((f) => !ds.columns.includes(f));
      if (missing.length)
        return error(
          422,
          "schema_error",
          `Dataset is missing ${missing.length} column(s) required by ${m.name}.`,
          { missing },
        );
      m.referenceDatasetId = ds.id;
      ds.model_name ??= m.name;
      db.addEvent({
        type: "reference.changed",
        severity: "info",
        model_name: m.name,
        title: "Reference dataset changed",
        message: `Drift is now measured against ${ds.name} (${ds.n_rows.toLocaleString("en-US")} rows).`,
        payload: { dataset_id: ds.id },
        actor: user.email,
      });
      return HttpResponse.json(db.detail(m));
    }),
  ),

  // --- automation & activity -------------------------------------------------
  http.get(
    `${API}/models/:name/policy`,
    route<{ name: string }>("viewer", ({ db, params }) => {
      const m = db.model(params.name);
      return m ? HttpResponse.json(m.policy) : notFound(`Model '${params.name}'`);
    }),
  ),
  http.put(
    `${API}/models/:name/policy`,
    route<{ name: string }, T.PolicyUpdate>("editor", ({ db, params, body, user }) => {
      const m = db.model(params.name);
      if (!m) return notFound(`Model '${params.name}'`);
      const errs: Record<string, string> = {};
      if (body.drift_check_interval_minutes < 5)
        errs.drift_check_interval_minutes = "Must be at least 5 minutes.";
      if (body.window_hours < 1 || body.window_hours > 24 * 30)
        errs.window_hours = "Must be between 1 and 720 hours.";
      if (body.drift_share_threshold <= 0 || body.drift_share_threshold > 1)
        errs.drift_share_threshold = "Must be in (0, 1].";
      if (body.psi_threshold <= 0) errs.psi_threshold = "Must be positive.";
      if (
        body.guardrail_tolerance !== undefined &&
        (body.guardrail_tolerance < 0 || body.guardrail_tolerance > 1)
      )
        errs.guardrail_tolerance = "Must be between 0 and 1.";
      // Live accuracy rule (part `accuracy_alerts`), as `services/policies.py` checks it.
      const accuracyKeys = [
        "accuracy_enabled",
        "accuracy_floor",
        "accuracy_drop",
        "accuracy_window_hours",
        "accuracy_min_labels",
        "accuracy_action",
      ] as const;
      const current = m.policy as unknown as Record<string, unknown>;
      if (
        accuracyKeys.some((k) => body[k] !== undefined && body[k] !== current[k]) &&
        featureOff(db, "accuracy_alerts")
      )
        return featureOff(db, "accuracy_alerts")!;
      const { accuracy_floor: floor, accuracy_drop: drop } = body;
      if (floor != null && (floor < 0 || floor > 1))
        errs.accuracy_floor = "Must be between 0 and 1.";
      if (drop != null && (drop < 0 || drop > 0.5))
        errs.accuracy_drop = "Must be between 0 and 0.5.";
      const win = body.accuracy_window_hours;
      if (win !== undefined && (!Number.isInteger(win) || win < 1 || win > 2160))
        errs.accuracy_window_hours = "Must be between 1 and 2160.";
      const labels = body.accuracy_min_labels;
      if (labels !== undefined && (!Number.isInteger(labels) || labels < 1 || labels > 1_000_000))
        errs.accuracy_min_labels = "Must be between 1 and 1000000.";
      if (
        body.accuracy_action !== undefined &&
        !["alert", "retrain", "both"].includes(body.accuracy_action)
      )
        errs.accuracy_action = "Must be one of alert, retrain, both.";
      const nextFloor = floor === undefined ? m.policy.accuracy_floor : floor;
      const nextDrop = drop === undefined ? m.policy.accuracy_drop : drop;
      if (nextFloor === null && nextDrop === null && !errs.accuracy_floor)
        errs.accuracy_floor = "set an absolute floor, an allowed drop or both";
      if (
        body.data_check_policy !== undefined &&
        !["warn", "block"].includes(body.data_check_policy)
      )
        errs.data_check_policy = "must be one of warn, block";
      if (Object.keys(errs).length)
        return error(422, "validation_error", "Policy is invalid.", { fields: errs });
      const changed = Object.entries(body)
        .filter(
          ([k, v]) =>
            JSON.stringify((m.policy as unknown as Record<string, unknown>)[k]) !==
            JSON.stringify(v),
        )
        .map(([k]) => k);
      m.policy = {
        ...m.policy,
        ...body,
        model_name: m.name,
        updated_at: new Date().toISOString(),
        updated_by: user.email,
      };
      db.addEvent({
        type: "policy.updated",
        severity: "info",
        model_name: m.name,
        title: "Automation policy updated",
        message: changed.length ? `Changed: ${changed.join(", ")}.` : "Saved with no changes.",
        payload: { changed },
        actor: user.email,
      });
      return HttpResponse.json(m.policy);
    }),
  ),
  http.get(
    `${API}/events`,
    route("viewer", ({ db, request }) => {
      const url = new URL(request.url);
      const model = url.searchParams.get("model");
      const severity = url.searchParams.get("severity");
      const type = url.searchParams.get("type");
      const items = [...db.events]
        .reverse()
        .filter(
          (e) =>
            (!model || e.model_name === model) &&
            (!severity || e.severity === severity) &&
            (!type || e.type === type || e.type.startsWith(`${type}.`)),
        );
      return HttpResponse.json(paginate(items, url));
    }),
  ),

  // --- AI connection, insights and assistant (X-07) ---------------------------
  http.get(
    `${API}/ai/status`,
    route("viewer", ({ db }) => HttpResponse.json(db.ai.status())),
  ),
  http.get(
    `${API}/ai/settings`,
    route("admin", ({ db }) => HttpResponse.json(db.ai.view())),
  ),
  http.put(
    `${API}/ai/settings`,
    route<PathParams, T.AISettingsUpdate>("admin", ({ db, body, user }) => {
      const result = db.ai.draft(body ?? {}, user.email);
      if ("error" in result) {
        const [code, message, field] = result.error;
        return error(422, code, message, { field });
      }
      db.ai.settings = result.settings;
      db.addEvent({
        type: "ai.settings_changed",
        severity: "info",
        model_name: null,
        title: `AI connection changed: ${result.settings.provider}, ${result.settings.model}`,
        message: "",
        payload: { provider: result.settings.provider, model: result.settings.model },
        actor: user.email,
      });
      return HttpResponse.json(db.ai.view());
    }),
  ),
  http.delete(
    `${API}/ai/settings`,
    route("admin", ({ db, user }) => {
      if (db.ai.settings) {
        db.ai.settings = null;
        db.addEvent({
          type: "ai.disconnected",
          severity: "info",
          model_name: null,
          title: "AI connection removed",
          message: "",
          payload: {},
          actor: user.email,
        });
      }
      return new HttpResponse(null, { status: 204 });
    }),
  ),
  http.post(
    `${API}/ai/settings/test`,
    route<PathParams, T.AISettingsUpdate>("admin", ({ db, body, user }) => {
      const changes = body ?? {};
      const result = Object.keys(changes).length
        ? db.ai.draft(changes, user.email)
        : db.ai.settings
          ? { settings: db.ai.settings }
          : null;
      if (!result)
        return error(
          409,
          "ai_not_configured",
          "No AI service is connected. An admin can connect one under Settings, AI.",
        );
      if ("error" in result) {
        const [code, message, field] = result.error;
        return error(422, code, message, { field });
      }
      if (db.ai.limitReached) return aiLimit();
      // In the demo a key that contains "bad" is refused, everything else answers.
      if (changes.api_key?.includes("bad"))
        return HttpResponse.json<T.AITestResult>({
          ok: false,
          code: "ai_auth_failed",
          message: "The AI service refused the credentials",
          latency_ms: 180,
          tokens: 0,
        });
      db.ai.record("test", 30, 5);
      const label = db.ai.view().providers.find((p) => p.kind === result.settings.provider)!.label;
      return HttpResponse.json<T.AITestResult>({
        ok: true,
        code: null,
        message: `${label.split(" (")[0]} answered with ${result.settings.model}.`,
        latency_ms: 240,
        tokens: 35,
      });
    }),
  ),
  http.get(
    `${API}/ai/usage`,
    route("admin", ({ db }) => HttpResponse.json(db.ai.usageView())),
  ),
  http.get(
    `${API}/insights/overview`,
    route("viewer", ({ db }) => {
      const off = featureOff(db, "ai_insights");
      if (off) return off;
      return HttpResponse.json(insightsResponse(db, "overview", overviewNotes(db)));
    }),
  ),
  http.get(
    `${API}/insights/models/:name`,
    route<{ name: string }>("viewer", ({ db, params }) => {
      const off = featureOff(db, "ai_insights");
      if (off) return off;
      const notes = modelNotes(db, params.name);
      if (!notes) return notFound(`Model '${params.name}'`);
      return HttpResponse.json(insightsResponse(db, `model:${params.name}`, notes));
    }),
  ),
  http.get(
    `${API}/insights/drift-reports/:id`,
    route<{ id: string }>("viewer", ({ db, params }) => {
      const off = featureOff(db, "ai_insights");
      if (off) return off;
      const r = db.reports.find((x) => x.id === Number(params.id));
      if (!r) return notFound(`Drift report #${params.id}`);
      return HttpResponse.json(
        insightsResponse(db, `drift_report:${params.id}`, reportNotes(db.report(r))),
      );
    }),
  ),
  http.get(
    `${API}/assistant/conversations`,
    route("viewer", ({ db, user }) => {
      const off = featureOff(db, "ai_assistant");
      if (off) return off;
      return HttpResponse.json(db.ai.chatsOf(user.id));
    }),
  ),
  http.post(
    `${API}/assistant/conversations`,
    route<PathParams, { title?: string }>("viewer", ({ db, user, body }) => {
      const off = featureOff(db, "ai_assistant");
      if (off) return off;
      return HttpResponse.json(db.ai.chatView(db.ai.newChat(user.id, body?.title)), {
        status: 201,
      });
    }),
  ),
  http.get(
    `${API}/assistant/conversations/:id`,
    route<{ id: string }>("viewer", ({ db, user, params }) => {
      const off = featureOff(db, "ai_assistant");
      if (off) return off;
      const chat = db.ai.chat(user.id, Number(params.id));
      if (!chat) return notFound(`Chat ${params.id}`);
      return HttpResponse.json<T.ConversationDetail>({
        ...db.ai.chatView(chat),
        messages: chat.messages,
      });
    }),
  ),
  http.patch(
    `${API}/assistant/conversations/:id`,
    route<{ id: string }, { title?: string }>("viewer", ({ db, user, params, body }) => {
      const off = featureOff(db, "ai_assistant");
      if (off) return off;
      const chat = db.ai.chat(user.id, Number(params.id));
      if (!chat) return notFound(`Chat ${params.id}`);
      const title = (body?.title ?? "").split(/\s+/).filter(Boolean).join(" ");
      if (!title) return error(422, "invalid_title", "The title must not be empty");
      chat.title = title.slice(0, 200);
      return HttpResponse.json(db.ai.chatView(chat));
    }),
  ),
  http.delete(
    `${API}/assistant/conversations/:id`,
    route<{ id: string }>("viewer", ({ db, user, params }) => {
      const off = featureOff(db, "ai_assistant");
      if (off) return off;
      const chat = db.ai.chat(user.id, Number(params.id));
      if (!chat) return notFound(`Chat ${params.id}`);
      db.ai.chats = db.ai.chats.filter((c) => c !== chat);
      return new HttpResponse(null, { status: 204 });
    }),
  ),
  http.post(
    `${API}/assistant/conversations/:id/messages`,
    route<{ id: string }, { content?: string; page?: string }>(
      "viewer",
      ({ db, user, params, body }) => {
        const off = featureOff(db, "ai_assistant");
        if (off) return off;
        const chat = db.ai.chat(user.id, Number(params.id));
        if (!chat) return notFound(`Chat ${params.id}`);
        const question = (body?.content ?? "").trim();
        if (!question) return error(422, "empty_question", "Ask a question");
        if (!db.ai.configured)
          return error(
            409,
            "ai_not_configured",
            "No AI service is connected. An admin can connect one under Settings, AI.",
          );
        if (db.ai.limitReached) return aiLimit();
        const asked = db.ai.message("user", question);
        chat.messages.push(asked);
        if (chat.title === "New chat") chat.title = question.slice(0, 80);
        const answer = cannedAnswer(db, question);
        const stored = db.ai.message("assistant", answer.text, {
          sources: answer.sources,
          tools: [answer.tool],
          input_tokens: 900,
          output_tokens: 120,
        });
        chat.messages.push(stored);
        chat.updated_at = stored.created_at;
        db.ai.record("assistant", 900, 120);
        const events: T.AssistantEvent[] = [
          { event: "start", data: { conversation_id: chat.id, message_id: asked.id } },
          { event: "tool", data: { name: answer.tool, label: answer.label } },
          ...pieces(answer.text).map((text) => ({ event: "delta" as const, data: { text } })),
          { event: "done", data: { message: stored } },
        ];
        const gap = import.meta.env.MODE === "test" ? 0 : 35;
        return new HttpResponse(sseStream(events, gap), {
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-store, no-transform",
            "X-Accel-Buffering": "no",
          },
        });
      },
    ),
  ),
];

function aiLimit(): Response {
  const retry = 86_400;
  return error(
    429,
    "ai_limit_reached",
    "This month's AI token limit is used up. An admin can raise it under Settings, AI.",
    { retry_after: retry },
    { "Retry-After": String(retry) },
  );
}

function publicDataset(ds: MockDb["datasets"][number]): T.Dataset {
  return {
    id: ds.id,
    name: ds.name,
    model_name: ds.model_name,
    kind: ds.kind,
    n_rows: ds.n_rows,
    n_cols: ds.n_cols,
    columns: ds.columns,
    created_by: ds.created_by,
    created_at: ds.created_at,
    ...(ds.ignored_columns && { ignored_columns: ds.ignored_columns }),
  };
}
