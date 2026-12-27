/**
 * One place that turns API errors into words people can act on.
 *
 * The backend answers every failure with an error envelope `{ error: { code, message, details } }`
 * (SPEC §7). Its messages are precise but written for developers ("Request body is larger than
 * 51 MB"); this module maps each known `code` to a short title and a friendly message, keeping the
 * server's own wording where it carries the useful detail (a schema mismatch lists the columns).
 * Toasts, form errors and error states all go through `describeError()` / `errorMessage()`.
 */
import { ApiError } from "./client";

export interface ErrorDescription {
  /** Short headline (toast title). */
  title: string;
  /** What happened and what to do about it — one or two sentences. */
  message: string;
}

type Describer = (err: ApiError) => ErrorDescription;

/** First "<n> MB" in a server message, e.g. "Request body is larger than 51 MB" → 51. */
function megabytesIn(text: string): number | null {
  const m = /(\d+(?:\.\d+)?)\s*MB/i.exec(text);
  return m ? Number(m[1]) : null;
}

/** "4 min 59 s", "45 s", "1 h 2 min" — for Retry-After countdowns. */
export function formatWait(seconds: number): string {
  const s = Math.max(0, Math.ceil(seconds));
  if (s < 60) return `${s} s`;
  const h = Math.floor(s / 3600);
  const min = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return min ? `${h} h ${min} min` : `${h} h`;
  return sec ? `${min} min ${sec} s` : `${min} min`;
}

/** The server's message is already specific (it names the model, columns or role): keep it. */
const keep =
  (title: string): Describer =>
  (err) => ({ title, message: err.message });

const fixed =
  (title: string, message: string): Describer =>
  () => ({ title, message });

const SESSION_ENDED = "Your session is no longer valid. Sign in again to continue.";

/**
 * Error code → description. Codes come from the backend (`backend/src/driftwise/errors.py`,
 * services and middleware) and the mock layer; anything unknown falls back to the HTTP status.
 */
export const ERROR_DESCRIBERS: Readonly<Record<string, Describer>> = {
  // --- connectivity & server --------------------------------------------------
  network_error: fixed(
    "Can't reach the server",
    "Could not reach the Driftwise API. Check that the server is running, then try again.",
  ),
  internal_error: fixed(
    "Server error",
    "The server hit an unexpected error. Try again; if it keeps happening, check the API log.",
  ),
  service_unavailable: keep("Service unavailable"),
  registry_unavailable: fixed(
    "Model registry unavailable",
    "MLflow, the model registry, isn't responding. Check Settings → System and try again in a moment.",
  ),
  untrusted_model: fixed(
    "Model failed integrity checks",
    "The model artifact didn't pass Driftwise's integrity checks, so it wasn't loaded. This guards the server against tampered files — ask an admin to check the API log.",
  ),

  // --- auth -----------------------------------------------------------------------
  invalid_credentials: fixed("Sign-in failed", "Incorrect email or password."),
  rate_limited: (err) => ({
    title: "Too many attempts",
    message:
      err.retryAfter !== null
        ? `Too many failed attempts. Try again in ${formatWait(err.retryAfter)}.`
        : "Too many failed attempts. Wait a few minutes, then try again.",
  }),
  token_revoked: fixed(
    "Signed out",
    "Your password was changed, so this session was signed out. Sign in again with the new password.",
  ),
  token_expired: fixed(
    "Session expired",
    "Your session expired. Sign in again to pick up where you left off.",
  ),
  invalid_token: fixed("Session ended", SESSION_ENDED),
  not_authenticated: fixed("Session ended", SESSION_ENDED),
  unauthorized: fixed("Session ended", SESSION_ENDED),
  invalid_api_key: keep("Invalid API key"),
  api_key_expired: keep("API key expired"),
  insufficient_scope: keep("API key not allowed to do this"),
  account_disabled: fixed(
    "Account disabled",
    "This account is disabled. Ask a workspace admin to reactivate it.",
  ),
  inactive_user: fixed(
    "Account disabled",
    "This account is disabled. Ask a workspace admin to reactivate it.",
  ),
  forbidden: keep("Not allowed"),
  feature_disabled: keep("Switched off"),
  feature_locked: keep("Fixed by the server"),
  session_required: fixed(
    "Sign in to do this",
    "API keys can't manage API keys, users, alert channels or passwords. Sign in to the console with your account and try again.",
  ),
  weak_password: keep("Password too weak"),
  invalid_alert_channel: keep("Check the alert channel"),
  invalid_password: fixed(
    "Current password is incorrect",
    "The current password you entered is wrong. Check it and try again.",
  ),

  // --- uploads & request size -------------------------------------------------------
  payload_too_large: (err) => {
    const mb = megabytesIn(err.message);
    return {
      title: "Too large to send",
      message: `The server refused the request because it is too large${
        mb !== null ? ` (limit ${mb} MB)` : ""
      }. Upload a smaller file or a sample of the data.`,
    };
  },
  file_too_large: (err) => {
    const mb = megabytesIn(err.message);
    return {
      title: "File too large",
      message: `This file is over the ${mb !== null ? `${mb} MB ` : ""}upload limit. Upload a smaller CSV or a sample of the data.`,
    };
  },
  unsupported_file_type: fixed(
    "Unsupported file type",
    "Only CSV files can be uploaded (.csv or .txt). Export the data as CSV and try again.",
  ),
  too_many_rows: (err) => {
    const m = /([\d,]+)\s+rows/i.exec(err.message);
    return {
      title: "Too many rows",
      message: `This file has more rows than one upload supports${
        m ? ` (at most ${m[1]})` : ""
      }. Split it into smaller files or upload a sample.`,
    };
  },
  empty_file: keep("Empty file"),
  invalid_csv: keep("Couldn't read the CSV"),
  schema_mismatch: keep("Columns don't match the model"),
  schema_error: keep("Input doesn't match the model"),
  duplicate_columns: keep("Duplicate column names"),
  invalid_reference: keep("Unusable reference dataset"),

  // --- domain ---------------------------------------------------------------------
  validation_error: keep("Check your input"),
  not_found: keep("Not found"),
  conflict: keep("Conflict"),
  no_champion: keep("No champion yet"),
  no_reference: keep("No reference dataset"),
  no_previous_version: keep("Nothing to roll back to"),
  model_exists: keep("Name already taken"),
  model_archived: keep("Model is archived"),
  model_busy: keep("Model has unfinished jobs"),
  invalid_dataset: keep("Unknown dataset"),
  invalid_params: keep("Invalid hyper-parameters"),
  dataset_in_use: keep("Dataset in use"),
  email_taken: keep("Email already in use"),
  last_admin: keep("Last admin"),
  result_not_ready: keep("No result yet"),
  result_expired: keep("Result deleted"),
  shadow_running: keep("A shadow test is running"),
  shadow_is_champion: keep("That's the champion"),
  shadow_not_running: keep("Shadow test already ended"),
  invalid_shadow_test: keep("Check the shadow test"),
  job_finished: keep("Job already finished"),
  demo_story_running: keep("Already running"),
  demo_story_cooldown: (err) => ({
    title: "Wait a moment",
    message:
      err.retryAfter !== null
        ? `A demo story ran for this model a moment ago. Try again in ${formatWait(err.retryAfter)}.`
        : "A demo story ran for this model a moment ago. Try again in a few minutes.",
  }),
  too_many_instances: keep("Too many instances"),

  // --- AI connection, insights and assistant ----------------------------------------
  ai_not_configured: keep("No AI service connected"),
  ai_limit_reached: (err) => ({
    title: "AI token limit reached",
    message: `${err.message}${err.retryAfter ? ` It resets in ${formatWait(err.retryAfter)}.` : ""}`,
  }),
  ai_key_required: keep("Key needed"),
  invalid_ai_settings: keep("Check the AI settings"),
  ai_secret_unreadable: keep("Stored key can't be read"),
  empty_question: keep("Ask a question"),
  question_too_long: keep("Question too long"),
  invalid_title: keep("Check the title"),
};

function byStatus(err: ApiError): ErrorDescription {
  const message = err.message;
  if (err.status === 401) return { title: "Session ended", message: SESSION_ENDED };
  if (err.status === 403) return { title: "Not allowed", message };
  if (err.status === 404) return { title: "Not found", message };
  if (err.status === 409) return { title: "Conflict", message };
  if (err.status === 413) return ERROR_DESCRIBERS.payload_too_large!(err);
  if (err.status === 429) return ERROR_DESCRIBERS.rate_limited!(err);
  if (err.status >= 500) return { title: "Server error", message };
  return { title: "Request failed", message };
}

/** Title + friendly message for anything thrown by an API call (or any other error). */
export function describeError(err: unknown): ErrorDescription {
  if (err instanceof ApiError) return (ERROR_DESCRIBERS[err.code] ?? byStatus)(err);
  if (err instanceof Error && err.message)
    return { title: "Something went wrong", message: err.message };
  return { title: "Something went wrong", message: "Something went wrong." };
}

/** Friendly message alone (form errors, inline alerts, error states). */
export function errorMessage(err: unknown): string {
  return describeError(err).message;
}
