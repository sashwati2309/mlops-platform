/**
 * In-memory mock database for MSW. Built deterministically from ./data/story.ts and mutated by
 * the handlers so the demo feels alive: jobs progress in wall-clock time, training creates
 * versions, promotions move aliases, predictions show up in tables and charts.
 */
import { MockAI } from "./ai";
import type * as T from "@/lib/api/types";
import {
  BUILTIN_DATASETS,
  predictProba,
  sampleClass,
  sampleRow,
  type DatasetDef,
} from "./data/datasets";
import { runDataChecks } from "./data-checks";
import { DEFAULT_THRESHOLDS, featureDrift, predictionDrift } from "./data/drift";
import {
  ADMIN,
  AUTOPILOT,
  EDITOR,
  SCHEDULER,
  STORIES,
  type ModelStory,
  type VersionSpec,
} from "./data/story";
import { isLowerBetter } from "@/lib/utils";
import { hash01, hashString, Rng, rngFor, round } from "./prng";

const H = 3_600_000;
const MIN = 60_000;
const DAYS = 14;
const N_BUCKETS = DAYS * 24;
const REPORT_EVERY_H = 6;

export const MOCK_PASSWORD = "driftwise";
export const APP_VERSION = "1.0.0";

const iso = (ms: number) => new Date(ms).toISOString();

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

interface Bucket {
  t: number;
  count: number;
  avg: number;
  p95: number;
  classCounts: number[];
  labeled: number;
  correct: number;
}

interface VersionRec extends T.ModelVersionDetail {
  createdMs: number;
  promotedMs: number | null;
}

interface ReportRec {
  id: number;
  model: string;
  version: number | null;
  t: number;
  windowHours: number;
  nReference: number;
  nCurrent: number;
  features: T.FeatureDrift[];
  prediction: T.FeatureDrift | null;
  datasetDrift: boolean;
  share: number;
  nDrifted: number;
  /** Checked made-up traffic from a demo story. */
  simulated?: boolean;
}

interface ModelRec {
  story: ModelStory | null;
  name: string;
  displayName: string;
  description: string | null;
  datasetKey: string;
  def: DatasetDef;
  createdMs: number;
  updatedMs: number;
  archivedMs: number | null;
  card: T.ModelCardText;
  versions: VersionRec[];
  policy: T.Policy;
  buckets: Bucket[];
  /** Cumulative counts (newest bucket first) for index → bucket lookup. */
  cumulative: number[];
  generatedTotal: number;
  live: T.Prediction[];
  feedback: Map<string, { label: string; at: number }>;
  retrainedHoursAgo: number | null;
  /** Extra drift injected via simulate_traffic so a following drift check reflects it. */
  injected: { features: Record<string, number>; at: number } | null;
  referenceDatasetId: number | null;
  importance: Record<string, number>;
  rate: number;
  latencyMs: number;
  labelFraction: number;
}

interface JobRec extends T.Job {
  createdMs: number;
  durationMs: number;
  plannedLogs: [number, string][];
  /** Applied when the job finishes (mutates state, returns result). */
  effect?: () => T.JobResult;
  startedMs: number | null;
  /** A tune job's trials, published on the job as the search runs. */
  tuning?: T.TuningResult;
}

interface RunRec extends T.RunDetail {
  startMs: number;
}

interface DatasetRec extends T.Dataset {
  createdMs: number;
  /** The newest data check of this file (`datasets.checks`). */
  checks?: T.DataCheckReport | null;
  rows: Record<string, number | string | null>[] | null;
  generator?: {
    def: DatasetDef;
    seed: string;
    drift?: Record<string, number>;
    withTarget: boolean;
  };
  profileCache?: T.DatasetProfile;
}

interface UserRec extends T.User {
  password: string;
  /** Bumped by a password change or admin reset; older mock tokens are then revoked. */
  tokenVersion?: number;
}

export interface AlertChannelRec extends T.AlertChannel {
  url: string;
}

interface ApiKeyRec extends T.ApiKey {
  key: string;
  userId: number;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function diurnal(hourOfDay: number, dayOfWeek: number): number {
  const day = 0.62 + 0.38 * Math.sin(((hourOfDay - 7) / 24) * Math.PI * 2 - Math.PI / 2 + Math.PI);
  const weekend = dayOfWeek === 0 || dayOfWeek === 6 ? 0.72 : 1;
  return Math.max(0.25, day) * weekend;
}

function metricsFor(acc: number, seed: string, nClasses: number): T.Metrics {
  const r = rngFor(seed);
  return {
    accuracy: round(acc),
    f1_macro: round(acc - r.range(0.001, 0.006)),
    precision_macro: round(Math.min(0.999, acc + r.range(-0.002, 0.004))),
    recall_macro: round(acc - r.range(0.0, 0.005)),
    log_loss: round((1 - acc) * 1.85 + r.range(0.02, 0.05)),
    roc_auc_ovr: round(
      Math.min(
        0.9995,
        0.982 + (acc - 0.9) * 0.16 + r.range(0, 0.004) + (nClasses === 2 ? 0.002 : 0),
      ),
    ),
  };
}

function confusionMatrix(
  nTest: number,
  acc: number,
  nClasses: number,
  priors: number[],
  seed: string,
): number[][] {
  const r = rngFor(seed, "cm");
  const m = Array.from({ length: nClasses }, () => Array<number>(nClasses).fill(0));
  const perClass = priors.map((p) => Math.round(p * nTest));
  let errors = Math.round(nTest * (1 - acc));
  for (let c = 0; c < nClasses; c++) m[c]![c] = perClass[c]!;
  // Iris-like structure: most confusion between neighbouring classes; first class (setosa) is clean.
  while (errors > 0) {
    const c = nClasses === 2 ? r.int(0, 1) : r.int(1, nClasses - 1);
    const other =
      nClasses === 2 ? 1 - c : c === nClasses - 1 ? c - 1 : c + (r.float() < 0.5 ? -1 : 1);
    if (
      m[c]![c]! > 1 &&
      other >= 0 &&
      other < nClasses &&
      !(nClasses > 2 && other === 0 && r.float() < 0.85)
    ) {
      m[c]![c]! -= 1;
      m[c]![other]! += 1;
      errors--;
    } else if (nClasses === 2 || r.float() < 0.1) {
      errors--;
    }
  }
  return m;
}

function importanceFor(
  base: Record<string, number>,
  features: string[],
  seed: string,
): Record<string, number> {
  const r = rngFor(seed, "fi");
  const raw: Record<string, number> = {};
  for (const f of features) raw[f] = (base[f] ?? 0.004) * r.range(0.82, 1.18);
  const total = Object.values(raw).reduce((a, b) => a + b, 0);
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(raw)) out[k] = round(v / total);
  return out;
}

function runIdFor(...parts: (string | number)[]): string {
  return rngFor("run", ...parts).hex(32);
}

function predictionId(modelIdx: number, index: number): string {
  const r = rngFor("pid", modelIdx, index);
  const tail = modelIdx.toString(16).padStart(2, "0") + index.toString(16).padStart(10, "0");
  return `${r.hex(8)}-${r.hex(4)}-4${r.hex(3)}-8${r.hex(3)}-${tail}`;
}

function decodePredictionId(id: string): { modelIdx: number; index: number } | null {
  const tail = id.split("-")[4];
  if (!tail || tail.length !== 12) return null;
  const modelIdx = parseInt(tail.slice(0, 2), 16);
  const index = parseInt(tail.slice(2), 16);
  if (Number.isNaN(modelIdx) || Number.isNaN(index)) return null;
  return { modelIdx, index };
}

function fmtTs(ms: number) {
  const s = ms / 1000;
  const m = Math.floor(s / 60);
  return `[${String(m).padStart(2, "0")}:${(s - m * 60).toFixed(1).padStart(4, "0")}]`;
}

function renderLogs(lines: [number, string][], durationMs: number, upTo = 1): string {
  return lines
    .filter(([f]) => f <= upTo + 1e-9)
    .map(([f, text]) => `${fmtTs(f * durationMs)} ${text}`)
    .join("\n");
}

function hyperString(h: Record<string, unknown>) {
  return `{${Object.entries(h)
    .map(([k, v]) => `${k}: ${v}`)
    .join(", ")}}`;
}

/** Default guardrails of every mock policy (mirrors the assumed W4 policy fields). */
export const DEFAULT_GUARDRAILS = { metrics: ["log_loss", "roc_auc_ovr"], tolerance: 0.05 };

/**
 * The promotion gate, like the backend's `core/promotion.py`: the candidate must beat the champion's
 * primary metric (re-scored on the candidate's hold-out) by `minDelta`, and must not regress on any
 * guardrail metric by more than the tolerance (W4 contract §7).
 */
function decisionFor(opts: {
  candidate: number;
  champion: number | null;
  metric: string;
  minDelta: number;
  candidateMetrics?: T.Metrics;
  championMetrics?: T.Metrics | null;
  policy?: Pick<T.Policy, "guardrail_metrics" | "guardrail_tolerance">;
}): T.PromotionDecision {
  const { candidate, champion, metric, minDelta } = opts;
  if (champion === null) {
    return {
      promote: true,
      reason: "no_champion",
      message: "No champion yet — the first trained version is promoted.",
      metric,
      candidate_value: candidate,
      champion_value: null,
      delta: null,
    };
  }
  const delta = round(candidate - champion);
  const pp = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp`;
  const tolerance = opts.policy?.guardrail_tolerance ?? DEFAULT_GUARDRAILS.tolerance;
  const guardrails: T.GuardrailCheck[] = (opts.policy?.guardrail_metrics ?? [])
    .filter((g) => g !== metric)
    .map((g) => {
      const c = opts.candidateMetrics?.[g] ?? null;
      const ch = opts.championMetrics?.[g] ?? null;
      const regression = c === null || ch === null ? 0 : isLowerBetter(g) ? c - ch : ch - c;
      return {
        metric: g,
        candidate: c,
        champion: ch,
        tolerance,
        passed: regression <= tolerance + 1e-9,
      };
    });
  const withGuardrails = guardrails.length ? { guardrails } : {};
  const base = { metric, candidate_value: candidate, champion_value: champion, delta };
  if (delta < minDelta) {
    return {
      promote: false,
      reason: "did_not_beat_champion",
      message: `Candidate ${metric} ${candidate.toFixed(3)} did not beat champion ${champion.toFixed(3)} (Δ ${pp(delta)}, min ${pp(minDelta)}).`,
      ...base,
      ...withGuardrails,
    };
  }
  const failed = guardrails.filter((g) => !g.passed);
  if (failed.length) {
    const what = failed
      .map((g) => `${g.metric} ${g.candidate?.toFixed(3)} vs ${g.champion?.toFixed(3)}`)
      .join(", ");
    return {
      promote: false,
      reason: "guardrail_failed",
      message: `Candidate ${metric} ${candidate.toFixed(3)} beats champion ${champion.toFixed(3)} by ${pp(delta)}, but regressed on ${what} (tolerance ${tolerance}).`,
      ...base,
      ...withGuardrails,
    };
  }
  return {
    promote: true,
    reason: "beats_champion",
    message: `Candidate ${metric} ${candidate.toFixed(3)} beats champion ${champion.toFixed(3)} by ${pp(delta)} (min ${pp(minDelta)}).`,
    ...base,
    ...withGuardrails,
  };
}

const EMPTY_CARD: T.ModelCardText = {
  purpose: "",
  intended_use: "",
  limitations: "",
  updated_at: null,
  updated_by: null,
};

const pct = (v: number | null) => (v === null ? "n/a" : `${(v * 100).toFixed(1)}%`);

/** `AccuracyRule.threshold` in `core/quality.py`: the stricter rule wins, rounded. */
export function accuracyThreshold(
  floor: number | null,
  drop: number | null,
  baseline: number | null,
): number | null {
  const candidates: number[] = [];
  if (floor !== null) candidates.push(floor);
  if (drop !== null && baseline !== null) candidates.push(Math.max(0, baseline - drop));
  return candidates.length ? round(Math.max(...candidates), 6) : null;
}

/** `transition` in `core/quality.py`: events only when the decided state changes. */
export function accuracyTransition(
  previous: T.AccuracyCheckStatus | null,
  current: T.AccuracyCheckStatus,
): "dropped" | "recovered" | null {
  if (current === "low" && previous !== "low") return "dropped";
  if (current === "ok" && previous === "low") return "recovered";
  return null;
}

/** Mirrors the parts that are built in `services/features.py`. */
const FEATURES: T.Feature[] = (
  [
    [
      "experiments",
      "Experiments page",
      "Browse and compare MLflow runs. Training keeps logging runs when the page is off.",
      true,
    ],
    [
      "playground",
      "Playground",
      "Try a model by hand in the console. The prediction API stays on.",
      true,
    ],
    [
      "system_map",
      "System map",
      "One picture of the whole loop, with the live state of every part.",
      true,
    ],
    ["live", "Live page", "Traffic, latency, predictions and events as they happen.", true],
    [
      "simulate_drift",
      "Simulate drift",
      "A button for editors that sends made-up drifted traffic, to show the loop at work.",
      true,
    ],
    [
      "connect",
      "Connect page",
      "Addresses, keys and ready-to-copy code for calling Driftwise from outside.",
      true,
    ],
    [
      "mcp",
      "MCP server",
      "Lets AI tools such as Claude read this workspace with an API key.",
      false,
    ],
    [
      "explanations",
      "Prediction explanations",
      "Shows how much each input mattered for a prediction.",
      true,
    ],
    ["batch_scoring", "Batch predictions", "Upload a CSV and download it with predictions.", true],
    [
      "notebooks",
      "Notebooks",
      "Links to a JupyterLab workspace (DRIFTWISE_NOTEBOOK_URL). Notebooks can run any code.",
      false,
    ],
    [
      "model_cards",
      "Model cards",
      "A one-page summary per version: purpose, data, scores, limits and approval.",
      true,
    ],
    [
      "lineage",
      "Lineage",
      "Traces a version from its data and run to its predictions and drift reports.",
      true,
    ],
    [
      "data_checks",
      "Data checks",
      "Checks training data for missing values, wrong types, unusual ranges and new classes.",
      true,
    ],
    [
      "tuning",
      "Try all algorithms",
      "One job that trains several algorithms and settings and compares them.",
      true,
    ],
    [
      "accuracy_alerts",
      "Accuracy alerts",
      "Alerts or retrains when live accuracy falls, not only when the input data drifts.",
      true,
    ],
    [
      "shadow",
      "Shadow testing",
      "A challenger scores live requests in the background before it is approved.",
      true,
    ],
    [
      "ai_insights",
      "Insights",
      "Short notes next to key charts and tables. Rule-based without an AI service; with one, they send summary numbers (never prediction rows) to it.",
      false,
    ],
    [
      "ai_assistant",
      "AI assistant",
      "Ask questions about this workspace in a side panel. Sends what it reads to the AI service connected under Settings, AI.",
      false,
    ],
  ] as [T.FeatureKey, string, string, boolean][]
).map(([key, label, description, on]) => ({
  key,
  label,
  description,
  enabled: on,
  default: on,
  locked: false,
  updated_at: null,
  updated_by: null,
}));

// ---------------------------------------------------------------------------
// Shadow tests (mirrors backend core/shadow.py)
// ---------------------------------------------------------------------------

/** The shadow fields of a new policy (backend `services/policies.py`). */
export const DEFAULT_SHADOW_POLICY = {
  require_shadow: false,
  shadow_min_samples: 200,
  shadow_min_agreement: 0.9,
  shadow_min_labeled: 0,
  shadow_min_accuracy_delta: 0,
} satisfies Partial<T.Policy>;

export interface ShadowTestRec {
  id: number;
  modelName: string;
  version: number;
  championVersion: number;
  status: T.ShadowStatus;
  sampleRate: number;
  maxRequests: number | null;
  endsMs: number | null;
  origin: "manual" | "gate";
  autoPromote: boolean;
  startedMs: number;
  startedBy: string;
  finishedMs: number | null;
  finishedBy: string | null;
  finishReason: T.ShadowFinishReason | null;
  /** Simulated behaviour of the candidate. */
  agreement: number;
  latencyFactor: number;
  rows: number | null;
  result: T.ShadowTest["result"];
}

const pp = (v: number) => `${v * 100 >= 0 ? "+" : "-"}${Math.abs(v * 100).toFixed(1)} pp`;

export function shadowRule(policy: T.Policy): T.ShadowRule {
  return {
    min_samples: policy.shadow_min_samples ?? DEFAULT_SHADOW_POLICY.shadow_min_samples,
    min_agreement: policy.shadow_min_agreement ?? DEFAULT_SHADOW_POLICY.shadow_min_agreement,
    min_labeled: policy.shadow_min_labeled ?? DEFAULT_SHADOW_POLICY.shadow_min_labeled,
    min_accuracy_delta:
      policy.shadow_min_accuracy_delta ?? DEFAULT_SHADOW_POLICY.shadow_min_accuracy_delta,
  };
}

/** `judge()` of the backend: the same order of checks and the same messages. */
export function judgeShadow(s: T.ShadowStats, rule: T.ShadowRule): T.ShadowVerdict {
  const accuracy = rule.min_labeled > 0;
  const checks: T.ShadowCheck[] = [
    {
      name: "samples",
      required: rule.min_samples,
      actual: s.samples,
      passed: s.samples >= rule.min_samples,
    },
  ];
  if (accuracy)
    checks.push({
      name: "labels",
      required: rule.min_labeled,
      actual: s.labeled,
      passed: s.labeled >= rule.min_labeled,
    });
  if (rule.min_agreement > 0)
    checks.push({
      name: "agreement",
      required: rule.min_agreement,
      actual: s.agreement_rate,
      passed: s.agreement_rate !== null && s.agreement_rate >= rule.min_agreement - 1e-9,
    });
  if (accuracy)
    checks.push({
      name: "accuracy_delta",
      required: rule.min_accuracy_delta,
      actual: s.accuracy_delta,
      passed: s.accuracy_delta !== null && s.accuracy_delta >= rule.min_accuracy_delta - 1e-9,
    });
  const failed = (name: T.ShadowCheck["name"]) => checks.some((c) => c.name === name && !c.passed);
  const verdict = (reason: T.ShadowReason, message: string): T.ShadowVerdict => ({
    passed: reason === "passed",
    reason,
    message,
    checks,
  });
  if (failed("samples"))
    return verdict(
      "too_few_samples",
      `the shadow test has ${s.samples} of the ${rule.min_samples} rows it needs`,
    );
  if (failed("labels"))
    return verdict(
      "too_few_labels",
      `the shadow test has ${s.labeled} of the ${rule.min_labeled} labelled rows it needs to compare accuracy`,
    );
  if (failed("agreement"))
    return verdict(
      "low_agreement",
      `the versions agree on ${pct(s.agreement_rate ?? 0)} of ${s.samples} rows, below the required ${pct(rule.min_agreement)}`,
    );
  if (failed("accuracy_delta"))
    return verdict(
      "accuracy_dropped",
      `on ${s.labeled} labelled rows the shadow is ${pp(s.accuracy_delta ?? 0)} against the champion, below the required ${pp(rule.min_accuracy_delta)}`,
    );
  const parts = [`${s.samples} rows`];
  if (s.agreement_rate !== null) parts.push(`agreement ${pct(s.agreement_rate)}`);
  if (s.accuracy_delta !== null)
    parts.push(`accuracy ${pp(s.accuracy_delta)} on ${s.labeled} labelled rows`);
  return verdict("passed", `the shadow test passed: ${parts.join(", ")}`);
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

export class MockDb {
  readonly bootMs: number;
  readonly hourStart: number;
  users: UserRec[] = [];
  apiKeys: ApiKeyRec[] = [];
  alertChannels: AlertChannelRec[] = [];
  features: T.Feature[] = structuredClone(FEATURES);
  /** AI connection, token usage and assistant chats (X-07). */
  ai = new MockAI();
  models: ModelRec[] = [];
  /** Uploads and results of batch predictions, by file id. */
  batchFiles = new Map<string, { columns: string[]; rows: string[][] }>();
  batchResults = new Map<string, string>();
  shadowTests: ShadowTestRec[] = [];
  /** By features: what the log shows for generated rows, so that `explain` agrees with it. */
  private loggedProbabilities = new Map<string, number[]>();
  jobs: JobRec[] = [];
  reports: ReportRec[] = [];
  /** Live accuracy checks of every model, oldest first (part `accuracy_alerts`). */
  accuracyChecks: T.AccuracyCheck[] = [];
  events: T.Event[] = [];
  runs: RunRec[] = [];
  datasets: DatasetRec[] = [];
  /** `DRIFTWISE_NOTEBOOK_URL`: none in the mock, tests set one. */
  notebookUrl: string | null = null;
  /** `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS`. */
  demoStoryCooldownS = 300;
  /** Failed sign-in timestamps per lower-cased email (login rate limiting). */
  loginFailures: Record<string, number[]> = {};
  private seq = { job: 0, report: 0, event: 0, user: 0, key: 0, dataset: 0, accuracy: 0 };
  /** Every trial of a tune job, revealed one by one while it runs. */
  private tuningTrials = new Map<number, T.TuningTrial[]>();
  private pendingEvents: Omit<T.Event, "id">[] = [];

  constructor(now = Date.now()) {
    this.bootMs = now;
    this.hourStart = Math.floor(now / H) * H;
    this.buildUsers();
    for (const story of STORIES) this.buildModel(story);
    this.buildDatasets();
    this.buildMiscHistory();
    this.buildShadowDemo();
    this.finalizeHistory();
    this.attachHistoricChecks();
  }

  // --- building ------------------------------------------------------------

  private ago(hours: number) {
    return this.bootMs - hours * H;
  }

  private buildUsers() {
    const mk = (
      name: string,
      email: string,
      role: T.Role,
      createdDaysAgo: number,
      active = true,
      lastLoginH: number | null = 2,
    ): UserRec => ({
      id: ++this.seq.user,
      name,
      email,
      role,
      is_active: active,
      created_at: iso(this.ago(createdDaysAgo * 24)),
      last_login_at: lastLoginH === null ? null : iso(this.ago(lastLoginH)),
      password: MOCK_PASSWORD,
    });
    this.users = [
      mk("Avery Chen", ADMIN, "admin", 42, true, 0.4),
      mk("Jordan Patel", EDITOR, "editor", 40, true, 3),
      mk("Sam Okafor", "viewer@driftwise.dev", "viewer", 21, true, 26),
      mk("Riley Kim", "riley.kim@driftwise.dev", "viewer", 18, false, 24 * 9),
    ];
    const key = (
      name: string,
      userId: number,
      createdH: number,
      lastUsedH: number | null,
      revokedH: number | null,
      access: T.ApiKeyAccess = "full",
      expiresH: number | null = null,
    ): ApiKeyRec => {
      const r = rngFor("apikey", name);
      const plaintext = `dw_${r.hex(40)}`;
      return {
        id: ++this.seq.key,
        name,
        prefix: plaintext.slice(0, 8),
        created_at: iso(this.ago(createdH)),
        last_used_at: lastUsedH === null ? null : iso(this.ago(lastUsedH)),
        revoked_at: revokedH === null ? null : iso(this.ago(revokedH)),
        access,
        expires_at: expiresH === null ? null : iso(this.ago(-expiresH)),
        user_email: this.users.find((u) => u.id === userId)!.email,
        key: plaintext,
        userId,
      };
    };
    this.apiKeys = [
      key("ci-pipeline", 1, 30 * 24, 0.2, null),
      key("traffic-simulator", 2, 14 * 24, 0.05, null, "predict", 76 * 24),
      key("batch-scorer (legacy)", 1, 38 * 24, 20 * 24, 16 * 24),
    ];
    const channel = (
      id: number,
      name: string,
      rest: Partial<AlertChannelRec> & Pick<AlertChannelRec, "kind" | "url" | "url_hint">,
    ): AlertChannelRec => ({
      id,
      name,
      has_secret: false,
      min_severity: "warning",
      event_types: [],
      enabled: true,
      created_by: "admin@driftwise.dev",
      created_at: iso(this.ago(21 * 24)),
      updated_at: iso(this.ago(21 * 24)),
      last_success_at: iso(this.ago(5)),
      last_error: null,
      last_error_at: null,
      ...rest,
    });
    this.alertChannels = [
      channel(1, "#ml-alerts", {
        kind: "slack",
        url: "https://chat.example.com/hooks/demo-7f3a",
        url_hint: "https://chat.example.com/…7f3a",
        event_types: ["drift.", "job.", "retrain."],
      }),
      channel(2, "Incident webhook", {
        kind: "webhook",
        url: "https://incidents.example.com/driftwise",
        url_hint: "https://incidents.example.com/…wise",
        has_secret: true,
        min_severity: "error",
        enabled: false,
        last_success_at: iso(this.ago(12 * 24)),
        last_error: "HTTP 410",
        last_error_at: iso(this.ago(9 * 24)),
      }),
    ];
  }

  private event(e: Omit<T.Event, "id" | "created_at"> & { at: number }) {
    const { at, ...rest } = e;
    this.pendingEvents.push({ ...rest, created_at: iso(at) });
  }

  private buildModel(story: ModelStory) {
    const def = story.def;
    const modelIdx = this.models.length;
    const createdMs = this.ago(story.createdDaysAgo * 24);
    const policy: T.Policy = {
      model_name: story.name,
      enabled: true,
      drift_check_interval_minutes: 360,
      window_hours: 24,
      min_samples: 100,
      drift_share_threshold: DEFAULT_THRESHOLDS.drift_share,
      ks_pvalue_threshold: DEFAULT_THRESHOLDS.ks_pvalue,
      psi_threshold: DEFAULT_THRESHOLDS.psi,
      auto_retrain: true,
      auto_promote: true,
      promotion_metric: "accuracy",
      promotion_min_delta: 0.005,
      guardrail_metrics: DEFAULT_GUARDRAILS.metrics,
      guardrail_tolerance: DEFAULT_GUARDRAILS.tolerance,
      include_feedback: true,
      accuracy_enabled: true,
      accuracy_floor: null,
      accuracy_drop: 0.05,
      accuracy_window_hours: 24,
      accuracy_min_labels: 30,
      accuracy_action: "alert",
      data_check_policy: "warn",
      ...DEFAULT_SHADOW_POLICY,
      updated_at: iso(createdMs + 10 * MIN),
      updated_by: ADMIN,
      ...story.policy,
    };
    const m: ModelRec = {
      story,
      name: story.name,
      displayName: story.displayName,
      description: story.description,
      datasetKey: def.key,
      def,
      createdMs,
      updatedMs: createdMs,
      archivedMs: null,
      card: {
        ...EMPTY_CARD,
        ...(story.card && {
          ...story.card,
          updated_at: iso(createdMs + 20 * MIN),
          updated_by: EDITOR,
        }),
      },
      versions: [],
      policy,
      buckets: [],
      cumulative: [],
      generatedTotal: 0,
      live: [],
      feedback: new Map(),
      retrainedHoursAgo: null,
      injected: null,
      referenceDatasetId: null,
      importance: story.importance,
      rate: story.rate,
      latencyMs: story.latencyMs,
      labelFraction: story.labelFraction,
    };
    this.models.push(m);
    this.event({
      type: "model.created",
      severity: "info",
      model_name: m.name,
      title: `Model ${m.displayName} created`,
      message: `Registered on the builtin ${def.title} dataset (${def.features.length} features, ${def.classNames.length} classes).`,
      payload: { dataset: def.key },
      actor: ADMIN,
      at: createdMs,
    });

    // Drift reports first: the iris story derives its retrain time from the first drifting report.
    const firstReport = Math.floor(this.bootMs / (REPORT_EVERY_H * H)) * REPORT_EVERY_H * H;
    const reportTimes: number[] = [];
    for (
      let t = firstReport;
      t > this.bootMs - DAYS * 24 * H && t > createdMs;
      t -= REPORT_EVERY_H * H
    )
      reportTimes.unshift(t);

    let wasDrifting = false;
    let retrainAt: number | null = null;
    for (const t of reportTimes) {
      const hoursAgo = (this.bootMs - t) / H;
      const shifts: Record<string, number> = {};
      for (const feat of def.features) shifts[feat.name] = story.drift(hoursAgo, feat.name);
      const report = this.makeReport(m, t, shifts, policy.window_hours);
      this.reports.push(report);
      const job = this.historicJob({
        type: "drift_check",
        model: m,
        trigger: "schedule",
        createdMs: t - 2000,
        durationMs: 2400 + hash01(t, m.name) * 1800,
        createdBy: SCHEDULER,
        params: { window_hours: policy.window_hours, min_samples: policy.min_samples },
        logs: this.driftLogs(m, report),
        result: {
          report_id: report.id,
          dataset_drift: report.datasetDrift,
          drift_share: report.share,
          retrain_job_id: null,
        },
      });
      if (report.datasetDrift && !wasDrifting) {
        this.event({
          type: "drift.detected",
          severity: "warning",
          model_name: m.name,
          title: "Data drift detected",
          message: `${report.nDrifted} of ${report.features.length} features drifted (share ${(report.share * 100).toFixed(0)}% ≥ ${(policy.drift_share_threshold * 100).toFixed(0)}%): ${report.features
            .filter((f) => f.drifted)
            .map((f) => f.feature)
            .join(", ")}.`,
          payload: { report_id: report.id, drift_share: report.share },
          actor: SCHEDULER,
          at: t + 3000,
        });
        if (story.versions.some((v) => v.fromDriftRetrain) && retrainAt === null) {
          retrainAt = t + 4000;
          const rj = this.historicJob({
            type: "retrain_pipeline",
            model: m,
            trigger: "drift",
            createdMs: retrainAt,
            durationMs: 21_400,
            createdBy: AUTOPILOT,
            params: {
              window_hours: policy.window_hours,
              min_samples: policy.min_samples,
              include_feedback: true,
            },
            logs: [],
            result: null,
          });
          job.result = { ...job.result!, retrain_job_id: rj.id };
          job.plannedLogs.push([
            1,
            `INFO  auto_retrain=true → enqueued retrain_pipeline job #${rj.id}`,
          ]);
          this.event({
            type: "retrain.triggered",
            severity: "info",
            model_name: m.name,
            title: "Automatic retrain triggered",
            message: `Drift report #${report.id} exceeded the policy threshold; retrain_pipeline job #${rj.id} queued on reference + labelled production data.`,
            payload: { job_id: rj.id, report_id: report.id },
            actor: AUTOPILOT,
            at: retrainAt,
          });
        }
      } else if (!report.datasetDrift && wasDrifting) {
        this.event({
          type: "drift.cleared",
          severity: "success",
          model_name: m.name,
          title: "Drift cleared",
          message: `Production data is back within thresholds (share ${(report.share * 100).toFixed(0)}%).`,
          payload: { report_id: report.id },
          actor: SCHEDULER,
          at: t + 3000,
        });
      }
      wasDrifting = report.datasetDrift;
    }
    if (retrainAt !== null) m.retrainedHoursAgo = (this.bootMs - retrainAt) / H;

    // Versions & runs.
    for (const spec of story.versions) this.buildVersion(m, spec, retrainAt);

    // Traffic buckets.
    const r = rngFor("traffic", m.name);
    for (let i = 0; i < N_BUCKETS; i++) {
      const t = this.hourStart - (N_BUCKETS - 1 - i) * H;
      const d = new Date(t);
      if (t < createdMs) {
        m.buckets.push({
          t,
          count: 0,
          avg: 0,
          p95: 0,
          classCounts: def.classNames.map(() => 0),
          labeled: 0,
          correct: 0,
        });
        continue;
      }
      const partial = i === N_BUCKETS - 1 ? Math.max(0.05, (this.bootMs - t) / H) : 1;
      const count = Math.max(
        0,
        Math.round(
          story.rate * diurnal(d.getUTCHours(), d.getUTCDay()) * r.range(0.82, 1.18) * partial,
        ),
      );
      const spike = retrainAt !== null && Math.abs(t - retrainAt) < H ? 2.4 : 1;
      const avg = round(story.latencyMs * r.range(0.9, 1.12) * (spike > 1 ? 1.5 : 1), 2);
      const p95 = round(avg * r.range(2.0, 2.5) * spike, 2);
      m.buckets.push({
        t,
        count,
        avg,
        p95,
        classCounts: def.classNames.map(() => 0),
        labeled: 0,
        correct: 0,
      });
    }
    // cumulative newest-first
    let acc = 0;
    m.cumulative = [];
    for (let i = m.buckets.length - 1; i >= 0; i--) {
      acc += m.buckets[i]!.count;
      m.cumulative.push(acc);
    }
    m.generatedTotal = acc;
    // Class counts and label stats per bucket (cheap — hash based, no feature sampling).
    for (let idx = 0; idx < m.generatedTotal; idx++) {
      const lite = this.rowLite(m, modelIdx, idx);
      const b = m.buckets[lite.bucket]!;
      b.classCounts[lite.pred]! += 1;
      if (lite.labeled) {
        b.labeled++;
        if (lite.correct) b.correct++;
      }
    }
    m.updatedMs = Math.max(m.createdMs, ...m.versions.map((v) => v.promotedMs ?? v.createdMs));
    this.buildAccuracyHistory(m, reportTimes);
  }

  /** Scheduled accuracy checks alongside the drift checks, with their state-change events. */
  private buildAccuracyHistory(m: ModelRec, times: number[]) {
    let state: T.AccuracyCheckStatus | null = null;
    for (const t of times) {
      const version = this.versionAt(m, t);
      const check = this.judgeAccuracy(m, {
        at: t + 2500,
        version,
        ...this.labelCounts(m, t - m.policy.accuracy_window_hours! * H, t),
      });
      this.accuracyChecks.push(check);
      const change = accuracyTransition(state, check.status);
      if (change) this.event({ ...this.accuracyEvent(m, check, change), at: t + 3500 });
      if (check.status === "ok" || check.status === "low") state = check.status;
    }
  }

  /** The champion at a time: the version promoted last before it. */
  private versionAt(m: ModelRec, t: number): VersionRec | null {
    let best: VersionRec | null = null;
    for (const v of m.versions)
      if (v.promotedMs !== null && v.promotedMs <= t && (!best || v.promotedMs > best.promotedMs!))
        best = v;
    return best;
  }

  /**
   * Labelled and correct predictions made in `[from, to)`. The generated history counts right
   * answers at the story's expected accuracy rather than the sampled one, so that the demo's
   * accuracy state follows the story instead of flickering around the threshold.
   */
  private labelCounts(m: ModelRec, from: number, to: number) {
    let n = 0;
    let expected = 0;
    for (const b of m.buckets)
      if (b.t >= from && b.t < to) {
        n += b.labeled;
        expected += m.story
          ? b.labeled * m.story.accuracy((this.bootMs - b.t - H / 2) / H, m.retrainedHoursAgo)
          : b.correct;
      }
    let ok = Math.round(expected);
    for (const p of m.live) {
      const pt = Date.parse(p.created_at);
      if (p.label && pt >= from && pt < to) {
        n++;
        if (p.correct) ok++;
      }
    }
    return { n, ok };
  }

  /** Same rule as `core/quality.py`: the stricter of floor and drop, too few labels decide nothing. */
  private judgeAccuracy(
    m: ModelRec,
    c: { at: number; version: VersionRec | null; n: number; ok: number; jobId?: number },
  ): T.AccuracyCheck {
    const p = m.policy;
    const baseline = c.version?.metrics.accuracy ?? null;
    const threshold = accuracyThreshold(
      p.accuracy_floor ?? null,
      p.accuracy_drop ?? null,
      baseline,
    );
    const accuracy = c.n ? round(c.ok / c.n, 4) : null;
    const status: T.AccuracyCheckStatus = !c.version
      ? "no_champion"
      : threshold === null
        ? "no_threshold"
        : c.n < (p.accuracy_min_labels ?? 30)
          ? "insufficient_labels"
          : accuracy! < threshold
            ? "low"
            : "ok";
    const windowMs = (p.accuracy_window_hours ?? 24) * H;
    return {
      id: ++this.seq.accuracy,
      model_name: m.name,
      model_version: c.version?.version ?? null,
      job_id: c.jobId ?? null,
      created_at: iso(c.at),
      window_start: iso(c.at - windowMs),
      window_end: iso(c.at),
      n_labeled: c.version ? c.n : 0,
      n_correct: c.version ? c.ok : 0,
      accuracy: c.version ? accuracy : null,
      baseline,
      threshold,
      status,
    };
  }

  private accuracyEvent(
    m: ModelRec,
    c: T.AccuracyCheck,
    change: "dropped" | "recovered",
  ): Omit<T.Event, "id" | "created_at"> {
    const alert = m.policy.accuracy_action !== "retrain";
    const why = `${pct(c.accuracy)} of ${c.n_labeled} labelled predictions of v${c.model_version} in the last ${m.policy.accuracy_window_hours} h were right`;
    return {
      type: change === "dropped" ? "accuracy.dropped" : "accuracy.recovered",
      severity: change === "dropped" ? (alert ? "warning" : "info") : "success",
      model_name: m.name,
      title:
        change === "dropped"
          ? `Live accuracy fell on ${m.displayName}`
          : `Live accuracy recovered on ${m.displayName}`,
      message:
        change === "dropped"
          ? `${why}, below the threshold of ${pct(c.threshold)}`
          : `${why}, at or above the threshold of ${pct(c.threshold)}`,
      payload: {
        check_id: c.id,
        model_version: c.model_version,
        accuracy: c.accuracy,
        threshold: c.threshold,
        baseline: c.baseline,
        n_labeled: c.n_labeled,
      },
      actor: SCHEDULER,
    };
  }

  /** A live `accuracy_check` job: judge the last window, record, alert, maybe retrain. */
  private applyAccuracyCheck(m: ModelRec, job: JobRec): T.JobResult {
    const params = job.params as T.AccuracyCheckJobParams;
    const now = Date.now();
    const hours = params.window_hours ?? m.policy.accuracy_window_hours ?? 24;
    const version = m.versions.find((v) => v.aliases.includes("champion")) ?? null;
    const previous = [...this.accuracyChecks]
      .reverse()
      .find((c) => c.model_name === m.name && (c.status === "ok" || c.status === "low"));
    const counts = this.labelCounts(m, now - hours * H, now + 1);
    const policy = m.policy;
    const check = this.judgeAccuracy(
      params.min_labels
        ? { ...m, policy: { ...policy, accuracy_min_labels: params.min_labels } }
        : m,
      { at: now, version, ...counts, jobId: job.id },
    );
    this.accuracyChecks.push(check);
    const change = accuracyTransition(previous?.status ?? null, check.status);
    if (change) this.addEvent({ ...this.accuracyEvent(m, check, change), actor: job.created_by });
    let retrainJobId: number | null = null;
    const busy = this.jobs.some(
      (j) =>
        j.model_name === m.name &&
        (j.type === "retrain_pipeline" || j.type === "train") &&
        (j.status === "queued" || j.status === "running"),
    );
    if (check.status === "low" && policy.accuracy_action !== "alert" && !busy) {
      const rj = this.enqueue({
        type: "retrain_pipeline",
        model: m,
        params: { accuracy_check_id: check.id, include_feedback: policy.include_feedback },
        createdBy: AUTOPILOT,
        trigger: "accuracy",
      });
      retrainJobId = rj.id;
      this.addEvent({
        type: "retrain.triggered",
        severity: "info",
        model_name: m.name,
        title: `Retraining triggered for ${m.displayName}`,
        message: `Live accuracy ${pct(check.accuracy)} fell below ${pct(check.threshold)}`,
        payload: { job_id: rj.id, check_id: check.id, reason: "accuracy" },
        actor: AUTOPILOT,
      });
    }
    return {
      check_id: check.id,
      status: check.status,
      model_version: check.model_version ?? undefined,
      accuracy: check.accuracy,
      threshold: check.threshold,
      n_labeled: check.n_labeled,
      transition: change,
      retrain_job_id: retrainJobId,
    };
  }

  /** GET /models/{name}/accuracy */
  accuracyStatus(m: ModelRec, days: number): T.AccuracyStatus {
    const mine = this.accuracyChecks.filter((c) => c.model_name === m.name);
    const since = Date.now() - days * 24 * H;
    const decisive = [...mine].reverse().find((c) => c.status === "ok" || c.status === "low");
    let since_: string | null = null;
    if (decisive) {
      since_ = decisive.created_at;
      for (let i = mine.indexOf(decisive); i >= 0; i--) {
        const c = mine[i]!;
        if (c.status === decisive.status) since_ = c.created_at;
        else if (c.status === "ok" || c.status === "low") break;
      }
    }
    const champ = m.versions.find((v) => v.aliases.includes("champion")) ?? null;
    const baseline = champ?.metrics.accuracy ?? null;
    const p = m.policy;
    return {
      model_name: m.name,
      state: decisive ? (decisive.status as "ok" | "low") : "unknown",
      state_since: since_,
      state_version: decisive?.model_version ?? null,
      enabled: p.accuracy_enabled ?? true,
      action: p.accuracy_action ?? "alert",
      floor: p.accuracy_floor ?? null,
      drop: p.accuracy_drop ?? null,
      window_hours: p.accuracy_window_hours ?? 24,
      min_labels: p.accuracy_min_labels ?? 30,
      champion_version: champ?.version ?? null,
      baseline,
      threshold: accuracyThreshold(p.accuracy_floor ?? null, p.accuracy_drop ?? null, baseline),
      latest: mine.at(-1) ?? null,
      checks: mine.filter((c) => Date.parse(c.created_at) >= since),
    };
  }

  private buildVersion(m: ModelRec, spec: VersionSpec, retrainAt: number | null) {
    const def = m.def;
    let createdMs = this.ago(spec.createdHoursAgo);
    let promotedMs = spec.promotedHoursAgo !== undefined ? this.ago(spec.promotedHoursAgo) : null;
    if (spec.fromDriftRetrain) {
      // Fallback keeps the story coherent even if no report crossed the threshold.
      retrainAt ??= this.ago(86);
      createdMs = retrainAt + 19_000;
      promotedMs = retrainAt + 21_000;
    }
    const nTest = Math.round(spec.nTrain / 4);
    const metrics = {
      ...metricsFor(spec.accuracy, `${m.name}-v${spec.version}`, def.classNames.length),
      ...spec.metricOverrides,
    };
    const runId = runIdFor(m.name, spec.version);
    const prevChampion = [...m.versions].reverse().find((v) => v.status === "champion");
    const decision = decisionFor({
      candidate: m.policy.promotion_metric === "f1_macro" ? metrics.f1_macro! : spec.accuracy,
      champion: spec.comparedChampion ?? null,
      metric: m.policy.promotion_metric,
      minDelta: m.policy.promotion_min_delta,
      candidateMetrics: metrics,
      championMetrics: prevChampion?.metrics ?? null,
      policy: m.policy,
    });
    // Like the API: the gate's message becomes the reason of a version it rejects or promotes
    // automatically ("auto: …"); a manual promotion records the person's own reason.
    const reason =
      spec.status === "rejected"
        ? decision.message
        : promotedMs && spec.promotedBy === AUTOPILOT
          ? `auto: ${decision.message}`
          : (spec.reason ?? null);
    const v: VersionRec = {
      version: spec.version,
      run_id: runId,
      aliases: [],
      status: spec.status === "champion" || spec.status === "archived" ? "champion" : spec.status,
      metrics,
      params: {
        algorithm: spec.algorithm,
        ...Object.fromEntries(Object.entries(spec.hyperparams).map(([k, val]) => [k, String(val)])),
        test_size: "0.2",
        seed: "42",
        n_train: String(spec.nTrain),
        n_test: String(nTest),
        n_production_rows: String(spec.nProduction),
      },
      tags: {
        "driftwise.status": spec.status,
        "driftwise.trigger": spec.trigger,
        "mlflow.user": spec.createdBy,
        ...(spec.promotedBy && promotedMs
          ? { "driftwise.promoted_by": spec.promotedBy, "driftwise.promoted_at": iso(promotedMs) }
          : {}),
        ...(reason ? { "driftwise.reason": reason } : {}),
      },
      algorithm: spec.algorithm,
      created_at: iso(createdMs),
      promoted_at: promotedMs ? iso(promotedMs) : null,
      promoted_by: promotedMs ? (spec.promotedBy ?? null) : null,
      reason,
      n_train: spec.nTrain,
      n_production_rows: spec.nProduction,
      trigger: spec.trigger,
      confusion_matrix: confusionMatrix(
        nTest,
        spec.accuracy,
        def.classNames.length,
        def.priors,
        `${m.name}-${spec.version}`,
      ),
      class_names: def.classNames,
      feature_importance: importanceFor(
        m.importance,
        def.features.map((f) => f.name),
        `${m.name}-${spec.version}`,
      ),
      createdMs,
      promotedMs,
    };
    // Chronological alias bookkeeping.
    if (promotedMs) {
      if (prevChampion) {
        prevChampion.status = "archived";
        prevChampion.tags["driftwise.status"] = "archived";
        m.versions.forEach(
          (x) => (x.aliases = x.aliases.filter((a) => a !== "previous" && a !== "champion")),
        );
        prevChampion.aliases = ["previous"];
      }
      v.aliases = ["champion"];
      v.status = "champion";
    } else if (spec.status === "candidate") {
      v.aliases = ["challenger"];
    }
    m.versions.push(v);

    // Run in MLflow.
    this.runs.push(this.makeRun(m, v, spec.createdBy, createdMs));

    // Training job + events.
    const rj = spec.fromDriftRetrain
      ? this.jobs.find((j) => j.type === "retrain_pipeline" && j.model_name === m.name)
      : undefined;
    const lastReport = rj
      ? this.reports.filter((r) => r.model === m.name && r.t <= rj.createdMs).at(-1)
      : undefined;
    if (rj && lastReport) {
      rj.plannedLogs = [
        ...this.driftLogs(m, lastReport, 0, 0.3),
        ...this.trainLogs(m, v, decision, true, 0.3),
      ];
      rj.result = {
        report_id: lastReport.id,
        dataset_drift: true,
        drift_share: lastReport.share,
        version: v.version,
        metrics,
        decision,
        promoted: true,
      };
      rj.logs = renderLogs(rj.plannedLogs, rj.durationMs);
    } else {
      this.historicJob({
        type: "train",
        model: m,
        trigger:
          spec.trigger === "seed" ? "seed" : spec.trigger === "schedule" ? "schedule" : "manual",
        createdMs: createdMs - 16_000,
        durationMs: 15_200,
        createdBy: spec.createdBy,
        params: {
          algorithm: spec.algorithm,
          hyperparams: spec.hyperparams,
          include_feedback: spec.nProduction > 0,
          auto_promote: m.policy.auto_promote,
        },
        logs: this.trainLogs(m, v, decision, !!promotedMs && spec.promotedBy === AUTOPILOT),
        result: {
          version: v.version,
          metrics,
          decision,
          promoted: !!promotedMs && spec.promotedBy === AUTOPILOT,
        },
      });
    }
    this.event({
      type: "model.trained",
      severity: "info",
      model_name: m.name,
      title: `${m.name} v${v.version} trained`,
      message: `${spec.algorithm.replace(/_/g, " ")} · accuracy ${(spec.accuracy * 100).toFixed(1)}% on ${nTest} held-out rows${spec.nProduction ? ` · ${spec.nProduction} labelled production rows` : ""}.${spec.status === "candidate" ? " Passed the gate; auto-promote is off, so it awaits review." : ""}`,
      payload: { version: v.version, run_id: runId },
      actor: spec.createdBy,
      at: createdMs,
    });
    if (promotedMs) {
      this.event({
        type: "model.promoted",
        severity: "success",
        model_name: m.name,
        title: `v${v.version} promoted to champion`,
        message: reason ?? "Promoted.",
        payload: { version: v.version, previous: prevChampion?.version ?? null },
        actor: spec.promotedBy ?? ADMIN,
        at: promotedMs,
      });
    } else if (spec.status === "rejected") {
      this.event({
        type: "model.rejected",
        severity: "warning",
        model_name: m.name,
        title: `v${v.version} rejected by promotion gate`,
        message: reason ?? "Rejected.",
        payload: { version: v.version },
        actor: AUTOPILOT,
        at: createdMs + 2000,
      });
    }
  }

  private makeRun(
    m: ModelRec,
    v: Pick<VersionRec, "version" | "run_id" | "metrics" | "params" | "algorithm" | "tags">,
    user: string,
    startMs: number,
    status = "FINISHED",
    runName?: string,
  ): RunRec {
    const durationS = 9 + hash01(v.run_id ?? "", "d") * 14;
    const steps = 20;
    const r = rngFor("hist", v.run_id ?? "");
    const finalAcc = v.metrics.accuracy ?? 0.9;
    const history: Record<string, T.MetricPoint[]> = {};
    const lossName = v.algorithm === "random_forest" ? "oob_error" : "train_loss";
    history[lossName] = Array.from({ length: steps }, (_, i) => ({
      step: (i + 1) * (v.algorithm === "random_forest" ? 10 : 10),
      value: round(
        (v.algorithm === "random_forest"
          ? (1 - finalAcc) * 1.1
          : (v.metrics.log_loss ?? 0.1) * 0.8) +
          Math.exp(-i / 4) * 0.5 * r.range(0.9, 1.1),
        4,
      ),
      timestamp: startMs + (i * (durationS * 1000)) / steps,
    }));
    history.val_accuracy = Array.from({ length: steps }, (_, i) => ({
      step: (i + 1) * 10,
      value: round(
        Math.min(0.999, finalAcc - Math.exp(-i / 3.5) * 0.22 + r.range(-0.006, 0.006)),
        4,
      ),
      timestamp: startMs + (i * (durationS * 1000)) / steps,
    }));
    for (const [k, val] of Object.entries(v.metrics))
      history[k] = [{ step: 0, value: val, timestamp: startMs + durationS * 1000 }];
    return {
      run_id: v.run_id ?? runIdFor(m.name, startMs),
      run_name: runName ?? `${m.name}-v${v.version}`,
      experiment_id: String(this.models.indexOf(m) + 1),
      experiment_name: `driftwise/${m.name}`,
      status,
      start_time: iso(startMs),
      end_time: iso(startMs + durationS * 1000),
      duration_s: round(durationS, 1),
      metrics: v.metrics,
      params: v.params,
      tags: {
        ...v.tags,
        "mlflow.user": user,
        "mlflow.source.name": "driftwise.worker",
        "driftwise.model": m.name,
      },
      model_name: m.name,
      model_version: v.version,
      metric_history: history,
      artifacts: [
        "model/MLmodel",
        "model/model.pkl",
        "model/conda.yaml",
        "model/python_env.yaml",
        "model/requirements.txt",
        "model/input_example.json",
        "confusion_matrix.json",
        "feature_importance.json",
        "schema.json",
      ],
      startMs,
    };
  }

  private makeReport(
    m: ModelRec,
    t: number,
    shifts: Record<string, number>,
    windowHours: number,
  ): ReportRec {
    const def = m.def;
    const nCurrent = Math.round(m.rate * windowHours * 0.92);
    const nReference = def.nRows;
    const features = def.features.map((feat) =>
      featureDrift({
        def,
        feat,
        shift: shifts[feat.name] ?? 0,
        nReference,
        nCurrent,
        seed: `${m.name}-${t}`,
        thresholds: {
          ...DEFAULT_THRESHOLDS,
          ks_pvalue: m.policy.ks_pvalue_threshold,
          psi: m.policy.psi_threshold,
        },
      }),
    );
    const nDrifted = features.filter((f) => f.drifted).length;
    const share = round(nDrifted / features.length, 4);
    const maxShift = Math.max(0, ...Object.values(shifts));
    const refPred = def.priors;
    const curPred = def.priors.map((p, i) =>
      i === def.priors.length - 1
        ? p + maxShift * 0.18
        : p - (maxShift * 0.18) / (def.priors.length - 1),
    );
    const champ = [...m.versions].reverse().find((v) => v.promotedMs !== null && v.promotedMs <= t);
    return {
      id: ++this.seq.report,
      model: m.name,
      version: champ?.version ?? null,
      t,
      windowHours,
      nReference,
      nCurrent,
      features,
      prediction: predictionDrift(def.classNames, refPred, curPred, nReference, nCurrent),
      datasetDrift: share >= m.policy.drift_share_threshold,
      share,
      nDrifted,
    };
  }

  private historicJob(input: {
    type: T.JobType;
    model: ModelRec | null;
    trigger: T.JobTrigger;
    createdMs: number;
    durationMs: number;
    createdBy: string;
    params: T.JobParams;
    logs: [number, string][];
    result: T.JobResult | null;
    status?: T.JobStatus;
    error?: string;
  }): JobRec {
    const started = input.createdMs + 600 + hash01(input.createdMs) * 900;
    const finished = started + input.durationMs;
    const job: JobRec = {
      id: 0,
      type: input.type,
      model_name: input.model?.name ?? "",
      status: input.status ?? "succeeded",
      trigger: input.trigger,
      params: input.params,
      result: input.result,
      error: input.error ?? null,
      logs: null,
      progress: 1,
      created_by: input.createdBy,
      created_at: iso(input.createdMs),
      started_at: iso(started),
      finished_at: iso(finished),
      duration_s: round(input.durationMs / 1000, 1),
      createdMs: input.createdMs,
      durationMs: input.durationMs,
      plannedLogs: input.logs,
      startedMs: started,
    };
    this.jobs.push(job);
    // Provisional id so callers can reference it; renumbered chronologically in finalizeHistory.
    job.id = 100_000 + this.jobs.length;
    return job;
  }

  private driftLogs(m: ModelRec, report: ReportRec, from = 0, to = 1): [number, string][] {
    const span = to - from;
    const at = (f: number) => from + f * span;
    const lines: [number, string][] = [
      [at(0), `INFO  job claimed by driftwise-worker-1 (drift_check, trigger=${"schedule"})`],
      [
        at(0.05),
        `INFO  window: last ${report.windowHours}h → ${iso(report.t - report.windowHours * H).slice(0, 16)}Z … ${iso(report.t).slice(0, 16)}Z`,
      ],
      [
        at(0.15),
        `INFO  reference: ${report.nReference} rows · production window: ${report.nCurrent.toLocaleString("en-US")} rows (min_samples ${m.policy.min_samples})`,
      ],
      [
        at(0.3),
        `INFO  thresholds: ks_pvalue<${m.policy.ks_pvalue_threshold} (psi≥0.1) | psi≥${m.policy.psi_threshold} | dataset share≥${m.policy.drift_share_threshold}`,
      ],
      [
        at(0.35),
        `INFO  ${"feature".padEnd(30)} ${"KS".padStart(6)} ${"p-value".padStart(9)} ${"PSI".padStart(7)} ${"JS".padStart(6)}  drifted`,
      ],
    ];
    const shown = report.features.slice(0, 14);
    shown.forEach((f, i) => {
      lines.push([
        at(0.38 + (0.4 * i) / shown.length),
        `INFO  ${f.feature.padEnd(30)} ${f.ks_statistic.toFixed(3).padStart(6)} ${f.p_value.toExponential(1).padStart(9)} ${f.psi.toFixed(3).padStart(7)} ${f.js_distance.toFixed(3).padStart(6)}  ${f.drifted ? "YES" : "no"}`,
      ]);
    });
    if (report.features.length > shown.length)
      lines.push([
        at(0.8),
        `INFO  … ${report.features.length - shown.length} more features (all within thresholds)`,
      ]);
    lines.push([
      at(0.85),
      `${report.datasetDrift ? "WARN " : "INFO "} dataset drift: ${report.datasetDrift} (${report.nDrifted}/${report.features.length} features, share ${report.share.toFixed(2)})`,
    ]);
    lines.push([at(0.95), `INFO  stored drift report #${report.id}`]);
    if (to === 1) lines.push([1, `INFO  job finished`]);
    return lines;
  }

  private trainLogs(
    m: ModelRec,
    v: Pick<VersionRec, "version" | "metrics" | "params" | "algorithm" | "run_id">,
    decision: T.PromotionDecision,
    autoPromoted: boolean,
    from = 0,
  ): [number, string][] {
    const span = 1 - from;
    const at = (f: number) => from + f * span;
    const nTrain = Number(v.params.n_train ?? 0);
    const nProd = Number(v.params.n_production_rows ?? 0);
    const hyper = Object.fromEntries(
      Object.entries(v.params).filter(
        ([k]) =>
          !["algorithm", "test_size", "seed", "n_train", "n_test", "n_production_rows"].includes(k),
      ),
    );
    const lines: [number, string][] = [];
    if (from === 0) lines.push([0, `INFO  job claimed by driftwise-worker-1 (train)`]);
    lines.push(
      [
        at(0.04),
        `INFO  loading reference dataset '${m.datasetKey}' (${m.def.nRows} rows × ${m.def.features.length} features)`,
      ],
      [at(0.09), `INFO  include_feedback=${nProd > 0} → ${nProd} labelled production rows`],
      [
        at(0.12),
        `INFO  build_training_frame: ${nTrain + Number(v.params.n_test ?? 0)} rows (reference ${m.def.nRows}, production ${nProd}, max_feedback_fraction 0.70)`,
      ],
      [
        at(0.15),
        `INFO  stratified split test_size=0.2 seed=42 → train ${nTrain} / test ${v.params.n_test}`,
      ],
      [at(0.18), `INFO  fitting ${v.algorithm} ${hyperString(hyper)}`],
    );
    const stages = 5;
    for (let i = 1; i <= stages; i++) {
      const f = 0.18 + (0.5 * i) / stages;
      const loss = (0.9 * Math.exp(-i / 1.6) + (v.metrics.log_loss ?? 0.1) * 0.8).toFixed(4);
      lines.push([
        at(f),
        `INFO    ${v.algorithm === "random_forest" ? `trees ${i * 20}%` : `stage ${i}/${stages}`}  train_loss=${loss}`,
      ]);
    }
    const mt = v.metrics;
    lines.push(
      [
        at(0.74),
        `INFO  evaluation: accuracy=${mt.accuracy?.toFixed(4)} f1_macro=${mt.f1_macro?.toFixed(4)} log_loss=${mt.log_loss?.toFixed(4)} roc_auc_ovr=${mt.roc_auc_ovr?.toFixed(4)}`,
      ],
      [
        at(0.8),
        `INFO  logged run ${v.run_id?.slice(0, 12)}… to MLflow experiment 'driftwise/${m.name}'`,
      ],
      [at(0.85), `INFO  registered ${m.name} v${v.version} (status=candidate, alias=challenger)`],
      ...(decision.guardrails ?? []).map((g): [number, string] => [
        at(0.88),
        `${g.passed ? "INFO " : "WARN "} guardrail ${g.metric}: candidate ${g.candidate?.toFixed(4)} vs champion ${g.champion?.toFixed(4)} (tolerance ${g.tolerance}) → ${g.passed ? "pass" : "FAIL"}`,
      ]),
      [at(0.9), `INFO  promotion gate [${decision.reason}]: ${decision.message}`],
    );
    if (decision.promote && autoPromoted)
      lines.push([
        at(0.95),
        `INFO  auto_promote=true → alias 'champion' → v${v.version}; previous champion archived (alias 'previous')`,
      ]);
    else if (decision.promote)
      lines.push([
        at(0.95),
        `INFO  auto_promote=false → v${v.version} kept as challenger for manual review`,
      ]);
    else lines.push([at(0.95), `WARN  v${v.version} rejected; champion unchanged`]);
    lines.push([1, `INFO  job finished`]);
    return lines;
  }

  private buildDatasets() {
    for (const m of this.models) {
      const ds = this.addDataset({
        name: `${m.datasetKey}-reference`,
        model_name: m.name,
        kind: "reference",
        createdMs: m.createdMs + 2 * MIN,
        createdBy: ADMIN,
        generator: { def: m.def, seed: `${m.name}-ref`, withTarget: true },
        nRows: m.def.nRows,
      });
      m.referenceDatasetId = ds.id;
    }
    const iris = this.models[0]!;
    this.addDataset({
      name: "iris-production-labelled-week-50",
      model_name: iris.name,
      kind: "training",
      createdMs: this.ago(60),
      createdBy: EDITOR,
      generator: {
        def: iris.def,
        seed: "iris-wk50",
        withTarget: true,
        drift: { petal_length: 0.35, petal_width: 0.3 },
      },
      nRows: 412,
    });
    this.event({
      type: "dataset.uploaded",
      severity: "info",
      model_name: iris.name,
      title: "Dataset uploaded",
      message:
        "iris-production-labelled-week-50 · 412 rows validated against the iris-classifier schema.",
      payload: {},
      actor: EDITOR,
      at: this.ago(60),
    });
    const bc = this.models[1]!;
    this.addDataset({
      name: "bc-holdout-2026-q4",
      model_name: bc.name,
      kind: "upload",
      createdMs: this.ago(8 * 24),
      createdBy: EDITOR,
      generator: { def: bc.def, seed: "bc-q4", withTarget: true },
      nRows: 120,
    });
    this.event({
      type: "dataset.uploaded",
      severity: "info",
      model_name: bc.name,
      title: "Dataset uploaded",
      message:
        "bc-holdout-2026-q4 · 120 rows validated against the breast-cancer-screening schema.",
      payload: {},
      actor: EDITOR,
      at: this.ago(8 * 24),
    });
  }

  private addDataset(input: {
    name: string;
    model_name: string | null;
    kind: T.DatasetKind;
    createdMs: number;
    createdBy: string;
    generator?: DatasetRec["generator"];
    rows?: Record<string, number | string | null>[];
    nRows: number;
    columns?: string[];
  }): DatasetRec {
    const def = input.generator?.def;
    const columns =
      input.columns ??
      (def
        ? [...def.features.map((f) => f.name), ...(input.generator?.withTarget ? [def.target] : [])]
        : []);
    const rec: DatasetRec = {
      id: ++this.seq.dataset,
      name: input.name,
      model_name: input.model_name,
      kind: input.kind,
      n_rows: input.nRows,
      n_cols: columns.length,
      columns,
      created_by: input.createdBy,
      created_at: iso(input.createdMs),
      createdMs: input.createdMs,
      rows: input.rows ?? null,
      generator: input.generator,
    };
    this.datasets.push(rec);
    return rec;
  }

  private buildMiscHistory() {
    const [iris, bc, wine] = this.models as [ModelRec, ModelRec, ModelRec];
    // Seed job at the very beginning.
    this.historicJob({
      type: "seed_demo",
      model: iris,
      trigger: "seed",
      createdMs: iris.createdMs - 5 * MIN,
      durationMs: 48_000,
      createdBy: ADMIN,
      params: {},
      result: { models: 1 },
      logs: [
        [0, "INFO  seeding demo workspace"],
        [0.5, "INFO  created model iris-classifier on builtin 'iris'"],
        [1, "INFO  seed complete"],
      ],
    });
    // Simulated traffic runs.
    for (const [m, hAgo, drift, feats] of [
      [iris, 101, 0.4, ["petal_length", "petal_width"]],
      [wine, 50, 0.25, ["color_intensity", "hue"]],
      [bc, 30, 0, []],
      [iris, 7, 0, []],
    ] as [ModelRec, number, number, string[]][]) {
      const n = 400;
      this.historicJob({
        type: "simulate_traffic",
        model: m,
        trigger: "manual",
        createdMs: this.ago(hAgo),
        durationMs: 7400,
        createdBy: EDITOR,
        params: { n, drift, drift_features: feats, label_fraction: 0.5 },
        logs: this.simulateLogs(m, n, drift, feats, 0.5),
        result: { n, labeled: n / 2 },
      });
    }
    // A failed job for realism.
    const failedAt = this.ago(5 * 24 + 3);
    const err =
      "ValueError: Solver lbfgs failed to converge after 20 iterations (max_iter=20). Increase max_iter or scale the input data.";
    this.historicJob({
      type: "train",
      model: bc,
      trigger: "manual",
      createdMs: failedAt,
      durationMs: 4100,
      createdBy: EDITOR,
      status: "failed",
      error: err,
      params: {
        algorithm: "logistic_regression",
        hyperparams: { C: 0.1, max_iter: 20 },
        include_feedback: true,
      },
      logs: [
        [0, "INFO  job claimed by driftwise-worker-1 (train)"],
        [0.2, "INFO  loading reference dataset 'breast_cancer' (569 rows × 30 features)"],
        [0.4, "INFO  fitting logistic_regression {C: 0.1, max_iter: 20}"],
        [0.9, "ERROR training failed"],
        [0.92, "Traceback (most recent call last):"],
        [0.93, '  File "driftwise/core/training.py", line 142, in train'],
        [0.94, "    pipeline.fit(X_train, y_train)"],
        [1, err],
      ],
      result: null,
    });
    this.event({
      type: "job.failed",
      severity: "error",
      model_name: bc.name,
      title: "Training job failed",
      message: err,
      payload: {},
      actor: EDITOR,
      at: failedAt + 5000,
    });
    this.event({
      type: "policy.updated",
      severity: "info",
      model_name: bc.name,
      title: "Automation policy updated",
      message:
        "auto_promote turned off — promotions now require clinical review. Promotion metric set to f1_macro.",
      payload: { auto_promote: false },
      actor: ADMIN,
      at: this.ago(20 * 24),
    });
    bc.policy.updated_at = iso(this.ago(20 * 24));
    this.event({
      type: "api_key.created",
      severity: "info",
      model_name: null,
      title: "API key created",
      message: "ci-pipeline (dw_…) for admin@driftwise.dev",
      payload: {},
      actor: ADMIN,
      at: this.ago(30 * 24),
    });
    this.event({
      type: "api_key.created",
      severity: "info",
      model_name: null,
      title: "API key created",
      message: "traffic-simulator for editor@driftwise.dev",
      payload: {},
      actor: EDITOR,
      at: this.ago(14 * 24),
    });
    this.event({
      type: "api_key.revoked",
      severity: "warning",
      model_name: null,
      title: "API key revoked",
      message: "batch-scorer (legacy) revoked",
      payload: {},
      actor: ADMIN,
      at: this.ago(16 * 24),
    });
    this.event({
      type: "user.created",
      severity: "info",
      model_name: null,
      title: "User invited",
      message: "Sam Okafor (viewer) joined the workspace.",
      payload: {},
      actor: ADMIN,
      at: this.ago(21 * 24),
    });

    // Extra experiment runs (a hyper-parameter sweep that never became a version).
    const sweep = rngFor("sweep");
    for (let i = 0; i < 7; i++) {
      const depth = [3, 4, 5, 6, 8, 10, 12][i]!;
      const trees = [50, 100, 150, 200, 300, 400, 500][i]!;
      const acc = round(
        0.93 + 0.04 * Math.sin((depth / 12) * Math.PI) + sweep.range(-0.008, 0.008),
      );
      const runId = runIdFor("sweep", i);
      const status = i === 6 ? "FAILED" : "FINISHED";
      const run = this.makeRun(
        iris,
        {
          version: 0,
          run_id: runId,
          metrics: status === "FAILED" ? {} : metricsFor(acc, `sweep-${i}`, 3),
          algorithm: "random_forest",
          params: {
            algorithm: "random_forest",
            n_estimators: String(trees),
            max_depth: String(depth),
            test_size: "0.2",
            seed: "42",
          },
          tags: { "driftwise.sweep": "rf-depth-2026-11" },
        },
        EDITOR,
        this.ago(26 * 24 - i * 0.4),
        status,
        `rf-sweep-d${depth}-n${trees}`,
      );
      run.model_version = null;
      if (status === "FAILED") run.metric_history = {};
      this.runs.push(run);
    }
  }

  private simulateLogs(
    m: ModelRec,
    n: number,
    drift: number,
    feats: string[],
    labelFraction: number,
  ): [number, string][] {
    return [
      [0, "INFO  job claimed by driftwise-worker-1 (simulate_traffic)"],
      [0.08, `INFO  sampling ${n} rows from the ${m.datasetKey} reference with gaussian jitter`],
      [
        0.18,
        drift > 0
          ? `INFO  applying drift=${drift.toFixed(2)} to ${feats.join(", ")} (means +${(drift * 2).toFixed(2)} sd, spread ×${(1 + drift / 2).toFixed(2)})`
          : "INFO  no drift applied (drift=0.00)",
      ],
      [0.6, `INFO  sent ${n} predictions to champion via PredictionService`],
      [
        0.85,
        `INFO  labelled ${Math.round(n * labelFraction)} predictions (label_fraction ${labelFraction}, noise 0.05)`,
      ],
      [1, "INFO  job finished"],
    ];
  }

  /** Renumber jobs and events chronologically and add the live "running now" job. */
  private finalizeHistory() {
    this.jobs.sort((a, b) => a.createdMs - b.createdMs);
    const idMap = new Map<number, number>();
    this.jobs.forEach((j, i) => {
      idMap.set(j.id, i + 1);
      j.id = i + 1;
    });
    this.seq.job = this.jobs.length;
    for (const j of this.jobs) {
      if (j.result?.retrain_job_id)
        j.result.retrain_job_id = idMap.get(j.result.retrain_job_id) ?? j.result.retrain_job_id;
      j.plannedLogs = j.plannedLogs.map(([f, line]) => [
        f,
        line.replace(/#(1\d{5})/g, (_, n: string) => `#${idMap.get(Number(n)) ?? n}`),
      ]);
      j.logs = renderLogs(j.plannedLogs, j.durationMs);
    }
    for (const e of this.pendingEvents) {
      if (e.payload && typeof e.payload.job_id === "number")
        e.payload.job_id = idMap.get(e.payload.job_id) ?? e.payload.job_id;
      e.message = e.message.replace(
        /#(1\d{5})/g,
        (_, n: string) => `#${idMap.get(Number(n)) ?? n}`,
      );
    }
    this.pendingEvents.sort((a, b) => a.created_at.localeCompare(b.created_at));
    this.events = this.pendingEvents.map((e) => ({ ...e, id: ++this.seq.event }));
    this.pendingEvents = [];

    // The job that is running right now: wine retrains with gradient boosting.
    const wine = this.models[2]!;
    this.enqueue({
      type: "train",
      model: wine,
      params: {
        algorithm: "gradient_boosting",
        hyperparams: { n_estimators: 200, learning_rate: 0.05, max_depth: 3 },
        include_feedback: true,
      },
      createdBy: ADMIN,
      trigger: "manual",
      createdMs: this.bootMs - 42_000,
      startedMs: this.bootMs - 40_000,
      durationMs: 150_000,
      forcedAccuracy: 0.9806,
    });
  }

  // --- generated predictions -------------------------------------------------

  private rowLite(m: ModelRec, modelIdx: number, idx: number) {
    // binary search over cumulative newest-first counts
    let lo = 0;
    let hi = m.cumulative.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (m.cumulative[mid]! > idx) hi = mid;
      else lo = mid + 1;
    }
    const bucket = m.buckets.length - 1 - lo;
    const b = m.buckets[bucket]!;
    const within = idx - (lo > 0 ? m.cumulative[lo - 1]! : 0);
    const span = bucket === m.buckets.length - 1 ? Math.max(1, this.bootMs - b.t) : H;
    const t = b.t + span - ((within + hash01("off", modelIdx, idx)) / Math.max(1, b.count)) * span;
    const hoursAgo = (this.bootMs - t) / H;
    const trueClass = sampleClass(m.def, hash01("cls", modelIdx, idx));
    const acc = m.story ? m.story.accuracy(hoursAgo, m.retrainedHoursAgo) : 0.94;
    const correct = hash01("ok", modelIdx, idx) < acc;
    const k = m.def.classNames.length;
    let pred = trueClass;
    if (!correct)
      pred =
        k === 2
          ? 1 - trueClass
          : trueClass === 0
            ? 1
            : trueClass === k - 1
              ? k - 2
              : trueClass + (hash01("nb", modelIdx, idx) < 0.5 ? 1 : -1);
    const labeled = hoursAgo > 1.5 && hash01("lab", modelIdx, idx) < m.labelFraction;
    return { bucket, t, trueClass, pred, correct, labeled };
  }

  private generatedPrediction(m: ModelRec, idx: number): T.Prediction {
    const modelIdx = this.models.indexOf(m);
    const lite = this.rowLite(m, modelIdx, idx);
    const hoursAgo = (this.bootMs - lite.t) / H;
    const drift: Record<string, number> = {};
    if (m.story) for (const f of m.def.features) drift[f.name] = m.story.drift(hoursAgo, f.name);
    const rng = rngFor("row", modelIdx, idx);
    const features = sampleRow(m.def, rng, lite.trueClass, drift);
    const top = 0.56 + 0.43 * rng.float();
    const k = m.def.classNames.length;
    const probs: Record<string, number> = {};
    const rest = (1 - top) / (k - 1);
    m.def.classNames.forEach(
      (c, i) => (probs[c] = round(i === lite.pred ? top : rest * rng.range(0.5, 1.5), 4)),
    );
    const total = Object.values(probs).reduce((a, b) => a + b, 0);
    for (const c of Object.keys(probs)) probs[c] = round(probs[c]! / total, 4);
    const id = predictionId(modelIdx, idx);
    const fb = m.feedback.get(id);
    const label = fb
      ? fb.label
      : lite.labeled
        ? m.def.classNames[lite.correct ? lite.pred : lite.trueClass]!
        : null;
    const labelAt = fb
      ? iso(fb.at)
      : lite.labeled
        ? iso(lite.t + (0.5 + hash01("la", idx) * 6) * H)
        : null;
    const version =
      [...m.versions].reverse().find((v) => v.promotedMs !== null && v.promotedMs <= lite.t)
        ?.version ??
      m.versions[0]?.version ??
      1;
    const prediction = m.def.classNames[lite.pred]!;
    const b = m.buckets[lite.bucket]!;
    this.loggedProbabilities.set(JSON.stringify(features), Object.values(probs));
    return {
      id,
      model_name: m.name,
      model_version: version,
      features,
      prediction,
      class_index: lite.pred,
      probabilities: probs,
      latency_ms: round(b.avg * (0.6 + rng.float() * 0.9), 2),
      source: hash01("src", idx) < 0.82 ? "api" : "simulator",
      created_at: iso(lite.t),
      label,
      label_at: label ? labelAt : null,
      correct: label === null ? null : label === prediction,
    };
  }

  // --- job engine ------------------------------------------------------------

  enqueue(input: {
    type: T.JobType;
    model: ModelRec;
    params: T.JobParams;
    createdBy: string;
    trigger: T.JobTrigger;
    createdMs?: number;
    startedMs?: number;
    durationMs?: number;
    forcedAccuracy?: number;
  }): JobRec {
    const now = Date.now();
    const durations: Record<T.JobType, number> = {
      train: 12_000,
      drift_check: 5_000,
      retrain_pipeline: 16_000,
      simulate_traffic: 7_000,
      seed_demo: 9_000,
      batch_predict: 6_000,
      accuracy_check: 3_000,
      tune: 30_000,
      demo_story: 6_000,
    };
    const job: JobRec = {
      id: ++this.seq.job,
      type: input.type,
      model_name: input.model.name,
      status: input.startedMs ? "running" : "queued",
      trigger: input.trigger,
      params: input.params,
      result: null,
      error: null,
      logs: "",
      progress: 0,
      created_by: input.createdBy,
      created_at: iso(input.createdMs ?? now),
      started_at: input.startedMs ? iso(input.startedMs) : null,
      finished_at: null,
      duration_s: null,
      createdMs: input.createdMs ?? now,
      durationMs: input.durationMs ?? durations[input.type],
      plannedLogs: [],
      startedMs: input.startedMs ?? null,
    };
    this.planJob(job, input.model, input.forcedAccuracy);
    this.jobs.push(job);
    this.tick();
    return job;
  }

  /** Decide a job's outcome up front, so logs can stream while it "runs". */
  private planJob(job: JobRec, m: ModelRec, forcedAccuracy?: number) {
    const r = rngFor("plan", job.id, m.name);
    const trainPlan = (
      from: number,
      chosen?: { algorithm: T.Algorithm; hyperparams: T.TrainJobParams["hyperparams"] },
    ) => {
      const params = { ...(job.params as T.TrainJobParams), ...chosen };
      const champ = m.versions.find((v) => v.aliases.includes("champion")) ?? null;
      const algorithm = params.algorithm ?? (champ?.algorithm as T.Algorithm) ?? "random_forest";
      const base = champ?.metrics.accuracy ?? 0.93;
      const acc = forcedAccuracy ?? round(Math.min(0.995, base + r.range(-0.012, 0.016)));
      const version = Math.max(0, ...m.versions.map((v) => v.version)) + 1;
      const nProd =
        params.include_feedback === false
          ? 0
          : Math.round(m.generatedTotal * m.labelFraction * 0.06) +
            m.live.filter((p) => p.label).length;
      const nTrain = Math.round((m.def.nRows + nProd) * 0.8);
      const metrics = metricsFor(acc, `${m.name}-v${version}-${job.id}`, m.def.classNames.length);
      const metric = m.policy.promotion_metric;
      const champValue = champ ? (champ.metrics[metric] ?? null) : null;
      const candValue = metrics[metric] ?? acc;
      const decision = decisionFor({
        candidate: candValue,
        champion: champValue,
        metric,
        minDelta: m.policy.promotion_min_delta,
        candidateMetrics: metrics,
        championMetrics: champ?.metrics ?? null,
        policy: m.policy,
      });
      const autoPromote = params.auto_promote ?? m.policy.auto_promote;
      const hyper = { ...(params.hyperparams ?? {}) };
      const v: Pick<VersionRec, "version" | "metrics" | "params" | "algorithm" | "run_id"> = {
        version,
        metrics,
        algorithm,
        run_id: runIdFor(m.name, version, job.id),
        params: {
          algorithm,
          ...Object.fromEntries(Object.entries(hyper).map(([k, val]) => [k, String(val)])),
          test_size: "0.2",
          seed: "42",
          n_train: String(nTrain),
          n_test: String(Math.round(nTrain / 4)),
          n_production_rows: String(nProd),
          "dataset.reference_dataset_id": String(m.referenceDatasetId ?? ""),
          "dataset.n_production_rows": String(nProd),
        },
      };
      return {
        logs: this.trainLogs(m, v, decision, autoPromote && decision.promote, from),
        v,
        decision,
        autoPromote,
        nTrain,
        nProd,
      };
    };
    const driftPlan = () => {
      const params = job.params as T.DriftCheckJobParams;
      const windowHours = params.window_hours ?? m.policy.window_hours;
      const shifts: Record<string, number> = {};
      const injectedFresh = m.injected && Date.now() - m.injected.at < windowHours * H;
      for (const f of m.def.features) {
        const base = m.story ? m.story.drift(0, f.name) : 0;
        shifts[f.name] = Math.max(base, injectedFresh ? (m.injected!.features[f.name] ?? 0) : 0);
      }
      return { shifts, windowHours };
    };

    if (job.type === "train") {
      const plan = trainPlan(0);
      job.plannedLogs = plan.logs;
      job.effect = () => this.applyTrain(m, job, plan);
      this.planChecks(job, m, plan.nProd);
    } else if (job.type === "tune") {
      const tuning = this.planTuning(job, m);
      const best = tuning.trials[tuning.best_index!]!;
      const plan = trainPlan(0.72, { algorithm: best.algorithm, hyperparams: best.hyperparams });
      const trialLines: [number, string][] = tuning.trials.map((t, i) => [
        0.05 + (0.65 * (i + 1)) / tuning.trials.length,
        `INFO  Trial ${i + 1}/${tuning.trials.length} ${t.algorithm} ${Object.keys(t.hyperparams).length ? hyperString(t.hyperparams) : "defaults"}: ${tuning.metric} ${(t.metrics[tuning.metric] ?? 0).toFixed(4)}`,
      ]);
      job.plannedLogs = [
        [0, "INFO  job claimed by driftwise-worker-1 (tune)"],
        [
          0.03,
          `INFO  Tuning ${m.name}: ${tuning.algorithms.join(", ")}, up to ${tuning.max_trials} trial(s) each, ${tuning.search} search, ${tuning.time_budget_s}s budget, seed ${tuning.seed}, by ${tuning.metric}`,
        ],
        ...trialLines,
        [
          0.71,
          `INFO  Best: ${best.algorithm} ${Object.keys(best.hyperparams).length ? hyperString(best.hyperparams) : "defaults"} (trial ${best.index + 1}); training it on all training rows`,
        ],
        ...plan.logs.filter(([f]) => f > 0),
      ];
      job.tuning = { ...tuning, trials: [], running: true };
      job.effect = () => ({ ...this.applyTrain(m, job, plan), tuning });
      this.planChecks(job, m, plan.nProd);
    } else if (job.type === "drift_check" || job.type === "retrain_pipeline") {
      const { shifts, windowHours } = driftPlan();
      const preview = this.makeReport(m, Date.now(), shifts, windowHours);
      this.seq.report--; // preview only; real id assigned on completion
      const retrainParams = job.params as T.RetrainJobParams;
      // A retrain queued by an accuracy check trains whatever the drift check finds.
      const force =
        job.type === "retrain_pipeline" &&
        (!!retrainParams.force || retrainParams.accuracy_check_id !== undefined);
      const willTrain = job.type === "retrain_pipeline" && (preview.datasetDrift || force);
      const plan = willTrain ? trainPlan(0.35) : null;
      const driftLines = this.driftLogs(
        m,
        { ...preview, id: this.seq.report + 1 },
        0,
        willTrain ? 0.32 : job.type === "retrain_pipeline" ? 0.9 : 1,
      );
      if (job.type === "retrain_pipeline" && !willTrain)
        driftLines.push(
          [0.95, "INFO  no drift and force=false → skipping retrain"],
          [1, "INFO  job finished"],
        );
      if (willTrain && !preview.datasetDrift)
        driftLines.push([0.33, "INFO  force=true → retraining even though no drift was detected"]);
      job.plannedLogs = [...driftLines, ...(plan ? plan.logs : [])];
      if (plan) this.planChecks(job, m, plan.nProd, 0.34);
      job.effect = () => {
        const report = this.makeReport(m, Date.now(), shifts, windowHours);
        this.reports.push(report);
        this.afterDriftReport(m, report, job);
        const res: T.JobResult = {
          report_id: report.id,
          dataset_drift: report.datasetDrift,
          drift_share: report.share,
        };
        if (
          job.type === "drift_check" &&
          report.datasetDrift &&
          m.policy.auto_retrain &&
          !this.jobs.some(
            (j) =>
              j.model_name === m.name &&
              j.type === "retrain_pipeline" &&
              (j.status === "queued" || j.status === "running"),
          )
        ) {
          const rj = this.enqueue({
            type: "retrain_pipeline",
            model: m,
            params: { include_feedback: m.policy.include_feedback },
            createdBy: AUTOPILOT,
            trigger: "drift",
          });
          res.retrain_job_id = rj.id;
          this.addEvent({
            type: "retrain.triggered",
            severity: "info",
            model_name: m.name,
            title: "Automatic retrain triggered",
            message: `Drift report #${report.id} exceeded the policy threshold; retrain_pipeline job #${rj.id} queued.`,
            payload: { job_id: rj.id },
            actor: AUTOPILOT,
          });
        }
        if (plan) return { ...res, ...this.applyTrain(m, job, plan) };
        return res;
      };
    } else if (job.type === "simulate_traffic") {
      const p = job.params as T.SimulateTrafficJobParams;
      const n = Math.max(1, Math.min(5000, Number(p.n ?? 200)));
      const drift = Number(p.drift ?? 0);
      const feats = p.drift_features?.length
        ? p.drift_features
        : drift > 0
          ? m.def.features.slice(0, 2).map((f) => f.name)
          : [];
      const lf = Number(p.label_fraction ?? 0.5);
      job.plannedLogs = this.simulateLogs(m, n, drift, feats, lf);
      job.effect = () => this.applySimulate(m, n, drift, feats, lf);
    } else if (job.type === "accuracy_check") {
      job.plannedLogs = [
        [0, `INFO  Counting labelled predictions of the champion of ${m.name}`],
        [1, "INFO  job finished"],
      ];
      job.effect = () => this.applyAccuracyCheck(m, job);
    } else if (job.type === "demo_story") {
      const p = job.params as Required<Pick<T.DemoStoryRequest, "n" | "drift" | "retrain">> & {
        drift_features: string[];
      };
      const feats = p.drift_features.length ? p.drift_features : m.def.features.map((f) => f.name);
      job.plannedLogs = [
        [0, `INFO  Step 1 of 4: sending ${p.n} simulated requests to ${m.name}`],
        [0.7, "INFO  Step 2 of 4: checking the simulated traffic for drift"],
        [1, "INFO  job finished"],
      ];
      job.effect = () => this.applyDemoStory(m, job, p.n, p.drift, feats, p.retrain);
    } else if (job.type === "batch_predict") {
      const p = job.params as T.BatchPredictJobParams;
      job.plannedLogs = [
        [0, `INFO  Scoring ${p.n_rows} rows with version ${p.version}`],
        [1, "INFO  job finished"],
      ];
      job.effect = () => this.applyBatch(m, p);
    } else {
      job.plannedLogs = [
        [0, "INFO  job claimed"],
        [0.5, "INFO  demo workspace already seeded — nothing to do"],
        [1, "INFO  job finished"],
      ];
      job.effect = () => ({ skipped: true });
    }
  }

  /** Same columns as the API (`services/batch.py`). */
  private applyBatch(m: ModelRec, p: T.BatchPredictJobParams): T.JobResult {
    const { columns, rows } = this.batchFiles.get(p.file)!;
    this.batchFiles.delete(p.file);
    const classes = m.def.classNames;
    const quote = (v: string | number) => {
      const text = String(v);
      const risky = /^\s*[=+\-@]/.test(text) && Number.isNaN(Number(text));
      const safe = risky ? `'${text}` : text;
      return /[",\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
    };
    let failed = 0;
    const lines = rows.map((cells) => {
      const row: Record<string, number> = {};
      const problems: string[] = [];
      for (const f of m.def.features) {
        const text = cells[columns.indexOf(f.name)] ?? "";
        row[f.name] = Number(text);
        if (!text) problems.push(`${f.name} is empty`);
        else if (!Number.isFinite(row[f.name])) problems.push(`${f.name} is not a number`);
      }
      if (problems.length) {
        failed++;
        return [...cells, "", ...classes.map(() => ""), "", problems.join(", ")];
      }
      const probs = predictProba(m.def, row);
      const best = classes[probs.indexOf(Math.max(...probs))]!;
      return [...cells, best, ...probs.map((x) => round(x, 6)), p.version, ""];
    });
    if (failed === rows.length) throw new Error("No row could be scored.");
    const header = [
      ...columns,
      "prediction",
      ...classes.map((c) => `probability_${c}`),
      "model_version",
      "error",
    ];
    this.batchResults.set(
      p.file,
      [header, ...lines].map((l) => l.map(quote).join(",") + "\n").join(""),
    );
    return {
      model_version: p.version,
      n_rows: rows.length,
      n_failed: failed,
      expires_at: iso(Date.now() + 7 * 24 * H),
    };
  }

  private applyTrain(
    m: ModelRec,
    job: JobRec,
    plan: {
      v: Pick<VersionRec, "version" | "metrics" | "params" | "algorithm" | "run_id">;
      decision: T.PromotionDecision;
      autoPromote: boolean;
      nTrain: number;
      nProd: number;
    },
  ): T.JobResult {
    const now = Date.now();
    const { v: pv, decision } = plan;
    const promoted = decision.promote && plan.autoPromote;
    const nTest = Math.round(plan.nTrain / 4);
    const v: VersionRec = {
      version: pv.version,
      run_id: pv.run_id,
      aliases: [],
      status: decision.promote ? "candidate" : "rejected",
      metrics: pv.metrics,
      params: pv.params,
      tags: {
        "driftwise.status": decision.promote ? "candidate" : "rejected",
        "driftwise.trigger": job.trigger,
        "mlflow.user": job.created_by ?? "",
      },
      algorithm: pv.algorithm,
      created_at: iso(now),
      promoted_at: null,
      promoted_by: null,
      reason: decision.message,
      n_train: plan.nTrain,
      n_production_rows: plan.nProd,
      trigger: job.trigger,
      confusion_matrix: confusionMatrix(
        nTest,
        pv.metrics.accuracy ?? 0.9,
        m.def.classNames.length,
        m.def.priors,
        `${m.name}-${pv.version}-${job.id}`,
      ),
      class_names: m.def.classNames,
      feature_importance: importanceFor(
        m.importance,
        m.def.features.map((f) => f.name),
        `${m.name}-${pv.version}-${job.id}`,
      ),
      createdMs: now,
      promotedMs: null,
    };
    m.versions.forEach((x) => (x.aliases = x.aliases.filter((a) => a !== "challenger")));
    if (decision.promote) v.aliases = ["challenger"];
    m.versions.push(v);
    this.runs.push(this.makeRun(m, v, job.created_by ?? ADMIN, now - job.durationMs * 0.6));
    this.addEvent({
      type: "model.trained",
      severity: "info",
      model_name: m.name,
      title: `${m.name} v${v.version} trained`,
      message: `${v.algorithm.replace(/_/g, " ")} · accuracy ${((v.metrics.accuracy ?? 0) * 100).toFixed(1)}%${plan.nProd ? ` · ${plan.nProd} labelled production rows` : ""}.${decision.promote && !promoted ? " Passed the gate; auto-promote is off, so it awaits review." : ""}`,
      payload: { version: v.version, job_id: job.id },
      actor: job.created_by,
    });
    if (promoted) {
      this.promote(m, v.version, AUTOPILOT, `auto: ${decision.message}`);
    } else if (!decision.promote) {
      this.addEvent({
        type: "model.rejected",
        severity: "warning",
        model_name: m.name,
        title: `v${v.version} rejected by promotion gate`,
        message: decision.message,
        payload: { version: v.version },
        actor: AUTOPILOT,
      });
    }
    m.updatedMs = now;
    return { version: v.version, metrics: v.metrics, decision, promoted };
  }

  private afterDriftReport(m: ModelRec, report: ReportRec, job: JobRec) {
    const prev = this.reports.filter((r) => r.model === m.name && r.id !== report.id).at(-1);
    if (report.datasetDrift && !prev?.datasetDrift) {
      this.addEvent({
        type: "drift.detected",
        severity: "warning",
        model_name: m.name,
        title: "Data drift detected",
        message: `${report.nDrifted} of ${report.features.length} features drifted (share ${(report.share * 100).toFixed(0)}%): ${report.features
          .filter((f) => f.drifted)
          .map((f) => f.feature)
          .join(", ")}.`,
        payload: { report_id: report.id, job_id: job.id },
        actor: job.created_by,
      });
    } else if (!report.datasetDrift && prev?.datasetDrift) {
      this.addEvent({
        type: "drift.cleared",
        severity: "success",
        model_name: m.name,
        title: "Drift cleared",
        message: `Production data is back within thresholds (share ${(report.share * 100).toFixed(0)}%).`,
        payload: { report_id: report.id },
        actor: job.created_by,
      });
    }
  }

  private applySimulate(
    m: ModelRec,
    n: number,
    drift: number,
    feats: string[],
    labelFraction: number,
  ): T.JobResult {
    const rng = rngFor("sim", m.name, Date.now());
    const shifts: Record<string, number> = {};
    for (const f of feats) shifts[f] = drift;
    let labeled = 0;
    for (let i = 0; i < n; i++) {
      const cls = sampleClass(m.def, rng.float());
      const features = sampleRow(m.def, rng, cls, shifts);
      const p = this.predictOne(m, features, "simulator", Date.now() - (n - i) * 40);
      if (rng.float() < labelFraction) {
        const label =
          rng.float() < 0.05
            ? m.def.classNames[(cls + 1) % m.def.classNames.length]!
            : m.def.classNames[cls]!;
        p.label = label;
        p.label_at = iso(Date.now());
        p.correct = label === p.prediction;
        labeled++;
      }
    }
    if (drift > 0) m.injected = { features: shifts, at: Date.now() };
    return { n, labeled };
  }

  /** Like `services/demo_story.run`: traffic, a check over exactly that traffic, the retrain. */
  private applyDemoStory(
    m: ModelRec,
    job: JobRec,
    n: number,
    drift: number,
    feats: string[],
    retrain: boolean,
  ): T.JobResult {
    const traffic = this.applySimulate(m, n, drift, feats, 0.6);
    const shifts = Object.fromEntries(feats.map((f) => [f, drift]));
    const report = { ...this.makeReport(m, Date.now(), shifts, 1), nCurrent: n, simulated: true };
    this.reports.push(report);
    this.afterDriftReport(m, report, job);
    let retrainJob: JobRec | undefined = this.jobs.find(
      (j) =>
        j.model_name === m.name &&
        j.type === "retrain_pipeline" &&
        (j.status === "queued" || j.status === "running"),
    );
    let reason = retrainJob ? "already_running" : report.datasetDrift ? "declined" : "no_drift";
    if (report.datasetDrift && !retrainJob && (m.policy.auto_retrain || retrain)) {
      reason = m.policy.auto_retrain ? "policy" : "story_policy_off";
      retrainJob = this.enqueue({
        type: "retrain_pipeline",
        model: m,
        params: { include_feedback: true },
        createdBy: m.policy.auto_retrain ? AUTOPILOT : job.created_by!,
        trigger: m.policy.auto_retrain ? "drift" : "manual",
      });
      this.addEvent({
        type: "retrain.triggered",
        severity: "info",
        model_name: m.name,
        title: `Retraining triggered for ${m.displayName} (simulated drift)`,
        message: `Drift share ${(report.share * 100).toFixed(0)}% crossed the policy threshold`,
        payload: { job_id: retrainJob.id, report_id: report.id, simulated: true },
        actor: AUTOPILOT,
      });
    }
    return {
      simulated: true,
      n: traffic.n,
      labeled: traffic.labeled,
      drift,
      drift_features: feats,
      report_id: report.id,
      dataset_drift: report.datasetDrift,
      drift_share: report.share,
      n_drifted: report.nDrifted,
      n_features: report.features.length,
      retrain_job_id: retrainJob?.id ?? null,
      retrain_reason: reason,
    };
  }

  /** The latest demo story of a model as four steps, like `services/demo_story.view`. */
  demoStory(m: ModelRec): T.DemoStory | null {
    const story = this.jobs.findLast((j) => j.model_name === m.name && j.type === "demo_story");
    if (!story) return null;
    const r = story.result ?? {};
    const retrain =
      r.retrain_job_id != null ? this.jobs.find((j) => j.id === r.retrain_job_id) : undefined;
    const steps = demoSteps(story, r, retrain);
    const failed = steps.some((s) => s.state === "failed");
    const finished = steps.every((s) => ["done", "skipped", "failed"].includes(s.state));
    const gate = retrain?.status === "succeeded" ? (retrain.result ?? {}) : null;
    const p = story.params as T.DemoStory["params"];
    return {
      job_id: story.id,
      model_name: m.name,
      simulated: true,
      status: failed
        ? "failed"
        : story.status === "cancelled"
          ? "cancelled"
          : finished
            ? "finished"
            : "running",
      created_at: story.created_at,
      created_by: story.created_by,
      params: { n: p.n, drift: p.drift, drift_features: p.drift_features, retrain: p.retrain },
      steps,
      report_id: (r.report_id as number | undefined) ?? null,
      retrain_job_id: retrain?.id ?? null,
      new_version: gate?.version ?? null,
      promoted: gate ? (gate.promoted ?? null) : null,
      cooldown_s: this.demoStoryCooldownLeft(m),
    };
  }

  demoStoryCooldownLeft(m: ModelRec, now = Date.now()): number {
    const last = this.jobs.findLast((j) => j.model_name === m.name && j.type === "demo_story");
    if (!last || this.demoStoryCooldownS <= 0) return 0;
    return Math.max(0, Math.ceil((last.createdMs + this.demoStoryCooldownS * 1000 - now) / 1000));
  }

  /** Advance queued/running jobs according to wall-clock time. Called on every request. */
  tick(now = Date.now(), speed = mockJobSpeed()) {
    for (const job of this.jobs) {
      if (job.status !== "running") continue;
      const elapsed = (now - (job.startedMs ?? now)) * speed;
      job.progress = round(Math.min(0.99, elapsed / job.durationMs), 3);
      job.logs = renderLogs(job.plannedLogs, job.durationMs, job.progress);
      if (job.tuning) {
        const all = this.tuningTrials.get(job.id) ?? [];
        const done = Math.min(all.length, Math.floor(((job.progress - 0.05) / 0.65) * all.length));
        job.result = { tuning: { ...job.tuning, trials: all.slice(0, Math.max(0, done)) } };
      }
      if (elapsed >= job.durationMs)
        this.finishJob(job, (job.startedMs ?? now) + job.durationMs / speed);
    }
    const running = this.jobs.some((j) => j.status === "running");
    if (!running) {
      const pickUp = 1200 / speed;
      const next = this.jobs.find((j) => j.status === "queued" && now - j.createdMs >= pickUp);
      if (next) {
        next.status = "running";
        next.startedMs = Math.max(now, next.createdMs + pickUp);
        next.started_at = iso(next.startedMs);
        next.logs = renderLogs(next.plannedLogs, next.durationMs, 0);
      }
    }
  }

  private finishJob(job: JobRec, at: number) {
    try {
      job.result = job.effect ? job.effect() : null;
      job.status = job.cancel_requested ? "cancelled" : "succeeded";
    } catch (err) {
      job.status = "failed";
      job.error = err instanceof Error ? err.message : String(err);
      this.addEvent({
        type: "job.failed",
        severity: "error",
        model_name: job.model_name,
        title: `${job.type} job #${job.id} failed`,
        message: job.error,
        payload: { job_id: job.id },
        actor: job.created_by,
      });
    }
    job.progress = 1;
    job.finished_at = iso(at);
    job.duration_s = round(job.durationMs / 1000, 1);
    job.logs = renderLogs(job.plannedLogs, job.durationMs, 1);
  }

  cancelJob(id: number): JobRec | null {
    const job = this.jobs.find((j) => j.id === id);
    if (!job) return null;
    if (job.status === "queued") {
      job.status = "cancelled";
      job.finished_at = iso(Date.now());
      job.logs = "INFO  job cancelled before it started";
    } else if (job.status === "running") {
      job.cancel_requested = true;
    }
    return job;
  }

  addEvent(e: Omit<T.Event, "id" | "created_at">) {
    this.events.push({ ...e, id: ++this.seq.event, created_at: iso(Date.now()) });
  }

  // --- queries ---------------------------------------------------------------

  model(name: string): ModelRec | undefined {
    return this.models.find((m) => m.name === name);
  }

  private latestReport(m: ModelRec): ReportRec | undefined {
    return this.reports.filter((r) => r.model === m.name).at(-1);
  }

  driftStatus(m: ModelRec): T.DriftStatus {
    const r = this.latestReport(m);
    if (!r) return "unknown";
    if (r.datasetDrift) return "drifting";
    if (r.nDrifted > 0) return "warning";
    return "healthy";
  }

  private lastHours(m: ModelRec, hours: number) {
    const cutoff = Date.now() - hours * H;
    const buckets = m.buckets.filter((b) => b.t + H > cutoff);
    const live = m.live.filter((p) => Date.parse(p.created_at) > cutoff);
    return { buckets, live };
  }

  liveAccuracy(m: ModelRec, days = 7): number | null {
    const cutoff = Date.now() - days * 24 * H;
    let n = 0;
    let ok = 0;
    for (const b of m.buckets)
      if (b.t >= cutoff) {
        n += b.labeled;
        ok += b.correct;
      }
    for (const p of m.live)
      if (p.label && Date.parse(p.created_at) > cutoff) {
        n++;
        if (p.correct) ok++;
      }
    return n ? round(ok / n) : null;
  }

  predictions24h(m: ModelRec): number {
    const { buckets, live } = this.lastHours(m, 24);
    return buckets.reduce((a, b) => a + b.count, 0) + live.length;
  }

  private versionRef(v: VersionRec | undefined): T.VersionRef | null {
    if (!v) return null;
    return {
      version: v.version,
      metrics: v.metrics,
      promoted_at: v.promoted_at,
      algorithm: v.algorithm,
    };
  }

  summary(m: ModelRec): T.ModelSummary {
    const report = this.latestReport(m);
    const latest = m.versions.at(-1);
    return {
      name: m.name,
      display_name: m.displayName,
      description: m.description,
      task: "classification",
      dataset: m.datasetKey,
      n_features: m.def.features.length,
      class_names: m.def.classNames,
      champion: this.versionRef(m.versions.find((v) => v.aliases.includes("champion"))),
      challenger: this.versionRef(m.versions.find((v) => v.aliases.includes("challenger"))),
      latest_version: latest?.version ?? null,
      n_versions: m.versions.length,
      drift_status: this.driftStatus(m),
      last_drift_check_at: report ? iso(report.t) : null,
      drift_share: report?.share ?? null,
      predictions_24h: this.predictions24h(m),
      live_accuracy: this.liveAccuracy(m),
      archived_at: m.archivedMs === null ? null : iso(m.archivedMs),
      created_at: iso(m.createdMs),
      updated_at: iso(m.updatedMs),
    };
  }

  detail(m: ModelRec): T.ModelDetail {
    return {
      ...this.summary(m),
      schema: {
        features: m.def.features.map(({ name, dtype, description, unit }) => ({
          name,
          dtype,
          description,
          unit,
        })),
        target: m.def.target,
        class_names: m.def.classNames,
      },
      policy: m.policy,
      reference_dataset_id: m.referenceDatasetId,
    };
  }

  version(m: ModelRec, v: VersionRec, detail: true): T.ModelVersionDetail;
  version(m: ModelRec, v: VersionRec, detail?: false): T.ModelVersion;
  version(_m: ModelRec, v: VersionRec, detail = false): T.ModelVersion | T.ModelVersionDetail {
    const {
      createdMs: _c,
      promotedMs: _p,
      confusion_matrix,
      class_names,
      feature_importance,
      ...base
    } = v;
    return detail ? { ...base, confusion_matrix, class_names, feature_importance } : base;
  }

  card(m: ModelRec, v: VersionRec): T.ModelCard {
    const job = this.jobs.find(
      (j) => j.model_name === m.name && j.status === "succeeded" && j.result?.version === v.version,
    );
    const decision = job?.result?.decision;
    // The champion this version had to beat: the last one promoted before it was trained.
    const champion =
      decision?.champion_value == null
        ? undefined
        : m.versions
            .filter((x) => x !== v && x.promotedMs !== null && x.promotedMs < v.createdMs)
            .sort((a, b) => b.promotedMs! - a.promotedMs!)[0];
    // The drift history is built before the versions, so look up who was champion at that time.
    const championAt = (t: number) =>
      m.versions.findLast((x) => x.promotedMs !== null && x.promotedMs <= t);
    const report = this.reports.findLast((r) => r.model === m.name && championAt(r.t) === v);
    const isChampion = v.aliases.includes("champion");
    const accuracy = isChampion ? this.liveAccuracy(m) : null;
    const { algorithm, n_train, n_test, n_production_rows, ...hyperparams } = v.params;
    return {
      model_name: m.name,
      display_name: m.displayName,
      description: m.description ?? "",
      task: "classification",
      version: v.version,
      status: v.status,
      trained_at: v.created_at,
      generated_at: iso(Date.now()),
      text: m.card,
      training: {
        source: m.datasetKey,
        reference_dataset_id: m.referenceDatasetId,
        reference_dataset_name:
          this.datasets.find((d) => d.id === m.referenceDatasetId)?.name ?? null,
        n_reference_rows: Number(n_train) + Number(n_test) - Number(n_production_rows),
        n_train: Number(n_train),
        n_test: Number(n_test),
        n_production_rows: Number(n_production_rows),
        target: m.def.target,
        features: m.def.features.map((f) => f.name),
        class_names: m.def.classNames,
        trigger: v.trigger,
        started_by: job?.created_by ?? null,
        job_id: job?.id ?? null,
      },
      algorithm: algorithm ?? null,
      hyperparams,
      metrics: v.metrics,
      champion: champion
        ? {
            version: champion.version,
            // Scored again on this version's held-back rows: all scores move together.
            metrics:
              champion.metrics[decision!.metric] === decision!.champion_value
                ? champion.metrics
                : {
                    ...metricsFor(
                      decision!.champion_value!,
                      `${m.name}-v${champion.version}-on-v${v.version}`,
                      m.def.classNames.length,
                    ),
                    [decision!.metric]: decision!.champion_value!,
                  },
            same_data: true,
          }
        : null,
      gate: decision
        ? { passed: decision.promote, reason: decision.reason, message: decision.message }
        : null,
      approval: v.promoted_at
        ? {
            approved_by: v.promoted_by,
            approved_at: v.promoted_at,
            automatic: !!v.reason?.startsWith("auto:"),
            reason: v.reason,
          }
        : null,
      drift: report
        ? {
            report_id: report.id,
            status: report.datasetDrift ? "drifting" : report.nDrifted ? "warning" : "healthy",
            n_drifted: report.nDrifted,
            n_features: report.features.length,
            checked_at: iso(report.t),
          }
        : null,
      live:
        accuracy === null
          ? null
          : {
              accuracy,
              n_labeled:
                m.buckets
                  .filter((b) => b.t >= Date.now() - 7 * 24 * H)
                  .reduce((a, b) => a + b.labeled, 0) + m.live.filter((p) => p.label).length,
              days: 7,
            },
    };
  }

  traffic(m: ModelRec, hours: number, bucketMinutes: number): T.ModelTrafficPoint[] {
    const step = Math.max(15, bucketMinutes) * MIN;
    const end = Date.now();
    const start = end - hours * H;
    const out: T.ModelTrafficPoint[] = [];
    for (let t = Math.floor(start / step) * step; t < end; t += step) {
      let count = 0;
      let latSum = 0;
      let p95 = 0;
      const cc: Record<string, number> = Object.fromEntries(m.def.classNames.map((c) => [c, 0]));
      for (const b of m.buckets) {
        const overlap = Math.max(0, Math.min(b.t + H, t + step) - Math.max(b.t, t));
        if (!overlap) continue;
        const frac = overlap / H;
        const c = b.count * frac;
        count += c;
        latSum += b.avg * c;
        if (c > 0) p95 = Math.max(p95, b.p95);
        b.classCounts.forEach((n, i) => (cc[m.def.classNames[i]!]! += n * frac));
      }
      for (const p of m.live) {
        const pt = Date.parse(p.created_at);
        if (pt >= t && pt < t + step) {
          count++;
          latSum += p.latency_ms;
          cc[p.prediction] = (cc[p.prediction] ?? 0) + 1;
        }
      }
      out.push({
        ts: iso(t),
        count: Math.round(count),
        // Like the API (W4 contract §3): no traffic → no latency, not 0 ms.
        avg_latency_ms: Math.round(count) ? round(latSum / count, 2) : null,
        p95_latency_ms: Math.round(count) ? round(p95, 2) : null,
        class_counts: Object.fromEntries(Object.entries(cc).map(([k, v]) => [k, Math.round(v)])),
      });
    }
    return out;
  }

  performance(m: ModelRec, days: number): T.PerformancePoint[] {
    const dayMs = 24 * H;
    const today = Math.floor(Date.now() / dayMs) * dayMs;
    const out: T.PerformancePoint[] = [];
    for (let d = today - (days - 1) * dayMs; d <= today; d += dayMs) {
      let n = 0;
      let ok = 0;
      for (const b of m.buckets)
        if (b.t >= d && b.t < d + dayMs) {
          n += b.labeled;
          ok += b.correct;
        }
      for (const p of m.live) {
        const pt = Date.parse(p.created_at);
        if (p.label && pt >= d && pt < d + dayMs) {
          n++;
          if (p.correct) ok++;
        }
      }
      if (d + dayMs < m.createdMs) continue;
      out.push({ ts: iso(d), accuracy: n ? round(ok / n) : null, n_labeled: n });
    }
    return out;
  }

  predictions(
    m: ModelRec,
    { limit, offset, labeled }: { limit: number; offset: number; labeled?: boolean },
  ): T.Paginated<T.Prediction> {
    const modelIdx = this.models.indexOf(m);
    const live =
      labeled === undefined ? m.live : m.live.filter((p) => (p.label !== null) === labeled);
    const items: T.Prediction[] = live.slice(offset, offset + limit);
    let total = live.length;
    if (labeled === undefined) {
      total += m.generatedTotal;
      for (
        let i = Math.max(0, offset - live.length);
        items.length < limit && i < m.generatedTotal;
        i++
      )
        items.push(this.generatedPrediction(m, i));
    } else {
      // Walk generated rows and keep matching ones (hash-based check, cheap).
      let skip = Math.max(0, offset - live.length);
      let count = 0;
      for (let i = 0; i < m.generatedTotal; i++) {
        const lite = this.rowLite(m, modelIdx, i);
        const isLabeled = lite.labeled || m.feedback.has(predictionId(modelIdx, i));
        if (isLabeled !== labeled) continue;
        count++;
        if (skip > 0) {
          skip--;
          continue;
        }
        if (items.length < limit) items.push(this.generatedPrediction(m, i));
      }
      total += count;
    }
    return { items, total };
  }

  findPrediction(id: string): { m: ModelRec; p: T.Prediction; generated: boolean } | null {
    for (const m of this.models) {
      const p = m.live.find((x) => x.id === id);
      if (p) return { m, p, generated: false };
    }
    const dec = decodePredictionId(id);
    if (!dec) return null;
    const m = this.models[dec.modelIdx];
    if (!m || dec.index >= m.generatedTotal) return null;
    return { m, p: this.generatedPrediction(m, dec.index), generated: true };
  }

  feedback(id: string, label: string): T.Prediction | null {
    const found = this.findPrediction(id);
    if (!found) return null;
    const { m, p, generated } = found;
    const resolved = /^\d+$/.test(label) ? (m.def.classNames[Number(label)] ?? label) : label;
    if (!m.def.classNames.includes(resolved))
      throw new Error(`Unknown label '${label}'. Expected one of: ${m.def.classNames.join(", ")}.`);
    if (generated) {
      m.feedback.set(id, { label: resolved, at: Date.now() });
      return this.generatedPrediction(m, decodePredictionId(id)!.index);
    }
    p.label = resolved;
    p.label_at = iso(Date.now());
    p.correct = resolved === p.prediction;
    return p;
  }

  predictOne(
    m: ModelRec,
    features: Record<string, number>,
    source: T.PredictionSource,
    at = Date.now(),
  ): T.Prediction {
    const probs = predictProba(m.def, features);
    let best = 0;
    probs.forEach((p, i) => (p > probs[best]! ? (best = i) : null));
    const champ = m.versions.find((v) => v.aliases.includes("champion"));
    const r = new Rng(hashString(JSON.stringify(features)) ^ at);
    const p: T.Prediction = {
      id: `${r.hex(8)}-${r.hex(4)}-4${r.hex(3)}-a${r.hex(3)}-${r.hex(12)}`,
      model_name: m.name,
      model_version: champ?.version ?? 0,
      features,
      prediction: m.def.classNames[best]!,
      class_index: best,
      probabilities: Object.fromEntries(m.def.classNames.map((c, i) => [c, round(probs[i]!, 4)])),
      latency_ms: round(m.latencyMs * r.range(0.6, 1.5), 2),
      source,
      created_at: iso(at),
      label: null,
      label_at: null,
      correct: null,
    };
    m.live.unshift(p);
    return p;
  }

  /** The API's method (`core/explain.py`) with fewer samples. */
  explain(m: ModelRec, features: Record<string, number>, version: number): T.Explanation {
    const SAMPLES = 60;
    const names = m.def.features.map((f) => f.name);
    const probs =
      this.loggedProbabilities.get(JSON.stringify(features)) ?? predictProba(m.def, features);
    const best = probs.indexOf(Math.max(...probs));
    const score = (row: Record<string, number>) => predictProba(m.def, row)[best]!;
    const totals = Object.fromEntries(names.map((n) => [n, 0]));
    const rng = rngFor("explain", m.name);
    let base = 0;
    for (let i = 0; i < SAMPLES; i++) {
      const start = sampleRow(m.def, rng, sampleClass(m.def, rng.float()));
      const order = names
        .map((n) => [rng.float(), n] as const)
        .sort((a, b) => a[0] - b[0])
        .map(([, n]) => n);
      base += score(start) / SAMPLES;
      for (const path of [order, [...order].reverse()]) {
        const row = { ...start };
        let before = score(row);
        for (const n of path) {
          row[n] = features[n]!;
          const after = score(row);
          totals[n]! += (after - before) / (2 * SAMPLES);
          before = after;
        }
      }
    }
    // Generated rows have their own probabilities: spread the difference over the inputs.
    const gap = probs[best]! - score(features);
    const size = names.reduce((sum, n) => sum + Math.abs(totals[n]!), 0) || 1;
    for (const n of names) totals[n]! += (gap * Math.abs(totals[n]!)) / size;
    return {
      model_name: m.name,
      model_version: version,
      prediction: m.def.classNames[best]!,
      base_value: base,
      value: probs[best]!,
      contributions: names
        .map((n) => ({ feature: n, value: features[n]!, contribution: totals[n]! }))
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)),
      n_samples: SAMPLES,
    };
  }

  // --- shadow tests ------------------------------------------------------------

  /** The demo's story: the waiting challenger of breast-cancer-screening answers in the shadow. */
  private buildShadowDemo() {
    const bc = this.models.find((m) => m.name === "breast-cancer-screening");
    const challenger = bc?.versions.find((v) => v.aliases.includes("challenger"));
    const champion = bc?.versions.find((v) => v.aliases.includes("champion"));
    if (!bc || !challenger || !champion) return;
    const startedMs = this.ago(5);
    this.shadowTests.push({
      id: 1,
      modelName: bc.name,
      version: challenger.version,
      championVersion: champion.version,
      status: "running",
      sampleRate: 0.25,
      maxRequests: null,
      endsMs: startedMs + 72 * H,
      origin: "manual",
      autoPromote: false,
      startedMs,
      startedBy: EDITOR,
      finishedMs: null,
      finishedBy: null,
      finishReason: null,
      agreement: 0.962,
      latencyFactor: 1.35,
      rows: null,
      result: null,
    });
    this.event({
      type: "shadow.started",
      severity: "info",
      model_name: bc.name,
      title: `${bc.displayName} v${challenger.version} shadow test started`,
      message: `Against champion v${champion.version}: 25% of requests, until ${iso(
        startedMs + 72 * H,
      )
        .slice(0, 16)
        .replace("T", " ")} UTC`,
      payload: { test_id: 1, version: challenger.version, champion_version: champion.version },
      actor: EDITOR,
      at: startedMs,
    });
  }

  /** Rows scored so far: about three sampled rows a minute at a 100% rate. */
  private shadowRows(rec: ShadowTestRec, now = Date.now()): number {
    if (rec.rows !== null) return rec.rows;
    const end = Math.min(now, rec.finishedMs ?? now, rec.endsMs ?? now);
    const rows = Math.floor(((end - rec.startedMs) / MIN) * 3 * rec.sampleRate);
    return Math.max(0, rec.maxRequests !== null ? Math.min(rows, rec.maxRequests) : rows);
  }

  shadowStats(rec: ShadowTestRec): T.ShadowStats {
    const m = this.model(rec.modelName)!;
    const champ = m.versions.find((v) => v.version === rec.championVersion);
    const shadow = m.versions.find((v) => v.version === rec.version);
    const samples = this.shadowRows(rec);
    const agreements = Math.round(samples * rec.agreement);
    const labeled = Math.floor(samples * m.labelFraction * 0.6);
    const championCorrect = Math.round(labeled * (champ?.metrics.accuracy ?? 0.9));
    const shadowCorrect = Math.round(labeled * (shadow?.metrics.accuracy ?? 0.9));
    const latency = (base: number) =>
      samples
        ? {
            mean_ms: +base.toFixed(4),
            p50_ms: +(base * 0.9).toFixed(4),
            p95_ms: +(base * 1.8).toFixed(4),
          }
        : { mean_ms: null, p50_ms: null, p95_ms: null };
    const rate = (a: number, b: number) => (b ? +(a / b).toFixed(6) : null);
    return {
      samples,
      agreements,
      labeled,
      champion_correct: championCorrect,
      shadow_correct: shadowCorrect,
      agreement_rate: rate(agreements, samples),
      champion_accuracy: rate(championCorrect, labeled),
      shadow_accuracy: rate(shadowCorrect, labeled),
      accuracy_delta: rate(shadowCorrect - championCorrect, labeled),
      champion_latency: latency(m.latencyMs),
      shadow_latency: latency(m.latencyMs * rec.latencyFactor),
    };
  }

  /** Close a running test whose budget or end time is reached (the worker's sweep). */
  private settleShadow(rec: ShadowTestRec) {
    if (rec.status !== "running") return;
    const now = Date.now();
    if (rec.maxRequests !== null && this.shadowRows(rec, now) >= rec.maxRequests)
      this.finishShadow(rec, "budget", "system");
    else if (rec.endsMs !== null && now >= rec.endsMs)
      this.finishShadow(rec, "time", "system", rec.endsMs);
  }

  finishShadow(rec: ShadowTestRec, reason: T.ShadowFinishReason, actor: string, at = Date.now()) {
    const m = this.model(rec.modelName)!;
    const rule = shadowRule(m.policy);
    const stats = this.shadowStats(rec);
    const verdict = judgeShadow(stats, rule);
    const completed = reason === "budget" || reason === "time" || reason === "evidence";
    rec.rows = this.shadowRows(rec, at);
    rec.status = completed ? "completed" : "stopped";
    rec.finishedMs = at;
    rec.finishedBy = actor;
    rec.finishReason = reason;
    rec.result = { stats, verdict, rule };
    this.addEvent({
      type: completed ? "shadow.completed" : "shadow.stopped",
      severity: !completed ? "info" : verdict.passed ? "success" : "warning",
      model_name: m.name,
      title: `${m.displayName} v${rec.version} shadow test ${completed ? "completed" : "stopped"}`,
      message: verdict.message.charAt(0).toUpperCase() + verdict.message.slice(1) + ".",
      payload: { test_id: rec.id, version: rec.version, reason, verdict, stats },
      actor,
    });
  }

  shadowTest(rec: ShadowTestRec): T.ShadowTest {
    this.settleShadow(rec);
    const m = this.model(rec.modelName)!;
    const rule = shadowRule(m.policy);
    const stats = this.shadowStats(rec);
    const sampled = rec.status === "running" ? stats.samples : (rec.result?.stats.samples ?? 0);
    return {
      id: rec.id,
      model_name: rec.modelName,
      version: rec.version,
      champion_version: rec.championVersion,
      status: rec.status,
      sample_rate: rec.sampleRate,
      max_requests: rec.maxRequests,
      ends_at: rec.endsMs === null ? null : iso(rec.endsMs),
      origin: rec.origin,
      auto_promote: rec.autoPromote,
      requests_sampled: sampled,
      rows_scored: sampled,
      dropped: 0,
      errors: 0,
      last_error: null,
      started_by: rec.startedBy,
      started_at: iso(rec.startedMs),
      finished_at: rec.finishedMs === null ? null : iso(rec.finishedMs),
      finished_by: rec.finishedBy,
      finish_reason: rec.finishReason,
      stats,
      verdict: judgeShadow(stats, rule),
      rule,
      required_by_gate: !!m.policy.require_shadow,
      result: rec.result,
    };
  }

  /** Synthetic rows of a test, newest first, consistent with its numbers. */
  shadowRowList(rec: ShadowTestRec, disagreements: boolean): T.ShadowRow[] {
    const m = this.model(rec.modelName)!;
    const classes = m.def.classNames;
    const stats = this.shadowStats(rec);
    const end = rec.finishedMs ?? Math.min(Date.now(), rec.endsMs ?? Date.now());
    const span = Math.max(1, end - rec.startedMs);
    const out: T.ShadowRow[] = [];
    const disagreeEvery =
      stats.samples > stats.agreements
        ? Math.max(1, Math.floor(stats.samples / (stats.samples - stats.agreements)))
        : Infinity;
    for (let i = 0; i < stats.samples && out.length < 200; i++) {
      const agrees = (i + 1) % disagreeEvery !== 0;
      if (disagreements && agrees) continue;
      const champ = classes[i % classes.length]!;
      const shadow = agrees ? champ : classes[(i + 1) % classes.length]!;
      const labelled = i % 3 === 0;
      out.push({
        prediction_id: `shadow-${rec.id}-${i}`,
        created_at: iso(end - (span * i) / Math.max(1, stats.samples)),
        features: Object.fromEntries(
          m.def.features.map((f, j) => [f.name, +(j + i / 10).toFixed(2)]),
        ),
        champion_version: rec.championVersion,
        champion_prediction: champ,
        champion_probabilities: null,
        champion_latency_ms: m.latencyMs,
        shadow_version: rec.version,
        shadow_prediction: shadow,
        shadow_probabilities: null,
        shadow_latency_ms: +(m.latencyMs * rec.latencyFactor).toFixed(4),
        agrees,
        label: labelled ? (i % 2 ? shadow : champ) : null,
      });
    }
    return out;
  }

  startShadow(
    m: ModelRec,
    input: {
      version: number;
      sample_rate: number;
      max_requests?: number | null;
      ends_at?: string | null;
    },
    actor: string,
  ): ShadowTestRec {
    const champion = m.versions.find((v) => v.aliases.includes("champion"))!;
    const rec: ShadowTestRec = {
      id: this.shadowTests.reduce((n, t) => Math.max(n, t.id), 0) + 1,
      modelName: m.name,
      version: input.version,
      championVersion: champion.version,
      status: "running",
      sampleRate: input.sample_rate,
      maxRequests: input.max_requests ?? null,
      endsMs: input.ends_at ? Date.parse(input.ends_at) : null,
      origin: "manual",
      autoPromote: false,
      startedMs: Date.now(),
      startedBy: actor,
      finishedMs: null,
      finishedBy: null,
      finishReason: null,
      agreement: 0.9 + ((input.version * 7) % 9) / 100,
      latencyFactor: 1.2,
      rows: null,
      result: null,
    };
    this.shadowTests.push(rec);
    this.addEvent({
      type: "shadow.started",
      severity: "info",
      model_name: m.name,
      title: `${m.displayName} v${input.version} shadow test started`,
      message: `Against champion v${champion.version}: ${Math.round(input.sample_rate * 100)}% of requests`,
      payload: { test_id: rec.id, version: input.version, champion_version: champion.version },
      actor,
    });
    return rec;
  }

  runningShadow(m: ModelRec): ShadowTestRec | undefined {
    return this.shadowTests.find((t) => t.modelName === m.name && t.status === "running");
  }

  promote(m: ModelRec, version: number, actor: string, reason: string | null): VersionRec {
    const v = m.versions.find((x) => x.version === version)!;
    const now = Date.now();
    const current = m.versions.find((x) => x.aliases.includes("champion"));
    if (current && current.version === version) return v;
    if (current) {
      m.versions.forEach((x) => (x.aliases = x.aliases.filter((a) => a !== "previous")));
      current.aliases = current.aliases.filter((a) => a !== "champion").concat("previous");
      current.status = "archived";
      current.tags["driftwise.status"] = "archived";
    }
    v.aliases = v.aliases.filter((a) => a !== "challenger" && a !== "previous").concat("champion");
    v.status = "champion";
    v.promoted_at = iso(now);
    v.promotedMs = now;
    v.promoted_by = actor;
    v.reason = reason || v.reason;
    v.tags["driftwise.status"] = "champion";
    m.updatedMs = now;
    this.addEvent({
      type: "model.promoted",
      severity: "success",
      model_name: m.name,
      title: `v${version} promoted to champion`,
      message: reason || `Promoted by ${actor}.`,
      payload: { version, previous: current?.version ?? null },
      actor,
    });
    const shadow = this.runningShadow(m);
    if (shadow?.version === version) this.finishShadow(shadow, "promoted", "system");
    return v;
  }

  rollback(
    m: ModelRec,
    version: number | undefined,
    actor: string,
    reason: string | null,
  ): VersionRec | null {
    const target =
      version !== undefined
        ? m.versions.find((v) => v.version === version)
        : m.versions.find((v) => v.aliases.includes("previous"));
    if (!target) return null;
    const from = m.versions.find((x) => x.aliases.includes("champion"));
    const v = this.promote(
      m,
      target.version,
      actor,
      reason || `Rolled back from v${from?.version ?? "?"}.`,
    );
    this.events.pop();
    this.addEvent({
      type: "model.rolled_back",
      severity: "warning",
      model_name: m.name,
      title: `Rolled back to v${target.version}`,
      message: reason || `Champion moved from v${from?.version} back to v${target.version}.`,
      payload: { from: from?.version ?? null, to: target.version },
      actor,
    });
    return v;
  }

  setArchived(m: ModelRec, archived: boolean, actor: string) {
    if ((m.archivedMs !== null) === archived) return;
    m.archivedMs = archived ? Date.now() : null;
    this.addEvent({
      type: archived ? "model.archived" : "model.restored",
      severity: "info",
      model_name: m.name,
      title: `${m.displayName} ${archived ? "archived" : "restored"}`,
      message: "",
      payload: {},
      actor,
    });
  }

  report(r: ReportRec): T.DriftReport {
    const m = this.model(r.model)!;
    return {
      ...this.reportSummary(r),
      simulated: !!r.simulated,
      features: r.features,
      prediction_drift: r.prediction,
      thresholds: {
        ks_pvalue: m.policy.ks_pvalue_threshold,
        psi: m.policy.psi_threshold,
        psi_min_for_ks: 0.1,
        drift_share: m.policy.drift_share_threshold,
      },
    };
  }

  reportSummary(r: ReportRec): T.DriftReportSummary {
    return {
      id: r.id,
      model_name: r.model,
      model_version: r.version,
      created_at: iso(r.t),
      window_start: iso(r.t - r.windowHours * H),
      window_end: iso(r.t),
      n_reference: r.nReference,
      n_current: r.nCurrent,
      dataset_drift: r.datasetDrift,
      drift_share: r.share,
      n_drifted: r.nDrifted,
      n_features: r.features.length,
    };
  }

  overview(): T.Overview {
    const active = this.models.filter((m) => m.archivedMs === null);
    const models = active.map((m) => this.summary(m));
    let count24 = 0;
    let latSum = 0;
    let p95Max = 0;
    let labeled24 = 0;
    const p95s: number[] = [];
    for (const m of this.models) {
      const { buckets, live } = this.lastHours(m, 24);
      for (const b of buckets) {
        count24 += b.count;
        latSum += b.avg * b.count;
        p95s.push(b.p95);
        labeled24 += b.labeled;
      }
      for (const p of live) {
        count24++;
        latSum += p.latency_ms;
        if (p.label) labeled24++;
      }
    }
    p95s.sort((a, b) => a - b);
    p95Max = p95s.length ? p95s[Math.floor(p95s.length * 0.95)]! : 0;
    let n = 0;
    let ok = 0;
    for (const m of this.models) {
      const cutoff = Date.now() - 7 * 24 * H;
      for (const b of m.buckets)
        if (b.t >= cutoff) {
          n += b.labeled;
          ok += b.correct;
        }
    }
    const traffic: T.TrafficPoint[] = [];
    for (let i = 0; i < 48; i++) {
      let c = 0;
      let lat = 0;
      let p95 = 0;
      for (const m of this.models) {
        const b = m.buckets[m.buckets.length - 48 + i]!;
        c += b.count;
        lat += b.avg * b.count;
        if (b.count > 0) p95 = Math.max(p95, b.p95);
        if (i === 47) c += m.live.filter((p) => Date.parse(p.created_at) >= b.t).length;
      }
      traffic.push({
        ts: iso(this.models[0]!.buckets[this.models[0]!.buckets.length - 48 + i]!.t),
        count: c,
        avg_latency_ms: c ? round(lat / c, 2) : null,
        p95_latency_ms: c ? round(p95, 2) : null,
      });
    }
    const weekAgo = Date.now() - 7 * 24 * H;
    return {
      kpis: {
        models: active.length,
        predictions_24h: count24,
        avg_latency_ms_24h: count24 ? round(latSum / count24, 2) : 0,
        p95_latency_ms_24h: round(p95Max, 2),
        drift_alerts_7d: this.events.filter(
          (e) =>
            e.type === "drift.detected" &&
            e.severity === "warning" &&
            Date.parse(e.created_at) > weekAgo,
        ).length,
        jobs_running: this.jobs.filter((j) => j.status === "running").length,
        live_accuracy_7d: n ? round(ok / n) : null,
        labeled_24h: labeled24,
      },
      models,
      recent_events: [...this.events].reverse().slice(0, 12),
      traffic,
    };
  }

  featureOn(key: T.FeatureKey): boolean {
    return !!this.features.find((f) => f.key === key)?.enabled;
  }

  // --- data checks (core/data_checks.py) --------------------------------------

  /** Drift in "drift units" per feature at a time: the story's, or traffic sent with drift. */
  private shiftsAt(m: ModelRec, atMs: number): Record<string, number> {
    const hoursAgo = Math.max(0, (this.bootMs - atMs) / H);
    const fresh = m.injected && atMs - m.injected.at < m.policy.window_hours * H;
    return Object.fromEntries(
      m.def.features.map((f) => [
        f.name,
        Math.max(
          m.story ? m.story.drift(hoursAgo, f.name) : 0,
          fresh ? (m.injected!.features[f.name] ?? 0) : 0,
        ),
      ]),
    );
  }

  /** The reference rows plus a sample of the labelled production rows a training would use. */
  private trainingChecks(m: ModelRec, nProd: number, jobId: number, atMs: number) {
    const ref = this.datasets.find((d) => d.id === m.referenceDatasetId);
    const refRows = ref ? this.datasetRows(ref) : [];
    const rng = rngFor("checks", m.name, jobId);
    const shifts = this.shiftsAt(m, atMs);
    const production = Array.from({ length: Math.min(nProd, 600) }, () => {
      const cls = sampleClass(m.def, rng.float());
      return { ...sampleRow(m.def, rng, cls, shifts), [m.def.target]: m.def.classNames[cls]! };
    });
    return runDataChecks({
      rows: [...refRows, ...production],
      features: m.def.features.map((f) => f.name),
      target: m.def.target,
      classNames: m.def.classNames,
      reference: ref ? this.datasetProfile(ref) : null,
      policy: m.policy.data_check_policy ?? "warn",
      facts: {
        source: "training",
        checked_at: iso(atMs),
        job_id: jobId,
        model_name: m.name,
        dataset_id: ref?.id ?? null,
        reference_dataset_id: ref?.id ?? null,
        n_rows: refRows.length + nProd,
        n_reference_rows: refRows.length,
        n_production_rows: nProd,
      },
    });
  }

  /** Data checks before a training job; a failed check under `block` fails the job early. */
  private planChecks(job: JobRec, m: ModelRec, nProd: number, from = 0) {
    if (!this.featureOn("data_checks")) return;
    const report = this.trainingChecks(m, nProd, job.id, Date.now());
    job.data_checks = report;
    const at = from + 0.02;
    const lines: [number, string][] = [
      [at, `INFO  Data checks: ${report.status} ${report.summary}`],
      ...report.checks.flatMap((c) =>
        c.issues.map((i): [number, string] => [at, `WARN  Data check ${c.key}: ${i.message}`]),
      ),
    ];
    const ref = this.datasets.find((d) => d.id === report.reference_dataset_id);
    const record = () => {
      if (ref) ref.checks = report;
      if (report.status === "passed") return;
      this.addEvent({
        type: "data_checks.failed",
        severity: report.status === "failed" ? "error" : "warning",
        model_name: m.name,
        title: `Data checks ${report.status === "failed" ? "stopped" : "warned about"} a training of ${m.displayName}`,
        message: report.summary,
        payload: { job_id: job.id, status: report.status, n_issues: report.n_issues },
        actor: job.created_by,
      });
    };
    if (report.status === "failed") {
      const error = `Data checks failed and the policy blocks training: ${report.summary} See the data checks on this job, or set the model's data check policy to warn.`;
      job.plannedLogs = [
        ...job.plannedLogs.filter(([f]) => f < at),
        ...lines,
        [at + 0.01, `ERROR ${error}`],
      ];
      job.durationMs = Math.max(2_500, Math.round(job.durationMs * (at + 0.02)));
      job.plannedLogs = job.plannedLogs.map(([f, l]) => [Math.min(1, f / (at + 0.02)), l]);
      job.tuning = undefined;
      job.effect = () => {
        record();
        throw new Error(error);
      };
      return;
    }
    job.plannedLogs = [...job.plannedLogs, ...lines].sort((a, b) => a[0] - b[0]);
    const effect = job.effect;
    job.effect = () => {
      record();
      return effect ? effect() : {};
    };
  }

  /** Seeded history: the trainings of the story were checked as well. */
  private attachHistoricChecks() {
    if (!this.featureOn("data_checks")) return;
    for (const job of [...this.jobs].sort((a, b) => a.createdMs - b.createdMs)) {
      const m = this.model(job.model_name);
      const v = m?.versions.find((x) => x.version === job.result?.version);
      if (!m || !v || job.data_checks || job.status !== "succeeded") continue;
      if (job.type !== "train" && job.type !== "retrain_pipeline") continue;
      job.data_checks = this.trainingChecks(m, v.n_production_rows ?? 0, job.id, job.createdMs);
      const ref = this.datasets.find((d) => d.id === job.data_checks!.reference_dataset_id);
      if (ref) ref.checks = job.data_checks;
    }
  }

  /** `POST /datasets/{id}/checks`: the file against its model's reference. */
  checkDataset(ds: DatasetRec): T.DataCheckReport | "no_model" | "no_reference" {
    const m = ds.model_name ? this.model(ds.model_name) : undefined;
    if (!m) return "no_model";
    const ref = this.datasets.find((d) => d.id === m.referenceDatasetId);
    if (!ref) return "no_reference";
    ds.checks = runDataChecks({
      rows: this.datasetRows(ds),
      features: m.def.features.map((f) => f.name),
      target: m.def.target,
      classNames: m.def.classNames,
      reference: this.datasetProfile(ref),
      policy: m.policy.data_check_policy ?? "warn",
      facts: {
        source: "dataset",
        model_name: m.name,
        dataset_id: ds.id,
        reference_dataset_id: ref.id,
        n_reference_rows: ref.n_rows,
        n_production_rows: 0,
      },
    });
    return ds.checks;
  }

  // --- tuning (core/tuning.py) -------------------------------------------------

  private planTuning(job: JobRec, m: ModelRec): T.TuningResult {
    const p = job.params as T.TuneJobParams;
    const all: T.Algorithm[] = ["random_forest", "gradient_boosting", "logistic_regression"];
    const algorithms = p.algorithms?.length ? [...new Set(p.algorithms)] : all;
    const maxTrials = Math.max(1, Math.min(20, p.max_trials ?? 4));
    const search = p.search ?? "grid";
    const seed = p.seed ?? 42;
    const rng = rngFor("tune", m.name, job.id, seed);
    const space: Record<T.Algorithm, Record<string, (number | string | null)[]>> = {
      random_forest: {
        n_estimators: [100, 300],
        max_depth: [null, 4, 8],
        min_samples_leaf: [1, 3],
        max_features: ["sqrt", 0.6],
      },
      gradient_boosting: {
        n_estimators: [100, 200],
        learning_rate: [0.05, 0.1, 0.2],
        max_depth: [2, 3, 4],
        subsample: [1, 0.8],
      },
      logistic_regression: { C: [0.1, 0.3, 1, 3, 10], class_weight: [null, "balanced"] },
    };
    const offset: Record<T.Algorithm, number> = {
      random_forest: 0.004,
      gradient_boosting: 0.002,
      logistic_regression: -0.01,
    };
    const champ = m.versions.find((v) => v.aliases.includes("champion"));
    const base = champ?.metrics.accuracy ?? 0.93;
    const perAlgo = algorithms.map((a) => {
      const seen = new Set<string>(["{}"]);
      const list: Record<string, number | string | null>[] = [{}];
      for (let tries = 0; list.length < maxTrials && tries < maxTrials * 20; tries++) {
        const pick = Object.fromEntries(
          Object.entries(space[a]).map(([k, vals]) => [k, vals[rng.int(0, vals.length - 1)]!]),
        );
        const key = JSON.stringify(pick);
        if (!seen.has(key)) {
          seen.add(key);
          list.push(pick);
        }
      }
      return list;
    });
    const trials: T.TuningTrial[] = [];
    for (let round_ = 0; round_ < maxTrials; round_++)
      algorithms.forEach((a, i) => {
        const hyperparams = perAlgo[i]![round_];
        if (!hyperparams) return;
        const acc = round(Math.min(0.995, base + offset[a] + rng.range(-0.02, 0.015)));
        trials.push({
          index: trials.length,
          algorithm: a,
          hyperparams,
          status: "ok",
          metrics: metricsFor(
            acc,
            `${m.name}-tune-${job.id}-${trials.length}`,
            m.def.classNames.length,
          ),
          fit_s: round(rng.range(0.04, 0.9), 3),
          error: null,
          eligible: false,
          rank: null,
          // The mock keeps no MLflow runs for trials: no link that would lead nowhere.
          run_id: null,
        });
      });
    this.tuningTrials.set(job.id, structuredClone(trials));
    // Selection as in select_best: guardrails against the best trial, then the primary metric.
    const metric = m.policy.promotion_metric;
    const sign = isLowerBetter(metric) ? 1 : -1;
    const tolerance = m.policy.guardrail_tolerance ?? 0.05;
    const guards = m.policy.guardrail_metrics ?? [];
    const best = Object.fromEntries(
      guards.map((g) => {
        const values = trials.map((t) => t.metrics[g]).filter((v): v is number => v !== undefined);
        return [g, isLowerBetter(g) ? Math.min(...values) : Math.max(...values)];
      }),
    );
    for (const t of trials)
      t.eligible = guards.every((g) => {
        const v = t.metrics[g];
        if (v === undefined) return true;
        return (isLowerBetter(g) ? v - best[g]! : best[g]! - v) <= tolerance + 1e-9;
      });
    const key = (t: T.TuningTrial) => [
      t.eligible ? 0 : 1,
      sign * (t.metrics[metric] ?? 0),
      ...guards.map((g) => (isLowerBetter(g) ? 1 : -1) * (t.metrics[g] ?? 0)),
      t.index,
    ];
    const ordered = [...trials].sort((a, b) => {
      const [ka, kb] = [key(a), key(b)];
      for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i]! - kb[i]!;
      return 0;
    });
    ordered.forEach((t, i) => (t.rank = i + 1));
    job.durationMs = 6_000 + 900 * trials.length;
    const winner = ordered[0]!;
    return {
      metric,
      search,
      seed,
      algorithms,
      max_trials: maxTrials,
      time_budget_s: p.time_budget_s ?? 300,
      parent_run_id: runIdFor(m.name, "tune", job.id),
      trials,
      running: false,
      n_trials: trials.length,
      n_succeeded: trials.length,
      n_failed: 0,
      n_skipped: 0,
      best_index: winner.index,
      best_run_id: null,
      notes: trials.some((t) => t.eligible)
        ? []
        : [
            "No trial stayed within every guardrail of the best trial; the best by the primary metric was chosen.",
          ],
      n_fit_rows: Math.round(m.def.nRows * 0.6),
      n_validation_rows: Math.round(m.def.nRows * 0.2),
      search_s: round(
        trials.reduce((a, t) => a + (t.fit_s ?? 0), 0),
        3,
      ),
      budget_exhausted: false,
    };
  }

  // --- lineage (services/lineage.py) -------------------------------------------

  /** Predictions a version served: the hours it was champion, plus live rows. */
  private served(m: ModelRec, v: VersionRec) {
    const promotions = m.versions
      .filter((x) => x.promotedMs !== null)
      .sort((a, b) => a.promotedMs! - b.promotedMs!);
    let count = 0;
    let labelled = 0;
    let first: number | null = null;
    let last: number | null = null;
    if (v.promotedMs !== null) {
      const next = promotions.find((x) => x.promotedMs! > v.promotedMs!)?.promotedMs ?? Infinity;
      for (const b of m.buckets)
        if (b.count && b.t + H > v.promotedMs && b.t < next) {
          count += b.count;
          labelled += b.labeled;
          first ??= Math.max(b.t, v.promotedMs);
          last = Math.min(b.t + H, next, Date.now());
        }
    }
    for (const p of m.live)
      if (p.model_version === v.version) {
        count++;
        if (p.label) labelled++;
        const t = Date.parse(p.created_at);
        first = first === null ? t : Math.min(first, t);
        last = last === null ? t : Math.max(last, t);
      }
    return { count, labelled, first, last };
  }

  lineage(m: ModelRec, version?: number): T.LineageGraph {
    const nodes = new Map<string, T.LineageNode>();
    const edges: T.LineageEdge[] = [];
    const node = (
      n: Omit<T.LineageNode, "details" | "timestamp" | "link" | "status"> & Partial<T.LineageNode>,
    ) => {
      if (!nodes.has(n.id))
        nodes.set(n.id, { timestamp: null, link: null, status: null, details: {}, ...n });
      return n.id;
    };
    const edge = (source: string, target: string, kind: T.LineageEdge["kind"]) => {
      if (!edges.some((e) => e.source === source && e.target === target && e.kind === kind))
        edges.push({ source, target, kind });
    };
    const newest = [...m.versions].sort((a, b) => b.version - a.version);
    const chosen =
      version !== undefined ? newest.filter((v) => v.version === version) : newest.slice(0, 20);
    const perVersion = version !== undefined ? 10 : 3;
    const reportNode = (r: ReportRec) =>
      node({
        id: `drift_report:${r.id}`,
        kind: "drift_report",
        label: `Drift report #${r.id}`,
        timestamp: iso(r.t),
        link: `/monitoring/reports/${r.id}`,
        status: r.datasetDrift ? "drift" : "no_drift",
        details: {
          drift_share: r.share,
          n_drifted: r.nDrifted,
          n_features: r.features.length,
          version: r.version,
        },
      });
    for (const v of [...chosen].reverse()) {
      const vid = node({
        id: `version:${v.version}`,
        kind: "version",
        label: `v${v.version}`,
        timestamp: v.created_at,
        link: `/models/${m.name}/versions/${v.version}`,
        status: v.aliases.includes("champion") ? "champion" : v.status,
        details: { algorithm: v.algorithm, trigger: v.trigger, metrics: v.metrics },
      });
      const upstream: string[] = [];
      const datasetId = Number(v.params["dataset.reference_dataset_id"] ?? m.referenceDatasetId);
      const ds = this.datasets.find((d) => d.id === datasetId);
      if (datasetId)
        upstream.push(
          node({
            id: `dataset:${datasetId}`,
            kind: "dataset",
            label: ds?.name ?? `Dataset #${datasetId}`,
            timestamp: ds?.created_at ?? null,
            link: ds ? `/datasets/${ds.id}` : null,
            status: ds ? (ds.checks?.status ?? null) : "deleted",
            details: { rows: ds?.n_rows ?? null, role: "reference" },
          }),
        );
      if (v.n_production_rows)
        upstream.push(
          node({
            id: `feedback:${v.version}`,
            kind: "feedback",
            label: "Labelled predictions",
            link: `/models/${m.name}/predictions`,
            details: { rows: v.n_production_rows },
          }),
        );
      let producedBy = vid;
      if (v.run_id) {
        const run = node({
          id: `run:${v.run_id}`,
          kind: "run",
          label: `MLflow run ${v.run_id.slice(0, 8)}`,
          timestamp: v.created_at,
          link: `/runs/${v.run_id}`,
          details: { run_id: v.run_id },
        });
        edge(run, vid, "registered");
        producedBy = run;
      }
      const job = this.jobs.find(
        (j) =>
          j.model_name === m.name &&
          j.status === "succeeded" &&
          ["train", "retrain_pipeline", "tune"].includes(j.type) &&
          j.result?.version === v.version,
      );
      if (job) {
        const labels: Record<string, string> = {
          train: "Training",
          retrain_pipeline: "Retrain pipeline",
          tune: "Tuning",
        };
        const jid = node({
          id: `job:${job.id}`,
          kind: "job",
          label: `${labels[job.type]} job #${job.id}`,
          timestamp: job.started_at ?? job.created_at,
          link: `/jobs/${job.id}`,
          status: job.status,
          details: {
            type: job.type,
            trigger: job.trigger,
            data_checks: job.data_checks?.status ?? null,
          },
        });
        edge(jid, producedBy, producedBy === vid ? "produced" : "logged");
        producedBy = jid;
        const reportId =
          (job.params as { drift_report_id?: number }).drift_report_id ??
          (job.type === "retrain_pipeline" ? job.result?.report_id : undefined);
        const report = this.reports.find((r) => r.id === reportId && r.model === m.name);
        if (report) {
          reportNode(report);
          edge(`drift_report:${report.id}`, jid, "triggered");
        }
      }
      for (const u of upstream) edge(u, producedBy, "trained");
      const served = this.served(m, v);
      let from = vid;
      if (served.count) {
        from = node({
          id: `predictions:${v.version}`,
          kind: "predictions",
          label: `${served.count.toLocaleString("en-US")} predictions`,
          timestamp: served.last === null ? null : iso(served.last),
          link: `/models/${m.name}/predictions`,
          details: {
            count: served.count,
            labelled: served.labelled,
            first: served.first === null ? null : iso(served.first),
            last: served.last === null ? null : iso(served.last),
          },
        });
        edge(vid, from, "served");
      }
      const reports = this.reports
        .filter((r) => r.model === m.name && r.version === v.version)
        .sort((a, b) => b.t - a.t);
      for (const r of reports.slice(0, perVersion)) edge(from, reportNode(r), "checked");
      if (reports.length > perVersion) {
        const hidden = reports.length - perVersion;
        edge(
          from,
          node({
            id: `more_reports:${v.version}`,
            kind: "drift_report",
            label: `${hidden} older drift report${hidden === 1 ? "" : "s"}`,
            link: `/models/${m.name}/monitoring`,
            details: { count: hidden },
          }),
          "checked",
        );
      }
    }
    return {
      model_name: m.name,
      version: version ?? null,
      nodes: [...nodes.values()],
      edges,
      truncated: version === undefined && newest.length > chosen.length,
      generated_at: iso(Date.now()),
    };
  }

  job(j: JobRec): T.Job {
    const {
      createdMs: _a,
      durationMs: _b,
      plannedLogs: _c,
      effect: _d,
      startedMs: _e,
      tuning: _f,
      ...rest
    } = j;
    return rest;
  }

  run(r: RunRec, detail: true): T.RunDetail;
  run(r: RunRec, detail?: false): T.Run;
  run(r: RunRec, detail = false): T.Run | T.RunDetail {
    const { startMs: _s, metric_history, artifacts, ...base } = r;
    return detail ? { ...base, metric_history, artifacts } : base;
  }

  experiments(): T.Experiment[] {
    return this.models.map((m, i) => {
      const runs = this.runs.filter((r) => r.experiment_id === String(i + 1));
      return {
        id: String(i + 1),
        name: `driftwise/${m.name}`,
        n_runs: runs.length,
        last_run_at: runs.length ? iso(Math.max(...runs.map((r) => r.startMs))) : null,
      };
    });
  }

  datasetRows(ds: DatasetRec): Record<string, number | string | null>[] {
    if (ds.rows) return ds.rows;
    const g = ds.generator;
    if (!g) return [];
    const rng = rngFor("ds", g.seed);
    const rows: Record<string, number | string | null>[] = [];
    for (let i = 0; i < ds.n_rows; i++) {
      const cls = sampleClass(g.def, rng.float());
      const row: Record<string, number | string | null> = sampleRow(g.def, rng, cls, g.drift);
      if (g.withTarget) row[g.def.target] = g.def.classNames[cls]!;
      rows.push(row);
    }
    ds.rows = rows;
    return rows;
  }

  datasetProfile(ds: DatasetRec): T.DatasetProfile {
    if (ds.profileCache) return ds.profileCache;
    const rows = this.datasetRows(ds);
    const model = ds.model_name ? this.model(ds.model_name) : undefined;
    const target = model?.def.target ?? ds.generator?.def.target;
    const features: Record<string, T.FeatureProfile> = {};
    for (const col of ds.columns) {
      if (col === target) continue;
      const vals = rows
        .map((r) => r[col])
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v))
        .sort((a, b) => a - b);
      if (!vals.length) continue;
      const q = (p: number) => vals[Math.min(vals.length - 1, Math.floor(p * (vals.length - 1)))]!;
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const std = Math.sqrt(
        vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length - 1),
      );
      const min = vals[0]!;
      const max = vals[vals.length - 1]!;
      const bins = 10;
      const edges = Array.from({ length: bins + 1 }, (_, i) =>
        round(min + ((max - min) * i) / bins, 4),
      );
      const counts = Array<number>(bins).fill(0);
      for (const v of vals)
        counts[Math.min(bins - 1, Math.floor(((v - min) / (max - min || 1)) * bins))]! += 1;
      features[col] = {
        mean: round(mean),
        std: round(std),
        min,
        p25: q(0.25),
        p50: q(0.5),
        p75: q(0.75),
        max,
        missing: rows.length - vals.length,
        histogram: { bin_edges: edges, counts },
      };
    }
    let targetCounts: Record<string, number> | null = null;
    if (target && ds.columns.includes(target)) {
      targetCounts = {};
      for (const r of rows) {
        const k = String(r[target]);
        targetCounts[k] = (targetCounts[k] ?? 0) + 1;
      }
    }
    ds.profileCache = {
      n_rows: rows.length,
      n_cols: ds.columns.length,
      features,
      target: targetCounts,
    };
    return ds.profileCache;
  }

  uploadDataset(input: {
    name: string;
    model_name: string | null;
    kind: T.DatasetKind;
    csv: string;
    createdBy: string;
  }): DatasetRec {
    const lines = input.csv
      .replace(/\r/g, "")
      .split("\n")
      .filter((l) => l.trim().length);
    const columns = (lines[0] ?? "").split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    const rows = lines.slice(1).map((line) => {
      const cells = line.split(",");
      const row: Record<string, number | string | null> = {};
      columns.forEach((c, i) => {
        const raw = (cells[i] ?? "").trim().replace(/^"|"$/g, "");
        const num = Number(raw);
        row[c] = raw === "" ? null : Number.isFinite(num) ? num : raw;
      });
      return row;
    });
    const ds = this.addDataset({
      name: input.name,
      model_name: input.model_name,
      kind: input.kind,
      createdMs: Date.now(),
      createdBy: input.createdBy,
      rows,
      nRows: rows.length,
      columns,
    });
    this.addEvent({
      type: "dataset.uploaded",
      severity: "info",
      model_name: input.model_name,
      title: "Dataset uploaded",
      message: `${input.name} · ${rows.length.toLocaleString("en-US")} rows${input.model_name ? ` validated against the ${input.model_name} schema` : ""}.`,
      payload: { dataset_id: ds.id },
      actor: input.createdBy,
    });
    return ds;
  }

  /**
   * A dataset definition learnt from an uploaded CSV (per-class means/SDs of its numeric columns),
   * like the API's `reference_from_upload`: non-numeric columns are dropped and reported.
   */
  defFromUpload(
    ds: DatasetRec,
    targetName?: string,
  ): { def: DatasetDef; ignored: string[] } | { error: string } {
    const rows = this.datasetRows(ds);
    const target =
      targetName ?? (ds.columns.includes("target") ? "target" : ds.columns[ds.columns.length - 1]!);
    if (!ds.columns.includes(target)) return { error: `Unknown target column '${target}'.` };
    const labels = rows.map((r) => r[target]).filter((v) => v !== null && v !== undefined);
    const classNames = [...new Set(labels.map(String))].sort();
    if (classNames.length < 2) return { error: `Target '${target}' needs at least two classes.` };
    const numeric = ds.columns.filter(
      (c) =>
        c !== target &&
        rows.some((r) => typeof r[c] === "number") &&
        rows.every((r) => r[c] === null || typeof r[c] === "number"),
    );
    const ignored = ds.columns.filter((c) => c !== target && !numeric.includes(c));
    if (!numeric.length) return { error: "The dataset has no numeric feature columns." };
    const byClass = classNames.map((cls) => rows.filter((r) => String(r[target]) === cls));
    const stats = (vals: number[]) => {
      const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const sd = Math.sqrt(
        vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length - 1),
      );
      return { mean, sd: sd || Math.abs(mean) * 0.05 || 0.1 };
    };
    const def: DatasetDef = {
      key: `dataset:${ds.id}`,
      title: ds.name,
      target,
      classNames,
      priors: byClass.map((g) => g.length / labels.length),
      nRows: rows.length,
      features: numeric.map((name) => {
        const s = byClass.map((g) =>
          stats(g.map((r) => r[name]).filter((v): v is number => typeof v === "number")),
        );
        return {
          name,
          dtype: "numeric",
          description: "",
          unit: "",
          means: s.map((x) => round(x.mean, 4)),
          sds: s.map((x) => round(x.sd, 4)),
          digits: 2,
        };
      }),
    };
    return { def, ignored };
  }

  createModel(
    input: T.CreateModelRequest,
    actor: string,
    upload?: { dataset: DatasetRec; def: DatasetDef },
  ): ModelRec {
    const def = upload?.def ?? BUILTIN_DATASETS[input.dataset];
    if (!def) throw new Error(`Unknown dataset '${input.dataset}'`);
    const now = Date.now();
    const buckets: Bucket[] = [];
    for (let i = 0; i < N_BUCKETS; i++)
      buckets.push({
        t: this.hourStart - (N_BUCKETS - 1 - i) * H,
        count: 0,
        avg: 0,
        p95: 0,
        classCounts: def.classNames.map(() => 0),
        labeled: 0,
        correct: 0,
      });
    const m: ModelRec = {
      story: null,
      name: input.name,
      displayName: input.display_name,
      description: input.description ?? null,
      datasetKey: def.key,
      def,
      createdMs: now,
      updatedMs: now,
      archivedMs: null,
      card: { ...EMPTY_CARD },
      versions: [],
      policy: {
        ...this.models[0]!.policy,
        ...STORIES[0]!.policy,
        model_name: input.name,
        updated_at: iso(now),
        updated_by: actor,
        auto_promote: true,
      },
      buckets,
      cumulative: buckets.map(() => 0),
      generatedTotal: 0,
      live: [],
      feedback: new Map(),
      retrainedHoursAgo: null,
      injected: null,
      referenceDatasetId: null,
      importance: {},
      rate: 0,
      latencyMs: 3.8,
      labelFraction: 0.3,
    };
    this.models.push(m);
    if (upload) {
      // The upload itself becomes the reference, attached to the new model.
      upload.dataset.model_name ??= m.name;
      m.referenceDatasetId = upload.dataset.id;
    } else {
      const ds = this.addDataset({
        name: `${def.key}-reference`,
        model_name: m.name,
        kind: "reference",
        createdMs: now,
        createdBy: actor,
        generator: { def, seed: `${m.name}-ref`, withTarget: true },
        nRows: def.nRows,
      });
      m.referenceDatasetId = ds.id;
    }
    this.addEvent({
      type: "model.created",
      severity: "info",
      model_name: m.name,
      title: `Model ${m.displayName} created`,
      message: `Registered on ${upload ? `the uploaded dataset ${def.title}` : `the builtin ${def.title} dataset`} (${def.features.length} features, ${def.classNames.length} classes).`,
      payload: { dataset: def.key },
      actor,
    });
    return m;
  }
}

/**
 * Wall-clock multiplier for mock jobs, read from `localStorage["driftwise.mock.jobSpeed"]` (1–100,
 * default 1). End-to-end tests and the recorded demo tour set it so a 12-second training job — and
 * the long-running seeded one ahead of it in the single-worker queue — finish quickly.
 */
export function mockJobSpeed(): number {
  try {
    const raw = Number(globalThis.localStorage?.getItem("driftwise.mock.jobSpeed"));
    return Number.isFinite(raw) && raw >= 1 ? Math.min(raw, 100) : 1;
  } catch {
    return 1;
  }
}

let instance: MockDb | null = null;

export function getDb(): MockDb {
  instance ??= new MockDb();
  return instance;
}

export function resetDb(now?: number): MockDb {
  instance = new MockDb(now);
  return instance;
}

const STEP_LABELS: Record<T.DemoStoryStepKey, string> = {
  traffic: "Send simulated drifted traffic",
  check: "Run a drift check",
  retrain: "Retrain on the labelled answers",
  gate: "Approval gate",
};

function step(
  key: T.DemoStoryStepKey,
  state: T.DemoStoryStepState,
  detail: string | null = null,
  jobId: number | null = null,
): T.DemoStoryStep {
  return { key, label: STEP_LABELS[key], state, detail, job_id: jobId };
}

/** The same steps as `services/demo_story._steps`. */
function demoSteps(story: T.Job, r: T.JobResult, retrain: T.Job | undefined): T.DemoStoryStep[] {
  const { status, progress } = story;
  if (status === "queued" || status === "running") {
    const checking = status === "running" && progress >= 0.7;
    return [
      step(
        "traffic",
        checking ? "done" : status === "running" ? "running" : "waiting",
        null,
        story.id,
      ),
      step("check", checking ? "running" : "waiting", null, story.id),
      step("retrain", "waiting"),
      step("gate", "waiting"),
    ];
  }
  if (status !== "succeeded") {
    const stopped = status === "failed" ? "failed" : "skipped";
    return [
      step("traffic", progress >= 0.7 ? "done" : stopped, story.error, story.id),
      step("check", progress >= 0.7 ? stopped : "skipped", null, story.id),
      step("retrain", "skipped"),
      step("gate", "skipped"),
    ];
  }
  const traffic = step(
    "traffic",
    "done",
    `${r.n ?? 0} requests, ${r.labeled ?? 0} with the right answer`,
    story.id,
  );
  const share = Math.round((r.drift_share ?? 0) * 100);
  const check = step(
    "check",
    "done",
    r.dataset_drift
      ? `Drift found: ${String(r.n_drifted)} of ${String(r.n_features)} inputs (${share}%)`
      : `No drift found (${share}% of inputs moved)`,
    story.id,
  );
  if (!retrain) {
    const why =
      r.retrain_reason === "no_drift"
        ? "Nothing to retrain"
        : r.retrain_reason === "declined"
          ? "The policy did not retrain, and the story was asked not to"
          : "No retrain";
    return [traffic, check, step("retrain", "skipped", why), step("gate", "skipped")];
  }
  const who =
    {
      policy: "Queued by the model's policy",
      already_running: "A retrain was already running",
      story: "Queued by the demo story: a drift retrain ran recently",
      story_policy_off: "Queued by the demo story: auto-retrain is off for this model",
    }[String(r.retrain_reason)] ?? "Queued";
  if (retrain.status === "queued" || retrain.status === "running")
    return [
      traffic,
      check,
      step("retrain", retrain.status === "running" ? "running" : "waiting", who, retrain.id),
      step("gate", "waiting"),
    ];
  if (retrain.status !== "succeeded")
    return [
      traffic,
      check,
      step(
        "retrain",
        retrain.status === "failed" ? "failed" : "skipped",
        retrain.error ?? `The retrain was ${retrain.status}`,
        retrain.id,
      ),
      step("gate", "skipped"),
    ];
  const out = retrain.result ?? {};
  const version = out.version;
  const gate = out.promoted
    ? `v${version} passed and now serves the traffic`
    : out.decision?.promote
      ? `v${version} passed and waits for a person to promote it`
      : `v${version} was held back: ${out.decision?.message ?? "it did not win"}`;
  return [
    traffic,
    check,
    step("retrain", "done", `${who}; trained v${version}`, retrain.id),
    step("gate", "done", gate, retrain.id),
  ];
}
