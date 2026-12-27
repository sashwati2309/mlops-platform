/**
 * Types mirroring the REST API contract in docs/design/SPEC.md §7 exactly.
 * JSON is snake_case on the wire and we keep it that way end to end — no mapping layer.
 * Timestamps are ISO-8601 UTC strings.
 */

export type ISODateString = string;

// ---------------------------------------------------------------------------
// Common
// ---------------------------------------------------------------------------

export interface Paginated<T> {
  items: T[];
  total: number;
}

export interface ErrorEnvelope {
  error: { code: string; message: string; details?: Record<string, unknown> };
}

export type Role = "admin" | "editor" | "viewer";

// ---------------------------------------------------------------------------
// 7.1 Auth & users
// ---------------------------------------------------------------------------

export interface User {
  id: number;
  email: string;
  name: string;
  role: Role;
  is_active: boolean;
  created_at: ISODateString;
  last_login_at: ISODateString | null;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  user: User;
}

/** POST /auth/password — the signed-in user changes their own password (session only). */
export interface ChangePasswordRequest {
  current_password: string;
  new_password: string;
}

export interface CreateUserRequest {
  email: string;
  name: string;
  password: string;
  role: Role;
}

export interface UpdateUserRequest {
  name?: string;
  role?: Role;
  is_active?: boolean;
  password?: string;
}

export interface ApiKey {
  id: number;
  name: string;
  prefix: string;
  created_at: ISODateString;
  last_used_at: ISODateString | null;
  revoked_at: ISODateString | null;
  /** Only ever narrows the owner's role. */
  access: ApiKeyAccess;
  /** Null: never expires. */
  expires_at: ISODateString | null;
  user_email: string;
}

export type ApiKeyAccess = "read" | "predict" | "full";

export interface CreateApiKeyRequest {
  name: string;
  access?: ApiKeyAccess;
  expires_in_days?: number | null;
}

export interface ApiKeyCreated extends ApiKey {
  /** Plaintext key — returned exactly once, at creation. */
  key: string;
}

export type AlertKind = "slack" | "webhook";
export type AlertMinSeverity = "info" | "warning" | "error";

/** An outgoing webhook. Its URL and signing secret are write-only. */
export interface AlertChannel {
  id: number;
  name: string;
  kind: AlertKind;
  /** Host and last characters of the URL, enough to recognise it. */
  url_hint: string;
  has_secret: boolean;
  min_severity: AlertMinSeverity;
  /** Event types (`drift.detected`) or groups (`drift.`); empty = every event. */
  event_types: string[];
  enabled: boolean;
  created_by: string | null;
  created_at: ISODateString;
  updated_at: ISODateString;
  last_success_at: ISODateString | null;
  last_error: string | null;
  last_error_at: ISODateString | null;
}

export interface CreateAlertChannelRequest {
  name: string;
  kind: AlertKind;
  url: string;
  secret?: string;
  min_severity: AlertMinSeverity;
  event_types: string[];
  enabled?: boolean;
}

/** Fields left out stay as they are; an empty `secret` removes it. */
export type UpdateAlertChannelRequest = Partial<CreateAlertChannelRequest>;

export interface AlertTestResult {
  ok: boolean;
  error: string | null;
}

// ---------------------------------------------------------------------------
// 7.2 System
// ---------------------------------------------------------------------------

export interface SystemInfo {
  app_name: string;
  version: string;
  environment: string;
  demo_mode: boolean;
  mlflow_ui_url: string;
  object_store_console_url: string;
  /**
   * Largest accepted upload in MB (`DRIFTWISE_MAX_UPLOAD_MB`, W4 contract §4). The upload dialog
   * checks files against it and falls back to `UPLOAD_LIMITS.maxMb` (50) on older APIs.
   */
  max_upload_mb?: number;
}

/** Optional parts of the console and API (`services/features.py`). */
export type FeatureKey =
  | "experiments"
  | "playground"
  | "system_map"
  | "live"
  | "simulate_drift"
  | "connect"
  | "mcp"
  | "model_cards"
  | "explanations"
  | "batch_scoring"
  | "lineage"
  | "data_checks"
  | "tuning"
  | "accuracy_alerts"
  | "shadow"
  | "notebooks"
  | "ai_insights"
  | "ai_assistant";

export interface Feature {
  key: FeatureKey;
  label: string;
  description: string;
  enabled: boolean;
  default: boolean;
  /** Fixed by the server setting `DRIFTWISE_FEATURES`. */
  locked: boolean;
  updated_at: string | null;
  updated_by: string | null;
}

/** GET /system/notebooks: the optional JupyterLab workspace (`DRIFTWISE_NOTEBOOK_URL`). */
export interface NotebookLink {
  /** Opens in a new tab with its own token or password; null when not set. */
  url: string | null;
}

export type ComponentStatus = "up" | "down";
export type OverallHealth = "healthy" | "degraded" | "down";

export interface ComponentHealth {
  status: ComponentStatus;
  latency_ms: number | null;
  detail: string | null;
}

export interface SystemHealth {
  status: OverallHealth;
  version: string;
  uptime_s: number;
  components: {
    database: ComponentHealth;
    mlflow: ComponentHealth;
    worker: ComponentHealth;
  };
}

// ---------------------------------------------------------------------------
// 7.3 Overview
// ---------------------------------------------------------------------------

export interface OverviewKpis {
  models: number;
  predictions_24h: number;
  avg_latency_ms_24h: number;
  p95_latency_ms_24h: number;
  drift_alerts_7d: number;
  jobs_running: number;
  live_accuracy_7d: number | null;
  labeled_24h: number;
}

export interface TrafficPoint {
  ts: ISODateString;
  count: number;
  /** Null for a bucket without traffic (W4 contract §3) — charts draw a gap, not 0 ms. */
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
}

export interface ModelTrafficPoint extends TrafficPoint {
  class_counts: Record<string, number>;
}

export interface Overview {
  kpis: OverviewKpis;
  models: ModelSummary[];
  recent_events: Event[];
  traffic: TrafficPoint[];
}

/** GET /live — one snapshot of what happens now, for the Live page and the system map. */
export interface Live {
  ts: ISODateString;
  traffic: {
    /** Predictions per second, mean of the last minute. */
    per_second: number;
    /** Predictions in the last `window_seconds`. */
    count: number;
    p50_latency_ms: number | null;
    p95_latency_ms: number | null;
    window_seconds: number;
    bucket_seconds: number;
    /** Complete buckets only, oldest first. */
    series: LivePoint[];
  };
  /** Answers checked against the truth: the newest `limit` of the last `window_hours`. */
  labels: {
    count: number;
    correct: number;
    share: number | null;
    window_hours: number;
    limit: number;
  };
  predictions: LivePrediction[];
  events: Event[];
  /** Running jobs, then queued ones. */
  jobs: LiveJob[];
}

export interface LivePoint {
  ts: ISODateString;
  per_second: number;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
}

export type LivePrediction = Pick<
  Prediction,
  | "id"
  | "model_name"
  | "model_version"
  | "prediction"
  | "latency_ms"
  | "source"
  | "created_at"
  | "label"
  | "correct"
> & { confidence: number | null };

export type LiveJob = Pick<
  Job,
  "id" | "type" | "model_name" | "status" | "trigger" | "progress" | "created_at" | "started_at"
>;

// ---------------------------------------------------------------------------
// 7.4 Models & versions
// ---------------------------------------------------------------------------

export type DriftStatus = "healthy" | "warning" | "drifting" | "unknown";
export type VersionStatus = "candidate" | "champion" | "archived" | "rejected";
export type Algorithm = "random_forest" | "gradient_boosting" | "logistic_regression";

export type Metrics = Record<string, number>;

export interface VersionRef {
  version: number;
  metrics: Metrics;
  promoted_at: ISODateString | null;
  algorithm: Algorithm | string;
}

export interface ModelSummary {
  name: string;
  display_name: string;
  description: string | null;
  task: "classification";
  dataset: string;
  n_features: number;
  class_names: string[];
  champion: VersionRef | null;
  challenger: VersionRef | null;
  latest_version: number | null;
  n_versions: number;
  drift_status: DriftStatus;
  last_drift_check_at: ISODateString | null;
  drift_share: number | null;
  predictions_24h: number;
  live_accuracy: number | null;
  /** When the model was archived; null while it is in use. */
  archived_at: string | null;
  created_at: ISODateString;
  updated_at: ISODateString;
}

export interface FeatureSchema {
  name: string;
  dtype: "numeric";
  description: string;
  unit: string;
}

export interface ModelSchema {
  features: FeatureSchema[];
  target: string;
  class_names: string[];
}

export interface ModelDetail extends ModelSummary {
  schema: ModelSchema;
  policy: Policy;
  /** Dataset drift checks compare against (changes with POST /models/{name}/reference). */
  reference_dataset_id?: number | null;
  /** Present on the POST /models response when train_now was requested. */
  initial_job_id?: number | null;
  /**
   * POST /models response for a `dataset:<id>` model: columns dropped because they are non-numeric
   * or unused (W4 contract §5).
   */
  ignored_columns?: string[];
}

export interface CreateModelRequest {
  name: string;
  display_name: string;
  description?: string;
  /** A builtin dataset (`iris`, `wine`, `breast_cancer`) or an upload as `dataset:<id>`. */
  dataset: string;
  /** Target column of an uploaded dataset (API default: `target`, else the last column). */
  target?: string;
  train_now?: boolean;
  algorithm?: Algorithm;
}

export interface UpdateModelRequest {
  display_name?: string;
  description?: string;
}

export type JobTrigger = "manual" | "schedule" | "drift" | "accuracy" | "api" | "seed";

export interface ModelVersion {
  version: number;
  run_id: string | null;
  aliases: string[];
  status: VersionStatus;
  metrics: Metrics;
  params: Record<string, string>;
  tags: Record<string, string>;
  algorithm: Algorithm | string;
  created_at: ISODateString;
  promoted_at: ISODateString | null;
  promoted_by: string | null;
  reason: string | null;
  n_train: number | null;
  n_production_rows: number | null;
  trigger: JobTrigger | string | null;
}

export interface ModelVersionDetail extends ModelVersion {
  confusion_matrix: number[][];
  class_names: string[];
  feature_importance: Record<string, number>;
}

export interface PromoteRequest {
  reason?: string;
}

export interface RollbackRequest {
  version?: number;
  reason?: string;
}

export interface CompareResponse {
  versions: ModelVersionDetail[];
}

/** The part of a model card that editors write. It belongs to the model, not to one version. */
export interface ModelCardTexts {
  purpose: string;
  intended_use: string;
  limitations: string;
}

export interface ModelCardText extends ModelCardTexts {
  updated_at: ISODateString | null;
  updated_by: string | null;
}

/** GET /models/{name}/versions/{version}/card — null means that the fact was not recorded. */
export interface ModelCard {
  model_name: string;
  display_name: string;
  description: string;
  task: string;
  version: number;
  status: VersionStatus;
  trained_at: ISODateString | null;
  generated_at: ISODateString;
  text: ModelCardText;
  training: {
    source: string | null;
    reference_dataset_id: number | null;
    reference_dataset_name: string | null;
    n_reference_rows: number | null;
    n_train: number | null;
    n_test: number | null;
    n_production_rows: number | null;
    target: string | null;
    features: string[];
    class_names: string[];
    trigger: string | null;
    started_by: string | null;
    job_id: number | null;
  };
  algorithm: string | null;
  hyperparams: Record<string, string>;
  metrics: Metrics;
  /** The champion at the time; `same_data` = scored on the same held-back rows. */
  champion: { version: number; metrics: Metrics; same_data: boolean } | null;
  gate: { passed: boolean; reason: string | null; message: string | null } | null;
  approval: {
    approved_by: string | null;
    approved_at: ISODateString;
    automatic: boolean;
    reason: string | null;
  } | null;
  drift: {
    report_id: number;
    status: DriftStatus;
    n_drifted: number;
    n_features: number;
    checked_at: ISODateString;
  } | null;
  live: { accuracy: number; n_labeled: number; days: number } | null;
}

// ---------------------------------------------------------------------------
// 7.5 Experiments & runs
// ---------------------------------------------------------------------------

export interface Experiment {
  id: string;
  name: string;
  n_runs: number;
  last_run_at: ISODateString | null;
}

export type RunStatus = "RUNNING" | "SCHEDULED" | "FINISHED" | "FAILED" | "KILLED";

export interface Run {
  run_id: string;
  run_name: string | null;
  experiment_id: string;
  experiment_name: string;
  status: RunStatus | string;
  start_time: ISODateString | null;
  end_time: ISODateString | null;
  duration_s: number | null;
  metrics: Metrics;
  params: Record<string, string>;
  tags: Record<string, string>;
  model_name: string | null;
  model_version: number | null;
}

export interface MetricPoint {
  step: number;
  value: number;
  timestamp: number | ISODateString;
}

export interface RunDetail extends Run {
  metric_history: Record<string, MetricPoint[]>;
  artifacts: string[];
}

// ---------------------------------------------------------------------------
// 7.6 Jobs
// ---------------------------------------------------------------------------

export type JobType =
  | "train"
  | "drift_check"
  | "retrain_pipeline"
  | "simulate_traffic"
  | "seed_demo"
  | "batch_predict"
  | "accuracy_check"
  | "tune"
  | "demo_story";
/** What POST /jobs accepts; a batch starts with an upload, a demo story with its own route. */
export type LaunchableJobType = Exclude<JobType, "batch_predict" | "demo_story">;
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export type PromotionReason =
  | "no_champion"
  | "beats_champion"
  | "below_floor"
  | "did_not_beat_champion"
  | "metric_missing"
  | "guardrail_failed"
  | "shadow_not_passed";

/**
 * One secondary metric the candidate must not regress on (W4 contract §7). `tolerance` is the
 * largest allowed regression in the metric's own units (a rise for losses, a drop otherwise).
 */
export interface GuardrailCheck {
  metric: string;
  candidate: number | null;
  champion: number | null;
  tolerance: number;
  passed: boolean;
}

export interface PromotionDecision {
  promote: boolean;
  reason: PromotionReason | string;
  message: string;
  metric: string;
  /** Champion value re-scored on the candidate's hold-out split, not its own offline metric. */
  candidate_value: number | null;
  champion_value: number | null;
  delta: number | null;
  /** Present when the policy has guardrail metrics and there was a champion to compare with. */
  guardrails?: GuardrailCheck[];
  /** Present when the policy requires a passed shadow test and there was a champion. */
  shadow?: GateShadow | null;
}

/** The shadow test the gate looked at (`decision.shadow` in a train job result). */
export interface GateShadow {
  required: boolean;
  test_id: number | null;
  rule: ShadowRule;
  passed: boolean;
  reason: ShadowReason | null;
  message: string;
  checks?: ShadowCheck[];
}

export interface TrainJobParams {
  algorithm?: Algorithm;
  hyperparams?: Record<string, number | string | boolean | null>;
  include_feedback?: boolean;
  auto_promote?: boolean;
}

export interface DriftCheckJobParams {
  window_hours?: number;
  min_samples?: number;
}

export interface RetrainJobParams extends DriftCheckJobParams, TrainJobParams {
  force?: boolean;
  /** Set when an accuracy check queued the retrain. */
  accuracy_check_id?: number;
}

export interface AccuracyCheckJobParams {
  window_hours?: number;
  min_labels?: number;
}

export interface SimulateTrafficJobParams {
  n: number;
  drift: number;
  drift_features?: string[];
  label_fraction: number;
}

/** POST /batch-predictions */
export interface BatchPredictJobParams {
  /** Id of the stored file. */
  file: string;
  filename: string;
  n_rows: number;
  version: number;
}

/** `tune` (feature `tuning`): try every algorithm with several settings, train the best. */
export interface TuneJobParams {
  algorithms?: Algorithm[];
  search?: "grid" | "random";
  /** Trials per algorithm, 1–20. */
  max_trials?: number;
  /** No new trial starts after this many seconds (10–3600). */
  time_budget_s?: number;
  include_feedback?: boolean;
  auto_promote?: boolean;
  seed?: number;
}

/** POST /models/{name}/demo-story */
export interface DemoStoryRequest {
  n?: number;
  drift?: number;
  drift_features?: string[];
  retrain?: boolean;
  seed?: number;
}

export type DemoStoryStepKey = "traffic" | "check" | "retrain" | "gate";
export type DemoStoryStepState = "waiting" | "running" | "done" | "skipped" | "failed";

export interface DemoStoryStep {
  key: DemoStoryStepKey;
  label: string;
  state: DemoStoryStepState;
  detail: string | null;
  /** The job that does this step. */
  job_id: number | null;
}

/** A demo story: its job and the retrain it led to, as four steps. Everything it sends is made up. */
export interface DemoStory {
  job_id: number;
  model_name: string;
  simulated: true;
  status: "running" | "finished" | "failed" | "cancelled";
  created_at: ISODateString;
  created_by: string | null;
  params: { n: number; drift: number; drift_features: string[]; retrain: boolean };
  steps: DemoStoryStep[];
  report_id: number | null;
  retrain_job_id: number | null;
  new_version: number | null;
  /** Whether the approval gate promoted the new version; null until it decided. */
  promoted: boolean | null;
  /** Seconds until the next story may start for this model. */
  cooldown_s: number;
}

export type JobParams =
  | TrainJobParams
  | TuneJobParams
  | DriftCheckJobParams
  | RetrainJobParams
  | AccuracyCheckJobParams
  | SimulateTrafficJobParams
  | BatchPredictJobParams
  | DemoStoryRequest
  | Record<string, unknown>;

export interface JobResult {
  // train
  version?: number;
  metrics?: Metrics;
  decision?: PromotionDecision;
  promoted?: boolean;
  /** Shadow test the gate started for this candidate (decision `shadow_not_passed`). */
  shadow_test_id?: number | null;
  // drift_check
  report_id?: number;
  dataset_drift?: boolean;
  drift_share?: number;
  retrain_job_id?: number | null;
  skipped?: boolean;
  // accuracy_check (also `retrain_job_id`)
  check_id?: number;
  status?: AccuracyCheckStatus;
  accuracy?: number | null;
  threshold?: number | null;
  // simulate_traffic
  n?: number;
  labeled?: number;
  // batch_predict
  model_version?: number;
  n_rows?: number;
  n_failed?: number;
  expires_at?: ISODateString;
  // tune
  tuning?: TuningResult;
  [key: string]: unknown;
}

export interface TuningTrial {
  index: number;
  algorithm: Algorithm;
  /** Settings changed from the algorithm's defaults; `{}` = the defaults. */
  hyperparams: Record<string, number | string | boolean | null>;
  status: "ok" | "failed" | "skipped";
  /** Scored on validation rows, never on the hold-out. */
  metrics: Partial<Record<string, number>>;
  fit_s: number | null;
  error: string | null;
  /** Within every guardrail of the best trial. */
  eligible: boolean;
  /** 1 = the winner; null until the search ends, and for failed or skipped trials. */
  rank: number | null;
  run_id: string | null;
}

export interface TuningResult {
  metric: string;
  search: "grid" | "random";
  seed: number;
  algorithms: Algorithm[];
  max_trials: number;
  time_budget_s: number;
  parent_run_id: string;
  trials: TuningTrial[];
  /** True while the search runs: the list grows. */
  running: boolean;
  n_trials: number;
  n_succeeded?: number;
  n_failed?: number;
  n_skipped?: number;
  best_index?: number;
  best_run_id?: string | null;
  notes?: string[];
  n_fit_rows?: number;
  n_validation_rows?: number;
  search_s?: number;
  budget_exhausted?: boolean;
}

export type DataCheckKey = "missing_values" | "types" | "ranges" | "new_categories";

export interface DataCheckIssue {
  message: string;
  feature: string | null;
  value: number | null;
  limit: number | null;
}

export interface DataCheck {
  key: DataCheckKey;
  label: string;
  passed: boolean;
  n_issues: number;
  issues: DataCheckIssue[];
  details: Record<string, unknown>;
}

/** Data checks before training (feature `data_checks`), on a job or a dataset. */
export interface DataCheckReport {
  status: "passed" | "warning" | "failed";
  policy: DataCheckPolicy;
  summary: string;
  n_issues: number;
  source: "training" | "dataset";
  checked_at: ISODateString;
  job_id: number | null;
  model_name: string | null;
  dataset_id: number | null;
  reference_dataset_id: number | null;
  n_rows: number;
  n_reference_rows: number;
  n_production_rows: number;
  thresholds: Record<string, number>;
  checks: DataCheck[];
}

export type DataCheckPolicy = "warn" | "block";

export type LineageNodeKind =
  "dataset" | "feedback" | "job" | "run" | "version" | "predictions" | "drift_report";

export interface LineageNode {
  /** `<kind>:<key>`, stable between calls. */
  id: string;
  kind: LineageNodeKind;
  label: string;
  timestamp: ISODateString | null;
  /** Console path of the node's page. */
  link: string | null;
  status: string | null;
  details: Record<string, unknown>;
}

export interface LineageEdge {
  source: string;
  target: string;
  kind: "trained" | "logged" | "produced" | "registered" | "served" | "checked" | "triggered";
}

/** GET /models/{name}/lineage (feature `lineage`). */
export interface LineageGraph {
  model_name: string;
  version: number | null;
  nodes: LineageNode[];
  edges: LineageEdge[];
  truncated: boolean;
  generated_at: ISODateString;
}

export interface Job {
  id: number;
  type: JobType;
  model_name: string;
  status: JobStatus;
  trigger: JobTrigger;
  params: JobParams;
  result: JobResult | null;
  error: string | null;
  logs: string | null;
  progress: number;
  created_by: string | null;
  created_at: ISODateString;
  started_at: ISODateString | null;
  finished_at: ISODateString | null;
  duration_s: number | null;
  cancel_requested?: boolean;
  /** Data checks run before training; also kept when the job failed on them. */
  data_checks?: DataCheckReport | null;
}

export interface CreateJobRequest {
  type: LaunchableJobType;
  model_name: string;
  params: JobParams;
}

export interface JobFilters {
  model?: string;
  status?: JobStatus;
  type?: JobType;
  limit?: number;
  offset?: number;
}

// ---------------------------------------------------------------------------
// 7.7 Serving, predictions & feedback
// ---------------------------------------------------------------------------

export type FeatureValues = Record<string, number>;

export interface PredictRequest {
  instances: FeatureValues[];
  return_probabilities?: boolean;
}

export interface PredictionResult {
  id: string;
  prediction: string;
  class_index: number;
  probabilities: Record<string, number> | null;
}

export interface PredictResponse {
  model_name: string;
  model_version: number;
  predictions: PredictionResult[];
  latency_ms: number;
}

export interface ExplainRequest {
  instance: FeatureValues;
  /** Default: the champion. */
  version?: number;
}

/** POST /models/{name}/explain: `base_value` plus all contributions equals `value`. */
export interface Explanation {
  model_name: string;
  model_version: number;
  prediction: string;
  base_value: number;
  value: number;
  /** Largest effect first. */
  contributions: { feature: string; value: number; contribution: number }[];
  n_samples: number;
}

export type PredictionSource = "api" | "ui" | "simulator";

export interface Prediction {
  id: string;
  model_name: string;
  model_version: number;
  features: FeatureValues;
  prediction: string;
  class_index: number;
  probabilities: Record<string, number> | null;
  latency_ms: number;
  source: PredictionSource;
  created_at: ISODateString;
  label: string | null;
  label_at: ISODateString | null;
  correct: boolean | null;
}

export interface FeedbackRequest {
  label: string;
}

export interface BatchFeedbackRequest {
  items: { prediction_id: string; label: string }[];
}

export interface PerformancePoint {
  ts: ISODateString;
  accuracy: number | null;
  n_labeled: number;
}

// ---------------------------------------------------------------------------
// 7.8 Monitoring
// ---------------------------------------------------------------------------

export interface DriftStats {
  mean: number;
  std: number;
  min: number;
  p25: number;
  p50: number;
  p75: number;
  max: number;
}

export interface FeatureDrift {
  feature: string;
  ks_statistic: number;
  p_value: number;
  psi: number;
  js_distance: number;
  drifted: boolean;
  /** Numeric features: summary statistics. Categorical (the prediction): class → proportion. */
  reference_stats: DriftStats | CategoricalStats;
  current_stats: DriftStats | CategoricalStats;
  /** `labels` is present for categorical distributions (one per bin). */
  histogram: { bin_edges: number[]; reference: number[]; current: number[]; labels?: string[] };
}

/** Class proportions of a categorical distribution, e.g. `{setosa: 0.33, …}`. */
export type CategoricalStats = Record<string, number>;

export interface DriftThresholds {
  ks_pvalue: number;
  psi: number;
  psi_min_for_ks: number;
  drift_share: number;
}

export interface DriftReportSummary {
  id: number;
  model_name: string;
  model_version: number | null;
  created_at: ISODateString;
  window_start: ISODateString;
  window_end: ISODateString;
  n_reference: number;
  n_current: number;
  dataset_drift: boolean;
  drift_share: number;
  n_drifted: number;
  n_features: number;
}

export interface DriftReport extends DriftReportSummary {
  features: FeatureDrift[];
  prediction_drift: FeatureDrift | null;
  thresholds: DriftThresholds;
  /** Checked made-up traffic from a demo story, not real traffic. */
  simulated?: boolean;
}

export interface DriftTimelinePoint {
  report_id: number;
  created_at: ISODateString;
  drift_share: number;
  dataset_drift: boolean;
  features: Record<string, number>;
}

export interface MonitoringSummaryRow {
  model_name: string;
  display_name: string;
  drift_status: DriftStatus;
  drift_share: number | null;
  last_check_at: ISODateString | null;
  n_drifted: number;
  n_features: number;
}

// ---------------------------------------------------------------------------
// 7.9 Datasets
// ---------------------------------------------------------------------------

export type DatasetKind = "reference" | "training" | "upload";

export interface Dataset {
  id: number;
  name: string;
  model_name: string | null;
  kind: DatasetKind;
  n_rows: number;
  n_cols: number;
  columns: string[];
  created_by: string | null;
  created_at: ISODateString;
  /** Columns a model built from this dataset ignored (non-numeric/unused), when the API says. */
  ignored_columns?: string[];
}

export interface FeatureProfile {
  mean: number;
  std: number;
  min: number;
  p25: number;
  p50: number;
  p75: number;
  max: number;
  missing: number;
  histogram: { bin_edges: number[]; counts: number[] };
}

export interface DatasetProfile {
  n_rows: number;
  n_cols: number;
  features: Record<string, FeatureProfile>;
  target: Record<string, number> | null;
}

export interface DatasetDetail extends Dataset {
  profile: DatasetProfile;
  preview: Record<string, number | string | null>[];
  /** The newest data check of this file; null while `data_checks` is off or never checked. */
  checks?: DataCheckReport | null;
}

// ---------------------------------------------------------------------------
// 7.10 Automation & activity
// ---------------------------------------------------------------------------

export interface Policy {
  model_name: string;
  enabled: boolean;
  drift_check_interval_minutes: number;
  window_hours: number;
  min_samples: number;
  drift_share_threshold: number;
  ks_pvalue_threshold: number;
  psi_threshold: number;
  auto_retrain: boolean;
  auto_promote: boolean;
  promotion_metric: string;
  promotion_min_delta: number;
  /**
   * Secondary metrics a candidate must not regress on beyond `guardrail_tolerance` (assumed field
   * names for W4 contract §7; the console hides the guardrail settings when the API omits them).
   */
  guardrail_metrics?: string[];
  guardrail_tolerance?: number;
  include_feedback: boolean;
  /** Live accuracy checks (part `accuracy_alerts`); absent from older APIs. */
  accuracy_enabled?: boolean;
  /** Lowest acceptable live accuracy (0–1); null = no absolute floor. */
  accuracy_floor?: number | null;
  /** Largest allowed fall below the champion's hold-out accuracy, in accuracy points. */
  accuracy_drop?: number | null;
  accuracy_window_hours?: number;
  accuracy_min_labels?: number;
  accuracy_action?: AccuracyAction;
  /** What problems found by the data checks before training do (feature `data_checks`). */
  data_check_policy?: DataCheckPolicy;
  /** The gate also wants a passed shadow test (older APIs omit the shadow fields). */
  require_shadow?: boolean;
  shadow_min_samples?: number;
  /** 0 does not check agreement. */
  shadow_min_agreement?: number;
  /** 0 does not check accuracy. */
  shadow_min_labeled?: number;
  shadow_min_accuracy_delta?: number;
  updated_at: ISODateString | null;
  updated_by: string | null;
}

export type PolicyUpdate = Omit<Policy, "model_name" | "updated_at" | "updated_by">;

// --- live accuracy checks (X-10b) -------------------------------------------

export type AccuracyAction = "alert" | "retrain" | "both";
export type AccuracyCheckStatus =
  "ok" | "low" | "insufficient_labels" | "no_threshold" | "no_champion";
export type AccuracyState = "ok" | "low" | "unknown";

/** GET /models/{name}/accuracy → checks */
export interface AccuracyCheck {
  id: number;
  model_name: string;
  /** The champion whose labelled predictions were counted. */
  model_version: number | null;
  job_id: number | null;
  created_at: ISODateString;
  window_start: ISODateString;
  window_end: ISODateString;
  n_labeled: number;
  n_correct: number;
  accuracy: number | null;
  /** The version's accuracy on its hold-out data. */
  baseline: number | null;
  /** Below this the check is `low` (the stricter of floor and drop). */
  threshold: number | null;
  status: AccuracyCheckStatus;
}

/** GET /models/{name}/accuracy */
export interface AccuracyStatus {
  model_name: string;
  state: AccuracyState;
  state_since: ISODateString | null;
  state_version: number | null;
  enabled: boolean;
  action: AccuracyAction;
  floor: number | null;
  drop: number | null;
  window_hours: number;
  min_labels: number;
  champion_version: number | null;
  baseline: number | null;
  threshold: number | null;
  latest: AccuracyCheck | null;
  /** Oldest first. */
  checks: AccuracyCheck[];
}

export type EventSeverity = "info" | "success" | "warning" | "error";

export type EventType =
  | "model.created"
  | "model.trained"
  | "model.promoted"
  | "model.rejected"
  | "model.rolled_back"
  | "model.archived"
  | "model.restored"
  | "model.card_updated"
  | "drift.detected"
  | "drift.cleared"
  | "accuracy.dropped"
  | "accuracy.recovered"
  | "retrain.triggered"
  | "job.failed"
  | "dataset.uploaded"
  | "dataset.deleted"
  | "reference.changed"
  | "policy.updated"
  | "api_key.created"
  | "api_key.revoked"
  | "user.created"
  | "user.password_changed"
  | "alert_channel.created"
  | "alert_channel.updated"
  | "alert_channel.deleted"
  | "feature.changed"
  | "ai.settings_changed"
  | "ai.disconnected"
  | "data_checks.failed"
  | "demo.started"
  | "shadow.started"
  | "shadow.stopped"
  | "shadow.completed";

export interface Event {
  id: number;
  type: EventType | string;
  severity: EventSeverity;
  model_name: string | null;
  title: string;
  message: string;
  payload: Record<string, unknown> | null;
  actor: string | null;
  created_at: ISODateString;
}

export interface EventFilters {
  model?: string;
  severity?: EventSeverity;
  type?: string;
  limit?: number;
  offset?: number;
}

// --- AI connection, insights and assistant (X-07) ----------------------------

export type AIProviderKind = "anthropic" | "openai" | "gemini" | "vertex" | "openai_compatible";

export interface AIProvider {
  kind: AIProviderKind;
  label: string;
  credential: "api_key" | "optional_key" | "service_account";
  /** Used when no model is given; empty means the model is required. */
  default_model: string;
  model_hint: string;
  base_url_hint: string;
}

/** The connection as an admin sees it. The API never returns a key, only a masked hint. */
export interface AISettings {
  configured: boolean;
  provider: AIProviderKind | null;
  base_url: string;
  model: string;
  has_key: boolean;
  key_hint: string;
  has_service_account: boolean;
  service_account_email: string;
  vertex_project: string;
  vertex_region: string;
  /** Tokens per calendar month (UTC); 0 = no limit. */
  monthly_token_limit: number;
  allow_raw_rows: boolean;
  /** False when the server's encryption key changed since the key was stored. */
  secrets_readable: boolean;
  updated_at: ISODateString | null;
  updated_by: string | null;
  providers: AIProvider[];
}

/** Left-out fields keep their value; `""` for a secret removes it. */
export interface AISettingsUpdate {
  provider?: AIProviderKind;
  base_url?: string;
  model?: string;
  api_key?: string;
  service_account_json?: string;
  vertex_project?: string;
  vertex_region?: string;
  monthly_token_limit?: number;
  allow_raw_rows?: boolean;
}

export interface AITestResult {
  ok: boolean;
  code: string | null;
  message: string;
  latency_ms: number;
  tokens: number;
}

export type AIUsageFeature = "insights" | "assistant" | "test";

export interface AIUsage {
  month: string;
  used_tokens: number;
  limit: number;
  remaining: number | null;
  limit_reached: boolean;
  by_feature: {
    feature: AIUsageFeature;
    input_tokens: number;
    output_tokens: number;
    requests: number;
  }[];
  history: { month: string; tokens: number }[];
}

export interface AIStatus {
  configured: boolean;
  provider: AIProviderKind | null;
  provider_label: string | null;
  model: string | null;
  limit_reached: boolean;
  allow_raw_rows: boolean;
}

export type InsightTone = "info" | "good" | "warning";

export interface Insights {
  scope: string;
  source: "rule" | "ai";
  label: "Rule-based" | "AI";
  notes: { text: string; tone: InsightTone }[];
  generated_at: ISODateString;
  cached: boolean;
  model: string | null;
  /** Why rule-based notes are shown although an AI service is connected. */
  fallback_reason: string | null;
}

export type InsightTarget =
  { kind: "overview" } | { kind: "model"; name: string } | { kind: "drift_report"; id: number };

export interface ChatSource {
  label: string;
  /** A path in the console. */
  href: string;
}

export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  sources: ChatSource[];
  tools: string[];
  input_tokens: number;
  output_tokens: number;
  error: string | null;
  created_at: ISODateString;
}

export interface Conversation {
  id: number;
  title: string;
  created_at: ISODateString;
  updated_at: ISODateString;
  n_messages: number;
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[];
}

/** Server-Sent Events of `POST /assistant/conversations/{id}/messages`. */
export type AssistantEvent =
  | { event: "start"; data: { conversation_id: number; message_id: number } }
  | { event: "tool"; data: { name: string; label: string } }
  | { event: "delta"; data: { text: string } }
  | { event: "error"; data: { code: string; message: string } }
  | { event: "done"; data: { message: ChatMessage } };

// ---------------------------------------------------------------------------
// Shadow tests (X-09)
// ---------------------------------------------------------------------------

export type ShadowStatus = "running" | "stopped" | "completed";
export type ShadowReason =
  "passed" | "too_few_samples" | "too_few_labels" | "low_agreement" | "accuracy_dropped";
export type ShadowFinishReason =
  "manual" | "budget" | "time" | "evidence" | "promoted" | "replaced" | "archived";

export interface LatencySummary {
  mean_ms: number | null;
  p50_ms: number | null;
  p95_ms: number | null;
}

export interface ShadowStats {
  samples: number;
  agreements: number;
  labeled: number;
  champion_correct: number;
  shadow_correct: number;
  agreement_rate: number | null;
  champion_accuracy: number | null;
  shadow_accuracy: number | null;
  /** Shadow accuracy minus champion accuracy on the same labelled rows. */
  accuracy_delta: number | null;
  champion_latency: LatencySummary;
  shadow_latency: LatencySummary;
}

export interface ShadowCheck {
  name: "samples" | "labels" | "agreement" | "accuracy_delta";
  required: number;
  actual: number | null;
  passed: boolean;
}

export interface ShadowVerdict {
  passed: boolean;
  reason: ShadowReason;
  message: string;
  checks: ShadowCheck[];
}

export interface ShadowRule {
  min_samples: number;
  min_agreement: number;
  min_labeled: number;
  min_accuracy_delta: number;
}

export interface ShadowTest {
  id: number;
  model_name: string;
  version: number;
  champion_version: number | null;
  status: ShadowStatus;
  sample_rate: number;
  max_requests: number | null;
  ends_at: ISODateString | null;
  origin: "manual" | "gate";
  auto_promote: boolean;
  requests_sampled: number;
  rows_scored: number;
  dropped: number;
  errors: number;
  last_error: string | null;
  started_by: string | null;
  started_at: ISODateString;
  finished_at: ISODateString | null;
  finished_by: string | null;
  finish_reason: ShadowFinishReason | null;
  stats: ShadowStats;
  verdict: ShadowVerdict;
  rule: ShadowRule;
  required_by_gate: boolean;
  result: {
    stats: ShadowStats;
    verdict: ShadowVerdict;
    rule: ShadowRule;
    promoted?: boolean;
  } | null;
}

export interface ShadowTestCreate {
  version: number;
  sample_rate: number;
  max_requests?: number | null;
  ends_at?: ISODateString | null;
}

export interface ShadowRow {
  prediction_id: string;
  created_at: ISODateString;
  features: Record<string, number>;
  champion_version: number;
  champion_prediction: string;
  champion_probabilities: Record<string, number> | null;
  champion_latency_ms: number;
  shadow_version: number;
  shadow_prediction: string;
  shadow_probabilities: Record<string, number> | null;
  shadow_latency_ms: number;
  agrees: boolean;
  label: string | null;
}
