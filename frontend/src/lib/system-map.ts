/** What each box of the system map says, derived from the API's answers (pure, so it is tested). */
import type { Dataset, Event, JobType, Live, ModelSummary, Policy } from "@/lib/api/types";
import { formatMs, formatNumber, formatPercent, formatRate } from "@/lib/format";
import { pluralize } from "@/lib/utils";

export type Tone = "neutral" | "success" | "warning" | "danger" | "info";
export type StageKey = "data" | "training" | "gate" | "serving" | "monitoring" | "retraining";

export interface Stage {
  key: StageKey;
  label: string;
  status: { label: string; tone: Tone };
  /** The key number and what it counts. */
  value: string;
  unit: string;
  detail: string;
  /** Shown as a relative time after `detail`. */
  when?: string | null;
  /** 0–1 while a job of this stage runs. */
  progress?: number;
  to: string;
  /** Something is moving from this box to the next one right now. */
  flowing: boolean;
}

export interface MapInput {
  live: Live;
  /** The models in view: the whole fleet, or one. */
  models: ModelSummary[];
  /** Set when the map shows one model. */
  model?: string;
  datasets?: Dataset[];
  policies?: Policy[];
  /** Newest first. */
  events?: Event[];
}

/** Steps without a job (a promotion, a trained version) count as moving for this long. */
const JUST_NOW_MS = 60_000;

export function buildStages({
  live,
  models,
  model,
  datasets,
  policies,
  events,
}: MapInput): Stage[] {
  const known = [...live.events, ...(events ?? [])];
  const last = (...types: string[]) => known.find((e) => types.includes(e.type));
  const justNow = (...types: string[]) => {
    const event = last(...types);
    return !!event && Date.parse(live.ts) - Date.parse(event.created_at) < JUST_NOW_MS;
  };
  const running = (...types: JobType[]) =>
    live.jobs.find((j) => j.status === "running" && types.includes(j.type));
  const queued = (...types: JobType[]) =>
    live.jobs.some((j) => j.status === "queued" && types.includes(j.type));

  const only = model ? models[0] : undefined;
  const page = (tab = "") => (model ? `/models/${encodeURIComponent(model)}${tab}` : undefined);
  const training = running("train", "retrain_pipeline", "tune");
  const retraining = running("retrain_pipeline");
  const checking = running("drift_check", "accuracy_check", "retrain_pipeline", "demo_story");
  const { labels, traffic } = live;

  const reference = datasets?.find((d) => d.kind === "reference");
  const checked = `${formatNumber(labels.count)}${labels.count >= labels.limit ? "+" : ""}`;
  const data: Stage = {
    key: "data",
    label: "Data",
    status: labels.count
      ? { label: "Collecting", tone: "success" }
      : datasets?.length === 0
        ? { label: "No data", tone: "warning" }
        : { label: "Ready", tone: "neutral" },
    ...(only
      ? { value: formatNumber(reference?.n_rows), unit: "reference rows" }
      : {
          value: formatNumber(datasets?.length),
          unit: datasets?.length === 1 ? "dataset" : "datasets",
        }),
    detail: `${checked} answers checked in ${labels.window_hours} h`,
    to: "/datasets",
    flowing: !!training,
  };

  const versions = models.reduce((n, m) => n + m.n_versions, 0);
  const trained = last("model.trained");
  const train: Stage = {
    key: "training",
    label: "Training",
    status: training
      ? { label: "Running", tone: "info" }
      : queued("train", "retrain_pipeline", "tune")
        ? { label: "Queued", tone: "info" }
        : { label: "Idle", tone: "neutral" },
    ...(only
      ? {
          value: only.latest_version ? `v${only.latest_version}` : "—",
          unit: only.latest_version ? "newest version" : "no version yet",
        }
      : { value: formatNumber(versions), unit: versions === 1 ? "version" : "versions" }),
    detail: training
      ? `${only ? "In progress" : training.model_name} · ${formatPercent(training.progress, 0)}`
      : trained
        ? "Last trained"
        : "No recent training",
    when: training ? null : trained?.created_at,
    progress: training?.progress,
    to: training ? `/jobs/${training.id}` : (page("/versions") ?? "/jobs"),
    flowing: justNow("model.trained"),
  };

  const waiting = models.filter((m) => m.challenger);
  const decision = last("model.promoted", "model.rejected", "model.rolled_back");
  const DECISIONS: Record<string, string> = {
    "model.promoted": "Last promoted",
    "model.rejected": "Last rejected",
    "model.rolled_back": "Last rolled back",
  };
  const gate: Stage = {
    key: "gate",
    label: "Approval gate",
    status: waiting.length
      ? { label: "Needs a decision", tone: "warning" }
      : { label: "Clear", tone: "success" },
    value: formatNumber(waiting.length),
    unit: waiting.length === 1 ? "version waiting" : "versions waiting",
    detail: decision ? DECISIONS[decision.type]! : "No recent decision",
    when: decision?.created_at,
    to:
      page("/versions") ??
      (waiting.length === 1
        ? `/models/${encodeURIComponent(waiting[0]!.name)}/versions`
        : "/models"),
    flowing: justNow("model.promoted", "model.rolled_back"),
  };

  const champions = models.filter((m) => m.champion).length;
  const serving: Stage = {
    key: "serving",
    label: "Serving",
    status: !champions
      ? { label: "No champion", tone: "warning" }
      : traffic.per_second > 0
        ? { label: "Live", tone: "success" }
        : { label: "Quiet", tone: "neutral" },
    value: formatRate(traffic.per_second),
    unit: "predictions / s",
    detail: [
      only
        ? only.champion && `Champion v${only.champion.version}`
        : `${champions} of ${pluralize(models.length, "model")}`,
      traffic.p95_latency_ms !== null && `p95 ${formatMs(traffic.p95_latency_ms)}`,
    ]
      .filter(Boolean)
      .join(" · "),
    to: page("/predictions") ?? "/models",
    flowing: traffic.per_second > 0,
  };

  const drifting = models.filter((m) => m.drift_status === "drifting").length;
  const warned = models.filter((m) => m.drift_status === "warning").length;
  const unchecked = models.every((m) => m.drift_status === "unknown");
  const lastCheck = models
    .map((m) => m.last_drift_check_at)
    .filter((t) => t !== null)
    .sort()
    .at(-1);
  const monitoring: Stage = {
    key: "monitoring",
    label: "Monitoring",
    status: checking
      ? { label: "Checking", tone: "info" }
      : drifting
        ? { label: "Drifting", tone: "danger" }
        : warned
          ? { label: "Warning", tone: "warning" }
          : unchecked
            ? { label: "No check yet", tone: "neutral" }
            : { label: "Healthy", tone: "success" },
    ...(only
      ? { value: formatPercent(only.drift_share, 0), unit: "of the inputs drifted" }
      : {
          value: formatNumber(drifting),
          unit: `of ${pluralize(models.length, "model")} drifting`,
        }),
    detail: lastCheck ? "Last check" : "Checks run on a schedule",
    when: lastCheck,
    to: page("/monitoring") ?? "/monitoring",
    flowing: !!retraining || queued("retrain_pipeline") || justNow("retrain.triggered"),
  };

  const automatic = policies?.filter((p) => p.enabled && p.auto_retrain).length;
  const retrained = last("retrain.triggered");
  const retrain: Stage = {
    key: "retraining",
    label: "Retraining",
    status: retraining
      ? { label: "Running", tone: "info" }
      : queued("retrain_pipeline")
        ? { label: "Queued", tone: "info" }
        : automatic
          ? { label: "Armed", tone: "success" }
          : { label: automatic === 0 ? "Off" : "—", tone: "neutral" },
    ...(only
      ? {
          value: automatic === undefined ? "—" : automatic ? "Auto" : "Manual",
          unit: automatic ? "retrains when data drifts" : "",
        }
      : {
          value: formatNumber(automatic),
          unit: `of ${pluralize(models.length, "model")} on auto`,
        }),
    detail: retrained ? "Last started" : "Not needed recently",
    when: retrained?.created_at,
    progress: retraining?.progress,
    to: retraining ? `/jobs/${retraining.id}` : (page("/policy") ?? "/jobs"),
    flowing: !!retraining,
  };

  return [data, train, gate, serving, monitoring, retrain];
}

const DOING: Record<JobType, string> = {
  train: "Training",
  retrain_pipeline: "Retraining",
  drift_check: "Checking for drift:",
  simulate_traffic: "Sending test traffic to",
  seed_demo: "Creating the demo",
  batch_predict: "Scoring a file with",
  accuracy_check: "Checking live accuracy:",
  tune: "Trying every algorithm for",
  demo_story: "Simulated drift (made-up traffic) for",
};

/** The one sentence in the middle of the map: the most important thing that happens now. */
export function headline(
  { live, models }: Pick<MapInput, "live" | "models">,
  down: string[] = [],
): { text: string; tone: Tone } {
  if (down.length) return { text: `Not answering: ${down.join(", ")}`, tone: "danger" };
  const title = (name: string | null) =>
    models.find((m) => m.name === name)?.display_name ?? name ?? "";
  const job = live.jobs.find((j) => j.status === "running");
  if (job) return { text: `${DOING[job.type]} ${title(job.model_name)}`.trim(), tone: "info" };
  const drifting = models.filter((m) => m.drift_status === "drifting");
  if (drifting.length)
    return {
      text:
        drifting.length === 1
          ? `${drifting[0]!.display_name} is drifting`
          : `${drifting.length} models are drifting`,
      tone: "danger",
    };
  const waiting = models.filter((m) => m.challenger);
  if (waiting.length)
    return {
      text:
        waiting.length === 1
          ? `${waiting[0]!.display_name} waits for approval`
          : `${waiting.length} models wait for approval`,
      tone: "warning",
    };
  return live.traffic.per_second > 0
    ? { text: "Serving, nothing needs you", tone: "success" }
    : { text: "All quiet", tone: "neutral" };
}
