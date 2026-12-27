import {
  differenceInSeconds,
  format,
  formatDistanceToNowStrict,
  isToday,
  isYesterday,
  parseISO,
} from "date-fns";

type DateInput = string | number | Date | null | undefined;

function toDate(value: DateInput): Date | null {
  if (value === null || value === undefined || value === "") return null;
  const d =
    value instanceof Date ? value : typeof value === "number" ? new Date(value) : parseISO(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

const EM_DASH = "—";

export function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/** 1234 -> "1.2K", 2_400_000 -> "2.4M". */
export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(
    value,
  );
}

/** 0.9431 -> "94.3%". Input is a ratio in [0, 1]. */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  return `${(value * 100).toFixed(digits)}%`;
}

/** Signed percentage-point delta between two ratios: +1.2 pp. */
export function formatDeltaPp(delta: number | null | undefined, digits = 1): string {
  if (delta === null || delta === undefined || Number.isNaN(delta)) return EM_DASH;
  const pp = delta * 100;
  const sign = pp > 0 ? "+" : pp < 0 ? "−" : "±";
  return `${sign}${Math.abs(pp).toFixed(digits)} pp`;
}

export function formatSigned(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  const sign = value > 0 ? "+" : value < 0 ? "−" : "±";
  return `${sign}${Math.abs(value).toFixed(digits)}`;
}

/** Milliseconds with sensible precision: 0.42 ms, 4.2 ms, 42 ms, 1.24 s. */
export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  if (value >= 100) return `${Math.round(value)} ms`;
  if (value >= 10) return `${value.toFixed(1)} ms`;
  return `${value.toFixed(2)} ms`;
}

/** A rate per second: 0, "< 0.1", 2.4, 128. */
export function formatRate(value: number): string {
  if (value > 0 && value < 0.1) return "< 0.1";
  return formatNumber(value, value > 0 && value < 10 ? 1 : 0);
}

/** Seconds -> "45s", "3m 12s", "2h 05m", "3d 4h". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return EM_DASH;
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  const d = Math.floor(h / 24);
  return `${d}d ${h % 24}h`;
}

/** "3 minutes ago", "just now", "in 2 hours". */
export function formatRelative(value: DateInput, now: Date = new Date()): string {
  const d = toDate(value);
  if (!d) return EM_DASH;
  const diff = differenceInSeconds(now, d);
  if (Math.abs(diff) < 45) return "just now";
  const rel = formatDistanceToNowStrict(d, { addSuffix: true });
  return rel;
}

export function formatDate(value: DateInput, pattern = "MMM d, yyyy"): string {
  const d = toDate(value);
  return d ? format(d, pattern) : EM_DASH;
}

export function formatDateTime(value: DateInput): string {
  return formatDate(value, "MMM d, yyyy · HH:mm");
}

/**
 * A time window, "Dec 17 18:00 → Dec 18 18:00", collapsing the end date when both ends fall on the
 * same day ("Dec 18 06:00 → 12:00"). Pass `withYear` for headings.
 */
export function formatWindow(start: DateInput, end: DateInput, withYear = false): string {
  const day = withYear ? "MMM d, yyyy" : "MMM d";
  const sameDay = formatDate(start, "yyyy-MM-dd") === formatDate(end, "yyyy-MM-dd");
  return `${formatDate(start, `${day} HH:mm`)} → ${formatDate(end, sameDay ? "HH:mm" : `${day} HH:mm`)}`;
}

export function formatTime(value: DateInput): string {
  return formatDate(value, "HH:mm:ss");
}

/** Day heading for grouped timelines: "Today", "Yesterday", "Monday, Dec 14". */
export function formatDayHeading(value: DateInput): string {
  const d = toDate(value);
  if (!d) return EM_DASH;
  if (isToday(d)) return "Today";
  if (isYesterday(d)) return "Yesterday";
  return format(d, "EEEE, MMM d");
}

/** Metric values: ratios as percentages, losses as decimals. */
export function formatMetric(name: string, value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EM_DASH;
  if (name.includes("loss") || name.includes("error")) return value.toFixed(3);
  if (value >= 0 && value <= 1) return formatPercent(value, 1);
  return formatNumber(value, 3);
}

export function metricLabel(name: string): string {
  const labels: Record<string, string> = {
    accuracy: "Accuracy",
    f1_macro: "F1 (macro)",
    precision_macro: "Precision (macro)",
    recall_macro: "Recall (macro)",
    log_loss: "Log loss",
    roc_auc_ovr: "ROC AUC",
  };
  return labels[name] ?? name.replace(/_/g, " ");
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function toDateSafe(value: DateInput): Date | null {
  return toDate(value);
}

const ALGORITHM_LABELS: Record<string, string> = {
  random_forest: "Random forest",
  gradient_boosting: "Gradient boosting",
  logistic_regression: "Logistic regression",
};

export function humanizeAlgorithm(algorithm: string | null | undefined): string {
  if (!algorithm) return EM_DASH;
  return ALGORITHM_LABELS[algorithm] ?? algorithm.replace(/_/g, " ");
}

const JOB_TYPE_LABELS: Record<string, string> = {
  train: "Train",
  drift_check: "Drift check",
  retrain_pipeline: "Retrain pipeline",
  simulate_traffic: "Simulate traffic",
  seed_demo: "Seed demo",
  batch_predict: "Batch predictions",
  accuracy_check: "Accuracy check",
  tune: "Try all algorithms",
  demo_story: "Demo story (simulated)",
};

export function humanizeJobType(type: string): string {
  return JOB_TYPE_LABELS[type] ?? type.replace(/_/g, " ");
}

export function humanizeTrigger(trigger: string | null | undefined): string {
  if (!trigger) return EM_DASH;
  return (
    {
      manual: "Manual",
      schedule: "Scheduled",
      drift: "Drift",
      accuracy: "Accuracy",
      api: "API",
      seed: "Seed",
    }[trigger] ?? trigger
  );
}
