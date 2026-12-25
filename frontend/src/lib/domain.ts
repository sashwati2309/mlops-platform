import type { CategoricalStats, DriftStats, Policy } from "@/lib/api/types";
/** Static domain metadata shared by forms (create model, launch job). */

export const BUILTIN_DATASETS = [
  { value: "iris", label: "Iris flowers", detail: "150 rows · 4 features · 3 classes" },
  {
    value: "breast_cancer",
    label: "Breast cancer (Wisconsin)",
    detail: "569 rows · 30 features · 2 classes",
  },
  { value: "wine", label: "Wine cultivars", detail: "178 rows · 13 features · 3 classes" },
] as const;

export const ALGORITHMS = [
  { value: "random_forest", label: "Random forest" },
  { value: "gradient_boosting", label: "Gradient boosting" },
  { value: "logistic_regression", label: "Logistic regression" },
] as const;

/** "Fraud Scoring!" → "fraud-scoring" (valid model name). */
export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
}

/** Numeric drift statistics (vs. the class proportions sent for categorical distributions). */
export function isNumericStats(s: DriftStats | CategoricalStats): s is DriftStats {
  return typeof (s as DriftStats).mean === "number" && typeof (s as DriftStats).p50 === "number";
}

/** 60 → "1h", 90 → "1h 30m", 15 → "15 min", 1440 → "1 day", 2880 → "2 days". */
export function formatInterval(minutes: number): string {
  if (!Number.isFinite(minutes) || minutes <= 0) return "—";
  if (minutes < 60) return `${Math.round(minutes)} min`;
  if (minutes % 1440 === 0) {
    const days = minutes / 1440;
    return `${days} ${days === 1 ? "day" : "days"}`;
  }
  const h = Math.floor(minutes / 60);
  const m = Math.round(minutes % 60);
  return m ? `${h}h ${m}m` : `${h}h`;
}

type SchedulePolicy = Pick<Policy, "enabled" | "drift_check_interval_minutes">;

/**
 * When scheduled drift checks run, from the automation policies: "every 6h" when they agree,
 * "every 1h–6h" when they differ, "paused" when no policy is enabled, null without policies.
 * Checks are per model, so fleet views summarise and never assume a fixed interval.
 */
export function checkSchedule(policies: SchedulePolicy[]): string | null {
  const minutes = policies.filter((p) => p.enabled).map((p) => p.drift_check_interval_minutes);
  if (!minutes.length) return policies.length ? "paused" : null;
  const lo = Math.min(...minutes);
  const hi = Math.max(...minutes);
  return lo === hi
    ? `every ${formatInterval(lo)}`
    : `every ${formatInterval(lo)}–${formatInterval(hi)}`;
}

export type AutopilotState = "on" | "partial" | "off";

/**
 * Fleet autopilot status from the policies. A model is fully on autopilot when scheduled checks
 * are enabled and it both retrains on drift and promotes passing candidates automatically.
 */
export function autopilotStatus(
  policies: Pick<Policy, "enabled" | "auto_retrain" | "auto_promote">[],
): { state: AutopilotState; label: string; detail: string } {
  const total = policies.length;
  const retrain = policies.filter((p) => p.enabled && p.auto_retrain).length;
  const full = policies.filter((p) => p.enabled && p.auto_retrain && p.auto_promote).length;
  const of = (n: number) => `${n} of ${total} ${total === 1 ? "model" : "models"}`;
  if (total > 0 && full === total)
    return {
      state: "on",
      label: "Autopilot on",
      detail: `Every model retrains on drift and promotes candidates that pass the gate.`,
    };
  if (retrain === 0)
    return {
      state: "off",
      label: "Autopilot off",
      detail: "No model retrains automatically. Turn on auto-retrain in a model's policy.",
    };
  return {
    state: "partial",
    label: `Autopilot · ${of(retrain)}`,
    detail: `${of(retrain)} retrain on drift; ${full} of them also promote automatically.`,
  };
}

/**
 * A version's `reason` for display: the API prefixes reasons of automatic promotions with
 * "auto: " (the gate's message follows); people see the message alone.
 */
export function displayReason(reason: string | null | undefined): string | null {
  return reason ? reason.replace(/^auto:\s*/, "") : null;
}
