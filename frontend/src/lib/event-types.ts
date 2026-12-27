/**
 * Every kind of event the API records in the activity log, mirroring `EVENT_TYPES` in
 * `backend/src/driftwise/services/events.py` (a test keeps the two lists equal).
 */
export const EVENT_TYPES = [
  "model.created",
  "model.trained",
  "model.promoted",
  "model.rejected",
  "model.rolled_back",
  "model.archived",
  "model.restored",
  "model.card_updated",
  "drift.detected",
  "drift.cleared",
  "accuracy.dropped",
  "accuracy.recovered",
  "retrain.triggered",
  "job.failed",
  "dataset.uploaded",
  "dataset.deleted",
  "data_checks.failed",
  "reference.changed",
  "policy.updated",
  "api_key.created",
  "api_key.revoked",
  "user.created",
  "user.password_changed",
  "alert_channel.created",
  "alert_channel.updated",
  "alert_channel.deleted",
  "feature.changed",
  "ai.settings_changed",
  "ai.disconnected",
  "demo.started",
  "shadow.started",
  "shadow.stopped",
  "shadow.completed",
] as const;

export type EventType = (typeof EVENT_TYPES)[number];

/**
 * The groups an alert channel can be narrowed to (Settings → Alerts → "Only about"). Each value is
 * a type prefix ending in a dot, which the API matches against the start of an event's type.
 * Every event type belongs to exactly one group (a test checks this), so a new type needs a group
 * here, or a new entry when it starts a new prefix. Ordered by how often people want to hear about
 * them: monitoring first, then lifecycle, then administration.
 */
export const ALERT_EVENT_GROUPS: readonly { value: string; label: string }[] = [
  { value: "drift.", label: "Drift" },
  { value: "accuracy.", label: "Live accuracy" },
  { value: "data_checks.", label: "Data checks" },
  { value: "job.", label: "Job failures" },
  { value: "shadow.", label: "Shadow tests" },
  { value: "model.", label: "Models & versions" },
  { value: "retrain.", label: "Retraining" },
  { value: "dataset.", label: "Datasets" },
  { value: "reference.", label: "Reference data" },
  { value: "policy.", label: "Policies" },
  { value: "ai.", label: "AI connection" },
  { value: "feature.", label: "Optional features" },
  { value: "demo.", label: "Demo data" },
  { value: "user.", label: "Users" },
  { value: "api_key.", label: "API keys" },
  { value: "alert_channel.", label: "Alert channels" },
];

/** Whether `value` names a known event type or a group (prefix) that matches one. */
export function isKnownEventFilter(value: string): boolean {
  return (
    (EVENT_TYPES as readonly string[]).includes(value) ||
    (value.endsWith(".") && EVENT_TYPES.some((t) => t.startsWith(value)))
  );
}
