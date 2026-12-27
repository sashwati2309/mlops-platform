import { Gauge, Settings2 } from "lucide-react";
import { Link, useNavigate } from "react-router";
import { toast } from "sonner";
import { AccuracyCheckChart } from "@/components/charts/accuracy-check-chart";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { useAccuracy, useFeature, useRunAccuracyCheck } from "@/lib/api/hooks";
import type { AccuracyAction, AccuracyStatus, ModelDetail } from "@/lib/api/types";
import { formatNumber, formatPercent } from "@/lib/format";
import { toastError } from "@/lib/notify";

const BADGE: Record<AccuracyStatus["state"], { status: string; label: string }> = {
  ok: { status: "healthy", label: "Accuracy OK" },
  low: { status: "drifting", label: "Accuracy low" },
  unknown: { status: "unknown", label: "Accuracy unknown" },
};

const ACTION_TEXT: Record<AccuracyAction, string> = {
  alert: "alert",
  retrain: "retrain",
  both: "alert and retrain",
};

/** "the stricter of 80.0 % and 5.0 pp below the champion's hold-out accuracy" */
export function describeRule(floor: number | null, drop: number | null): string {
  const parts = [
    floor !== null && `at least ${formatPercent(floor)}`,
    drop !== null && `at most ${(drop * 100).toFixed(1)} pp below the champion's hold-out accuracy`,
  ].filter(Boolean);
  return parts.length ? parts.join(" and ") : "no rule";
}

function stateTooltip(s: AccuracyStatus): string {
  if (s.state === "unknown")
    return s.enabled
      ? `No check had ${s.min_labels} labelled predictions of the champion yet.`
      : "Scheduled accuracy checks are off in this model's policy.";
  const version = s.state_version ? ` of v${s.state_version}` : "";
  return s.state === "low"
    ? `Live accuracy${version} is below its threshold. Policy action: ${ACTION_TEXT[s.action]}.`
    : `Live accuracy${version} is at or above its threshold.`;
}

/** The model's accuracy state as a badge, with what it means on hover. */
export function AccuracyBadge({ status }: { status: AccuracyStatus }) {
  const meta = BADGE[status.state];
  return (
    <Tooltip content={stateTooltip(status)}>
      <button
        type="button"
        className="inline-flex cursor-default rounded-full focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
      >
        <StatusBadge status={meta.status} label={meta.label} />
      </button>
    </Tooltip>
  );
}

/** Header badge for a model page; nothing while the part is off or before data arrives. */
export function ModelAccuracyBadge({ name }: { name: string }) {
  const on = useFeature("accuracy_alerts");
  const accuracy = useAccuracy(name, 1, on === true);
  if (!on || !accuracy.data) return null;
  return <AccuracyBadge status={accuracy.data} />;
}

function Figure({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
        {label}
      </dt>
      <dd className="tabular mt-0.5 text-lg font-semibold">{value}</dd>
      {hint && <dd className="truncate text-xs text-muted-foreground">{hint}</dd>}
    </div>
  );
}

/** Live accuracy against its threshold, on the model's monitoring tab. */
export function AccuracyCard({ model }: { model: ModelDetail }) {
  const navigate = useNavigate();
  const accuracy = useAccuracy(model.name, 14);
  const run = useRunAccuracyCheck(model.name);
  const s = accuracy.data;

  const runNow = async () => {
    try {
      const job = await run.mutateAsync();
      toast.success(`Accuracy check #${job.id} queued`, {
        action: { label: "View job", onClick: () => navigate(`/jobs/${job.id}`) },
      });
    } catch (err) {
      toastError(err, { title: "Couldn't start the accuracy check" });
    }
  };

  const latest = s?.latest;
  return (
    <Card>
      <CardHeader>
        <div className="flex gap-3">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-brand">
            <Gauge className="size-4" aria-hidden />
          </span>
          <div>
            <CardTitle className="flex flex-wrap items-center gap-2">
              Live accuracy · 14 days {s && <AccuracyBadge status={s} />}
            </CardTitle>
            <CardDescription>
              The champion's own labelled predictions of the last{" "}
              {s ? `${s.window_hours} h` : "window"}, checked on the drift schedule.
              {s &&
                ` Rule: ${describeRule(s.floor, s.drop)}; when it falls: ${ACTION_TEXT[s.action]}.`}
            </CardDescription>
          </div>
        </div>
        {!model.archived_at && (
          <div className="flex shrink-0 gap-2">
            <Button variant="ghost" size="xs" asChild>
              <Link to={`/models/${encodeURIComponent(model.name)}/policy`}>
                <Settings2 /> Rule
              </Link>
            </Button>
            <PermissionGate capability="train">
              <Button size="xs" variant="secondary" onClick={runNow} loading={run.isPending}>
                <Gauge /> Check now
              </Button>
            </PermissionGate>
          </div>
        )}
      </CardHeader>
      <CardContent className="space-y-5">
        {accuracy.isError ? (
          <ErrorState error={accuracy.error} onRetry={() => accuracy.refetch()} back={null} />
        ) : !s ? (
          <Skeleton className="h-[260px]" />
        ) : (
          <>
            <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <Figure
                label="Latest"
                value={formatPercent(latest?.accuracy)}
                hint={latest ? undefined : "no check yet"}
              />
              <Figure
                label="Threshold"
                value={formatPercent(s.threshold)}
                hint={
                  s.baseline !== null
                    ? `hold-out ${formatPercent(s.baseline)}${s.champion_version ? ` (v${s.champion_version})` : ""}`
                    : undefined
                }
              />
              <Figure
                label="Labels"
                value={latest ? formatNumber(latest.n_labeled) : "—"}
                hint={`${formatNumber(s.min_labels)} needed`}
              />
              <div className="min-w-0">
                <dt className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                  Checked
                </dt>
                <dd className="mt-1 text-[13px]">
                  {latest ? <TimeAgo value={latest.created_at} /> : "never"}
                </dd>
                {s.state_since && s.state !== "unknown" && (
                  <dd className="text-xs text-muted-foreground">
                    {s.state === "low" ? "low" : "OK"} since <TimeAgo value={s.state_since} />
                  </dd>
                )}
              </div>
            </dl>
            {!s.enabled && (
              <p className="rounded-lg border border-border bg-subtle px-3 py-2 text-[13px] text-muted-foreground">
                Scheduled accuracy checks are off in this model's policy. A check you start still
                runs.
              </p>
            )}
            {s.checks.length ? (
              <AccuracyCheckChart data={s.checks} />
            ) : (
              <EmptyState
                compact
                icon={Gauge}
                title="No accuracy checks yet"
                description="Checks need labelled predictions of the champion: send feedback, then check."
              />
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
