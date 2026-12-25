import { useQueryClient } from "@tanstack/react-query";
import {
  ArrowRight,
  Ban,
  CheckCircle2,
  Copy,
  CornerDownLeft,
  ShieldX,
  TerminalSquare,
  XCircle,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import { formatActor } from "@/components/common/event-item";
import { MetricDelta } from "@/components/common/metric-delta";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { JobStatusCell } from "@/components/jobs/job-status";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CopyButton } from "@/components/ui/code-block";
import { PageHeader } from "@/components/ui/page-header";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { toastError } from "@/lib/notify";
import { invalidateAfterJob, isJobActive, useCancelJob, useJob } from "@/lib/api/hooks";
import type { Job, PromotionDecision } from "@/lib/api/types";
import {
  formatDateTime,
  formatDuration,
  formatMetric,
  formatPercent,
  humanizeJobType,
  humanizeTrigger,
  metricLabel,
} from "@/lib/format";
import { cn, copyToClipboard } from "@/lib/utils";

const DECISION_COPY: Record<
  PromotionDecision["reason"],
  { title: string; tone: "success" | "warning" | "danger" | "info" }
> = {
  no_champion: { title: "First version — promoted", tone: "success" },
  beats_champion: { title: "Beat the champion", tone: "success" },
  did_not_beat_champion: { title: "Did not beat the champion", tone: "warning" },
  below_floor: { title: "Below the metric floor", tone: "danger" },
  metric_missing: { title: "Promotion metric missing", tone: "danger" },
};

function DecisionCard({ job }: { job: Job }) {
  const r = job.result;
  const d = r?.decision;
  if (!r || !d) return null;
  const copy = DECISION_COPY[d.reason] ?? { title: d.reason, tone: "info" as const };
  const Icon = d.promote ? CheckCircle2 : copy.tone === "danger" ? XCircle : ShieldX;
  return (
    <Card>
      <CardHeader>
        <div className="flex gap-3">
          <span
            className={cn(
              "flex size-9 shrink-0 items-center justify-center rounded-lg",
              d.promote
                ? "bg-success-soft text-success"
                : copy.tone === "danger"
                  ? "bg-danger-soft text-danger"
                  : "bg-warning-soft text-warning",
            )}
          >
            <Icon className="size-4" aria-hidden />
          </span>
          <div>
            <CardTitle>Promotion gate · {copy.title}</CardTitle>
            <CardDescription>{d.message}</CardDescription>
          </div>
        </div>
        {r.version !== undefined && (
          <Button variant="secondary" size="xs" asChild>
            <Link to={`/models/${job.model_name}/versions/${r.version}`}>
              View v{r.version} <ArrowRight />
            </Link>
          </Button>
        )}
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-border bg-border sm:grid-cols-4">
          {[
            ["Candidate", formatMetric(d.metric, d.candidate_value)],
            [
              "Champion",
              d.champion_value === null ? "—" : formatMetric(d.metric, d.champion_value),
            ],
            ["Change", null],
            ["Outcome", r.promoted ? "Promoted" : d.promote ? "Awaiting review" : "Rejected"],
          ].map(([k, v]) => (
            <div key={k} className="bg-card p-3">
              <p className="text-[11px] text-muted-foreground">
                {k === "Candidate" || k === "Champion" ? `${k} · ${metricLabel(d.metric)}` : k}
              </p>
              <p className="tabular mt-1 text-sm font-semibold">
                {k === "Change" ? (
                  <MetricDelta metric={d.metric} delta={d.delta} className="text-sm" />
                ) : (
                  v
                )}
              </p>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

function ResultSummary({ job }: { job: Job }) {
  const r = job.result;
  if (!r) return null;
  const items: [string, React.ReactNode][] = [];
  if (r.report_id !== undefined)
    items.push([
      "Drift report",
      <Link
        key="r"
        to={`/monitoring/reports/${r.report_id}`}
        className="text-brand hover:underline"
      >
        #{r.report_id}
      </Link>,
    ]);
  if (r.dataset_drift !== undefined)
    items.push([
      "Dataset drift",
      r.dataset_drift ? <Badge variant="danger">Yes</Badge> : <Badge variant="success">No</Badge>,
    ]);
  if (r.drift_share !== undefined) items.push(["Drift share", formatPercent(r.drift_share, 0)]);
  if (r.retrain_job_id)
    items.push([
      "Retrain job",
      <Link key="j" to={`/jobs/${r.retrain_job_id}`} className="text-brand hover:underline">
        #{r.retrain_job_id}
      </Link>,
    ]);
  if (r.n !== undefined) items.push(["Requests sent", r.n.toLocaleString()]);
  if (r.labeled !== undefined) items.push(["Labelled", r.labeled.toLocaleString()]);
  if (r.skipped) items.push(["Outcome", "Skipped"]);
  if (!items.length) return null;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Result</CardTitle>
      </CardHeader>
      <CardContent>
        <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          {items.map(([k, v]) => (
            <div key={k}>
              <dt className="text-xs text-muted-foreground">{k}</dt>
              <dd className="mt-1 text-[13px] font-medium">{v}</dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  );
}

function logLineClass(line: string): string {
  if (/\bERROR\b|Traceback|Error:/.test(line)) return "text-red-400";
  if (/\bWARN\b/.test(line)) return "text-amber-300";
  if (/promotion gate|auto_promote|dataset drift: true/.test(line)) return "text-violet-300";
  return "text-zinc-300";
}

/** Flattens nested params (`hyperparams.max_depth`) into one readable key/value list. */
function flattenParams(obj: Record<string, unknown>, prefix = ""): [string, string][] {
  return Object.entries(obj).flatMap(([k, v]) =>
    v !== null && typeof v === "object" && !Array.isArray(v)
      ? flattenParams(v as Record<string, unknown>, `${prefix}${k}.`)
      : [[`${prefix}${k}`, Array.isArray(v) ? v.join(", ") : String(v)] as [string, string]],
  );
}

function ParamList({ params }: { params: Record<string, unknown> }) {
  const rows = flattenParams(params);
  if (!rows.length)
    return <p className="px-5 pb-5 text-[13px] text-muted-foreground">Defaults only.</p>;
  return (
    <dl className="divide-y divide-border border-t border-border font-mono text-xs">
      {rows.map(([k, v]) => (
        <div key={k} className="flex items-baseline justify-between gap-4 px-5 py-2.5">
          <dt className="min-w-0 truncate text-muted-foreground" title={k}>
            {k}
          </dt>
          <dd className="min-w-0 truncate text-right" title={v}>
            {v || "—"}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** Live elapsed time for a running job ("1m 12s"), ticking every second. */
function Elapsed({ since }: { since: string | null }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  if (!since) return <span className="text-muted-foreground">Waiting to start</span>;
  const s = Math.max(0, (now - Date.parse(since)) / 1000);
  return <span className="tabular">{formatDuration(s)} so far</span>;
}

function LogViewer({ job }: { job: Job }) {
  const ref = useRef<HTMLDivElement>(null);
  const [follow, setFollow] = useState(true);
  const lines = (job.logs ?? "").split("\n").filter(Boolean);
  const active = isJobActive(job);

  useEffect(() => {
    if (follow && ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [lines.length, follow]);

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center gap-3 border-b border-border px-5 py-3">
        <TerminalSquare className="size-4 text-muted-foreground" aria-hidden />
        <h2 className="text-sm font-semibold">Logs</h2>
        {active && (
          <Badge variant="info" dot pulse>
            Streaming
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-3">
          <label
            htmlFor="follow-logs"
            className="flex items-center gap-2 text-xs text-muted-foreground"
          >
            Follow
          </label>
          <Switch id="follow-logs" checked={follow} onCheckedChange={setFollow} />
          <Button
            variant="ghost"
            size="icon-xs"
            aria-label="Copy logs"
            onClick={async () => {
              if (await copyToClipboard(job.logs ?? "")) toast.success("Logs copied");
            }}
          >
            <Copy />
          </Button>
        </div>
      </div>
      <div
        ref={ref}
        role="log"
        aria-live={active ? "polite" : "off"}
        aria-label={`Logs for job ${job.id}`}
        // Scrollable log output must be reachable by keyboard (WCAG 2.1.1 / axe scrollable-region-focusable).
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        tabIndex={0}
        onWheel={() => {
          const el = ref.current;
          if (el && el.scrollTop + el.clientHeight < el.scrollHeight - 24) setFollow(false);
        }}
        className="max-h-[480px] min-h-[260px] overflow-auto bg-zinc-950 px-5 py-4 font-mono text-[12px] leading-[1.7] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset dark:bg-black/50"
      >
        {lines.length === 0 ? (
          <p className="text-zinc-500">
            {job.status === "queued"
              ? "Waiting for a worker to pick up this job…"
              : "No log output."}
          </p>
        ) : (
          lines.map((line, i) => {
            const m = /^(\[[\d:.]+\])\s?(.*)$/.exec(line);
            return (
              <div key={i} className="flex gap-3 whitespace-pre">
                <span className="text-zinc-600 select-none">{String(i + 1).padStart(3, " ")}</span>
                {m ? (
                  <>
                    <span className="text-zinc-500">{m[1]}</span>
                    <span className={logLineClass(m[2]!)}>{m[2]}</span>
                  </>
                ) : (
                  <span className={logLineClass(line)}>{line}</span>
                )}
              </div>
            );
          })
        )}
        {active && (
          <div className="mt-1 flex items-center gap-2 text-zinc-500">
            <CornerDownLeft className="size-3" aria-hidden />
            <span className="inline-block h-3.5 w-1.5 animate-pulse bg-zinc-400" aria-hidden />
          </div>
        )}
      </div>
    </Card>
  );
}

export default function JobDetailPage() {
  const { id = "" } = useParams();
  const jobId = Number(id);
  const job = useJob(Number.isFinite(jobId) ? jobId : undefined);
  const cancel = useCancelJob();
  const qc = useQueryClient();
  const prevStatus = useRef<string | undefined>(undefined);

  // When a job we watched finishes, refresh everything it may have changed and tell the user.
  useEffect(() => {
    const j = job.data;
    if (!j) return;
    if (
      prevStatus.current &&
      isJobActive({ status: prevStatus.current as Job["status"] }) &&
      !isJobActive(j)
    ) {
      invalidateAfterJob(qc, j);
      if (j.status === "succeeded")
        toast.success(`Job #${j.id} succeeded`, {
          description: `${humanizeJobType(j.type)} · ${j.model_name}`,
        });
      else if (j.status === "failed")
        toast.error(`Job #${j.id} failed`, { description: j.error ?? undefined });
    }
    prevStatus.current = j.status;
  }, [job.data, qc]);

  if (job.isError) return <ErrorState error={job.error} onRetry={() => job.refetch()} />;
  if (job.isPending)
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-24 rounded-xl" />
        <Skeleton className="h-80 rounded-xl" />
      </div>
    );
  const j = job.data;
  const active = isJobActive(j);

  return (
    <>
      <PageHeader
        eyebrow={
          <Link to={`/models/${j.model_name}`} className="font-mono hover:text-foreground">
            {j.model_name}
          </Link>
        }
        title={
          <span className="flex flex-wrap items-center gap-3">
            {humanizeJobType(j.type)}{" "}
            <span className="font-mono text-muted-foreground">#{j.id}</span>
          </span>
        }
        actions={
          active ? (
            <PermissionGate capability="jobs">
              <Button
                variant="danger-ghost"
                size="sm"
                disabled={!!j.cancel_requested}
                loading={cancel.isPending}
                onClick={async () => {
                  try {
                    const res = await cancel.mutateAsync(j.id);
                    toast.success(
                      res.status === "cancelled"
                        ? `Job #${j.id} cancelled`
                        : "Cancellation requested",
                      {
                        description:
                          res.status === "cancelled"
                            ? undefined
                            : "The worker stops the job at the next safe point.",
                      },
                    );
                  } catch (err) {
                    toastError(err, { title: "Couldn't cancel the job" });
                  }
                }}
              >
                <Ban /> {j.cancel_requested ? "Cancelling…" : "Cancel job"}
              </Button>
            </PermissionGate>
          ) : undefined
        }
      >
        <div className="pt-1">
          <JobStatusCell job={j} showProgress={false} />
        </div>
      </PageHeader>

      {active && (
        <Card className="mb-4 p-4">
          <div className="mb-2 flex items-center justify-between text-[13px]">
            <span className="font-medium">
              {j.status === "queued" ? "Queued — waiting for the worker" : "Running"}
            </span>
            <span className="tabular text-muted-foreground">{Math.round(j.progress * 100)}%</span>
          </div>
          <Progress value={j.progress * 100} label="Job progress" indicatorClassName="bg-info" />
        </Card>
      )}

      <Card className="mb-4">
        <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-xl bg-border sm:grid-cols-3 lg:grid-cols-6">
          {[
            ["Trigger", humanizeTrigger(j.trigger)],
            ["Created by", formatActor(j.created_by)],
            ["Created", <TimeAgo key="c" value={j.created_at} />],
            ["Started", j.started_at ? formatDateTime(j.started_at) : "—"],
            ["Finished", j.finished_at ? formatDateTime(j.finished_at) : "—"],
            [
              "Duration",
              active ? <Elapsed key="d" since={j.started_at} /> : formatDuration(j.duration_s),
            ],
          ].map(([k, v]) => (
            <div key={String(k)} className="bg-card p-4">
              <dt className="text-xs text-muted-foreground">{k}</dt>
              <dd className="mt-1 text-[13px] font-medium">{v}</dd>
            </div>
          ))}
        </dl>
      </Card>

      {j.error && (
        <Card className="mb-4 border-danger/40 bg-danger-soft/40 p-4" role="alert">
          <p className="flex items-center gap-2 text-[13px] font-semibold text-danger">
            <XCircle className="size-4" aria-hidden /> Job failed
          </p>
          <p className="mt-1 font-mono text-xs">{j.error}</p>
        </Card>
      )}

      <div className="space-y-4">
        <DecisionCard job={j} />
        <ResultSummary job={j} />
        <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
          <LogViewer job={j} />
          <Card className="h-fit overflow-hidden">
            <CardHeader>
              <div>
                <CardTitle>Parameters</CardTitle>
                <CardDescription>As submitted to POST /jobs</CardDescription>
              </div>
              <CopyButton
                value={JSON.stringify(j.params, null, 2)}
                label="Copy parameters as JSON"
              />
            </CardHeader>
            <ParamList params={j.params as Record<string, unknown>} />
          </Card>
        </div>
      </div>
    </>
  );
}
