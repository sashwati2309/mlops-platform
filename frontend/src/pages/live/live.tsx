import {
  Activity,
  ArrowRight,
  CircleCheck,
  CircleDashed,
  CircleX,
  Target,
  Timer,
  Workflow,
} from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { LiveCharts } from "@/components/charts/live-charts";
import { EventItem } from "@/components/common/event-item";
import { ErrorState } from "@/components/common/states";
import { JobStatusCell } from "@/components/jobs/job-status";
import { LiveControls, useModelParam } from "@/components/live/live-controls";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { StatCard } from "@/components/ui/stat-card";
import { useLive } from "@/lib/api/hooks";
import type { Live, LivePrediction } from "@/lib/api/types";
import {
  formatMs,
  formatNumber,
  formatPercent,
  formatRate,
  formatTime,
  humanizeJobType,
} from "@/lib/format";

function labelsFootnote({ count, limit, window_hours }: Live["labels"]) {
  if (!count) return `No answer was checked in the last ${window_hours} h`;
  return count >= limit
    ? `Of the last ${formatNumber(count)} answers checked against the truth`
    : `Of ${formatNumber(count)} checked against the truth in ${window_hours} h`;
}

function Tiles({ live }: { live: Live | undefined }) {
  const loading = !live;
  const running = live?.jobs.filter((j) => j.status === "running").length ?? 0;
  const waiting = (live?.jobs.length ?? 0) - running;
  return (
    <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
      <StatCard
        loading={loading}
        label="Predictions per second"
        icon={Activity}
        value={live && formatRate(live.traffic.per_second)}
        footnote={live && `${formatNumber(live.traffic.count)} in the last 5 minutes`}
      />
      <StatCard
        loading={loading}
        label="Median latency"
        icon={Timer}
        value={live && formatMs(live.traffic.p50_latency_ms)}
        footnote={
          live &&
          (live.traffic.p95_latency_ms === null
            ? "No predictions in the last 5 minutes"
            : `p95 ${formatMs(live.traffic.p95_latency_ms)} · last 5 minutes`)
        }
      />
      <StatCard
        loading={loading}
        label="Right answers"
        icon={Target}
        value={live && formatPercent(live.labels.share)}
        footnote={live && labelsFootnote(live.labels)}
      />
      <StatCard
        loading={loading}
        label="Jobs running"
        icon={Workflow}
        value={running}
        footnote={waiting ? `${waiting} waiting` : "Nothing is waiting"}
      />
    </div>
  );
}

const VERDICT = {
  right: { icon: CircleCheck, label: "Right", className: "text-success" },
  wrong: { icon: CircleX, label: "Wrong", className: "text-danger" },
  open: { icon: CircleDashed, label: "Not checked", className: "text-muted-foreground" },
} as const;

function FeedRow({ p, showModel }: { p: LivePrediction; showModel: boolean }) {
  const verdict = VERDICT[p.correct === null ? "open" : p.correct ? "right" : "wrong"];
  return (
    <li className="flex animate-fade-in items-center gap-3 px-5 py-2.5 text-[13px]">
      <span title={verdict.label} className={verdict.className}>
        <verdict.icon className="size-4" aria-hidden />
        <span className="sr-only">{verdict.label}:</span>
      </span>
      <div className="min-w-0 flex-1 sm:flex sm:items-baseline sm:gap-3">
        <p className="truncate sm:w-52 sm:shrink-0">
          <span className="font-medium">{p.prediction}</span>
          {p.confidence !== null && (
            <span className="tabular ml-2 text-xs text-muted-foreground">
              {formatPercent(p.confidence, 0)} sure
            </span>
          )}
        </p>
        <p className="truncate text-xs text-muted-foreground">
          {showModel ? (
            <Link
              to={`/models/${encodeURIComponent(p.model_name)}/predictions`}
              className="font-mono text-[11px] hover:text-brand hover:underline"
            >
              {p.model_name}
            </Link>
          ) : (
            "Version"
          )}{" "}
          v{p.model_version}
          {p.source === "simulator" && " · simulated"}
        </p>
      </div>
      <p className="tabular shrink-0 text-right text-xs text-muted-foreground sm:flex sm:gap-4">
        <span className="block sm:w-16">{formatMs(p.latency_ms)}</span>
        <time dateTime={p.created_at} className="block">
          {formatTime(p.created_at)}
        </time>
      </p>
    </li>
  );
}

function Feed({ live, model }: { live: Live | undefined; model: string | undefined }) {
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Newest predictions</CardTitle>
          <CardDescription>
            A tick or a cross appears once the true answer has been sent
          </CardDescription>
        </div>
      </CardHeader>
      {!live ? (
        <CardContent className="space-y-3">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-6 w-full" />
          ))}
        </CardContent>
      ) : live.predictions.length ? (
        <ol
          aria-label="Newest predictions"
          className="divide-y divide-border border-t border-border"
        >
          {live.predictions.map((p) => (
            <FeedRow key={p.id} p={p} showModel={!model} />
          ))}
        </ol>
      ) : (
        <EmptyState
          compact
          icon={Target}
          title="No predictions yet"
          description="They appear here as soon as a model is asked for one."
        />
      )}
    </Card>
  );
}

function Jobs({ jobs }: { jobs: Live["jobs"] | undefined }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Jobs in progress</CardTitle>
        <Button variant="ghost" size="xs" className="-my-1.5" asChild>
          <Link to="/jobs">
            All jobs <ArrowRight />
          </Link>
        </Button>
      </CardHeader>
      <CardContent>
        {!jobs ? (
          <Skeleton className="h-10 w-full" />
        ) : jobs.length ? (
          <ul className="space-y-4">
            {jobs.map((j) => (
              <li key={j.id}>
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <Link
                      to={`/jobs/${j.id}`}
                      className="text-[13px] font-medium hover:text-brand hover:underline"
                    >
                      {humanizeJobType(j.type)}
                    </Link>
                    <p className="truncate font-mono text-[11px] text-muted-foreground">
                      {j.model_name}
                    </p>
                  </div>
                  {j.status === "running" ? (
                    <span className="tabular text-xs text-muted-foreground">
                      {formatPercent(j.progress, 0)}
                    </span>
                  ) : (
                    <JobStatusCell job={{ ...j, cancel_requested: false }} />
                  )}
                </div>
                {j.status === "running" && (
                  <Progress
                    value={j.progress * 100}
                    className="mt-2"
                    indicatorClassName="bg-info"
                    label={`${humanizeJobType(j.type)} progress`}
                  />
                )}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-[13px] text-muted-foreground">Nothing is running at the moment.</p>
        )}
      </CardContent>
    </Card>
  );
}

function Events({ events, model }: { events: Live["events"] | undefined; model?: string }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Recent events</CardTitle>
        <Button variant="ghost" size="xs" className="-my-1.5" asChild>
          <Link to={model ? `/activity?model=${encodeURIComponent(model)}` : "/activity"}>
            View all <ArrowRight />
          </Link>
        </Button>
      </CardHeader>
      <CardContent>
        {!events ? (
          <div className="space-y-4">
            {Array.from({ length: 4 }, (_, i) => (
              <Skeleton key={i} className="h-9 w-full" />
            ))}
          </div>
        ) : events.length ? (
          <ol className="relative space-y-4 before:absolute before:top-2 before:bottom-2 before:left-3.5 before:w-px before:bg-border">
            {events.map((e) => (
              <li key={e.id} className="animate-fade-in">
                <EventItem event={e} compact showModel={!model} />
              </li>
            ))}
          </ol>
        ) : (
          <p className="text-[13px] text-muted-foreground">Nothing has happened yet.</p>
        )}
      </CardContent>
    </Card>
  );
}

export default function LivePage() {
  const [model, setModel] = useModelParam();
  const [paused, setPaused] = useState(false);
  const query = useLive(model, paused);
  const live = query.data;
  return (
    <>
      <PageHeader
        title="Live"
        description="What your models are doing right now. The page updates every two seconds."
        actions={
          <LiveControls
            live={query}
            paused={paused}
            onPausedChange={setPaused}
            model={model}
            onModelChange={setModel}
          />
        }
      />
      {query.isError && !live ? (
        <ErrorState
          error={query.error}
          onRetry={() => query.refetch()}
          back={model ? { to: "/live", label: "Show all models" } : null}
        />
      ) : (
        <>
          <Tiles live={live} />
          <div className="mt-4 grid grid-cols-1 items-start gap-4 xl:grid-cols-3">
            <div className="grid grid-cols-1 gap-4 xl:col-span-2">
              <Card>
                <CardHeader>
                  <div>
                    <CardTitle>The last 5 minutes</CardTitle>
                    <CardDescription>Each point covers 5 seconds</CardDescription>
                  </div>
                </CardHeader>
                <CardContent>
                  {!live ? (
                    <Skeleton className="h-[390px] w-full" />
                  ) : live.traffic.count ? (
                    <LiveCharts data={live.traffic.series} />
                  ) : (
                    <EmptyState
                      compact
                      icon={Activity}
                      title="It is quiet"
                      description="There were no predictions in the last 5 minutes."
                    />
                  )}
                </CardContent>
              </Card>
              <Feed live={live} model={model} />
            </div>
            <div className="grid grid-cols-1 gap-4">
              <Jobs jobs={live?.jobs} />
              <Events events={live?.events} model={model} />
            </div>
          </div>
        </>
      )}
    </>
  );
}
