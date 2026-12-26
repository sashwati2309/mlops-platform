import { useQueries } from "@tanstack/react-query";
import {
  Activity,
  ArrowRight,
  Brain,
  Gauge,
  Play,
  Radar,
  RefreshCcw,
  Rocket,
  SquareTerminal,
  Target,
  Timer,
  type LucideIcon,
} from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { Legend } from "@/components/charts/chart-kit";
import { Sparkline } from "@/components/charts/sparkline";
import { TrafficCharts } from "@/components/charts/traffic-charts";
import { EventItem } from "@/components/common/event-item";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Segmented } from "@/components/ui/segmented";
import { Skeleton } from "@/components/ui/skeleton";
import { StatCard, type StatDelta } from "@/components/ui/stat-card";
import { api } from "@/lib/api/endpoints";
import { qk, useEvents, useOverview, usePolicies } from "@/lib/api/hooks";
import type { Event, ModelSummary, PerformancePoint, Policy, TrafficPoint } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { autopilotStatus, checkSchedule } from "@/lib/domain";
import { formatCompact, formatMs, formatNumber, formatPercent, metricLabel } from "@/lib/format";
import { cn, completeBuckets, pluralize } from "@/lib/utils";

function greeting(): string {
  const h = new Date().getHours();
  return h < 5
    ? "Working late"
    : h < 12
      ? "Good morning"
      : h < 18
        ? "Good afternoon"
        : "Good evening";
}

function pctDelta(current: number, previous: number): StatDelta | undefined {
  if (!previous) return undefined;
  const d = (current - previous) / previous;
  return {
    label: `${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)}%`,
    direction: Math.abs(d) < 0.005 ? "flat" : d > 0 ? "up" : "down",
    positive: d >= 0,
    hint: "Compared with the previous 24 hours",
  };
}

function splitDays(traffic: TrafficPoint[]) {
  // The in-progress hour is already dropped, so the earlier window may be a little shorter;
  // deltas therefore compare hourly means, not sums.
  const last = traffic.slice(-24);
  const prev = traffic.length > 24 ? traffic.slice(Math.max(0, traffic.length - 48), -24) : [];
  return { last, prev };
}

/** Combine per-model daily accuracy into one fleet series, weighted by labelled volume. */
function fleetAccuracy(series: PerformancePoint[][]): number[] {
  const byDay = new Map<string, { n: number; ok: number }>();
  for (const s of series)
    for (const p of s) {
      if (p.accuracy === null) continue;
      const cur = byDay.get(p.ts) ?? { n: 0, ok: 0 };
      cur.n += p.n_labeled;
      cur.ok += p.accuracy * p.n_labeled;
      byDay.set(p.ts, cur);
    }
  return [...byDay.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([, v]) => v.ok / Math.max(1, v.n));
}

const LOOP: { key: string; label: string; icon: LucideIcon; types: string[] }[] = [
  { key: "train", label: "Train", icon: Brain, types: ["model.trained"] },
  {
    key: "promote",
    label: "Promote",
    icon: Rocket,
    types: ["model.promoted", "model.rolled_back"],
  },
  { key: "serve", label: "Serve", icon: Activity, types: [] },
  { key: "monitor", label: "Monitor", icon: Radar, types: [] },
  { key: "retrain", label: "Retrain", icon: RefreshCcw, types: ["retrain.triggered"] },
];

const AUTOPILOT_BADGE = {
  on: { variant: "success", pulse: true },
  partial: { variant: "info", pulse: false },
  off: { variant: "neutral", pulse: false },
} as const;

function LoopStrip({
  events,
  models,
  policies,
  requestsLastHour,
}: {
  events: Event[];
  models: ModelSummary[];
  /** Undefined while the policies load. */
  policies: Policy[] | undefined;
  requestsLastHour: number;
}) {
  const autopilot = policies ? autopilotStatus(policies) : null;
  const schedule = policies ? checkSchedule(policies) : null;
  const lastOf = (types: string[]) => events.find((e) => types.includes(e.type));
  const lastCheck =
    models
      .map((m) => m.last_drift_check_at)
      .filter(Boolean)
      .sort()
      .at(-1) ?? null;
  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-3">
        <div>
          <h2 className="text-sm font-semibold">Closed loop</h2>
          <p className="text-xs text-muted-foreground">
            When each stage of the lifecycle last ran across the fleet
          </p>
        </div>
        {autopilot ? (
          <Badge
            variant={AUTOPILOT_BADGE[autopilot.state].variant}
            dot
            pulse={AUTOPILOT_BADGE[autopilot.state].pulse}
            title={autopilot.detail}
          >
            {autopilot.label}
            <span className="sr-only">. {autopilot.detail}</span>
          </Badge>
        ) : (
          <Skeleton className="h-5 w-28 rounded-full" />
        )}
      </div>
      <ol className="grid grid-cols-2 divide-border sm:grid-cols-5 sm:divide-x">
        {LOOP.map((stage, i) => {
          const ev = stage.types.length ? lastOf(stage.types) : undefined;
          let detail: React.ReactNode = "—";
          let when: string | null = ev?.created_at ?? null;
          if (stage.key === "serve") {
            detail = `${formatNumber(requestsLastHour)} req in the last hour`;
            when = null;
          } else if (stage.key === "monitor") {
            when = lastCheck;
            detail = schedule
              ? `${pluralize(models.length, "model")} · ${schedule}`
              : pluralize(models.length, "model");
          } else if (ev) {
            detail = (
              <span className="line-clamp-1">{ev.model_name ? `${ev.model_name}` : ev.title}</span>
            );
          }
          return (
            <li
              key={stage.key}
              className={cn(
                "relative flex items-start gap-3 px-5 py-4",
                i >= 2 && "border-t border-border sm:border-t-0",
              )}
            >
              <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-brand">
                <stage.icon className="size-4" aria-hidden />
              </span>
              <div className="min-w-0">
                <p className="text-[13px] font-medium">{stage.label}</p>
                <p className="text-xs text-muted-foreground">
                  {stage.key === "serve" ? (
                    <span className="inline-flex items-center gap-1.5 text-success">
                      <span
                        className="size-1.5 animate-pulse rounded-full bg-success"
                        aria-hidden
                      />{" "}
                      Live
                    </span>
                  ) : (
                    <TimeAgo value={when} />
                  )}
                </p>
                <p className="mt-0.5 truncate text-[11px] text-muted-foreground">{detail}</p>
              </div>
            </li>
          );
        })}
      </ol>
    </Card>
  );
}

function ModelHealthCard({ model, accuracy }: { model: ModelSummary; accuracy: number[] }) {
  const champ = model.champion;
  return (
    <Link
      to={`/models/${model.name}`}
      className="group block rounded-xl outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
    >
      <Card className="h-full p-4 transition-all group-hover:-translate-y-0.5 group-hover:border-border-strong group-hover:shadow-md">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold">{model.display_name}</p>
            <p className="truncate font-mono text-[11px] text-muted-foreground">{model.name}</p>
          </div>
          <StatusBadge status={model.drift_status} />
        </div>
        <div className="mt-4 grid grid-cols-3 gap-3">
          <div>
            <p className="text-[11px] text-muted-foreground">Champion</p>
            <p className="tabular mt-0.5 text-sm font-medium">
              {champ ? `v${champ.version}` : "—"}
            </p>
          </div>
          <div>
            <p className="text-[11px] text-muted-foreground">Live accuracy</p>
            <p className="tabular mt-0.5 text-sm font-medium">
              {formatPercent(model.live_accuracy)}
            </p>
          </div>
          <div>
            <p className="text-[11px] text-muted-foreground">Requests 24h</p>
            <p className="tabular mt-0.5 text-sm font-medium">
              {formatCompact(model.predictions_24h)}
            </p>
          </div>
        </div>
        <Sparkline
          data={accuracy}
          className="mt-3"
          height={36}
          color={model.drift_status === "drifting" ? "var(--danger)" : "var(--chart-1)"}
        />
        <div className="mt-2 flex items-center justify-between text-[11px] text-muted-foreground">
          <span>Live accuracy · 14 days</span>
          {model.challenger ? (
            <span className="text-info">Challenger v{model.challenger.version} ready</span>
          ) : (
            <span>
              {champ
                ? `${metricLabel("accuracy")} ${formatPercent(champ.metrics.accuracy)} offline`
                : ""}
            </span>
          )}
        </div>
      </Card>
    </Link>
  );
}

export default function OverviewPage() {
  const { user } = useAuth();
  const overview = useOverview();
  const events = useEvents({ limit: 200 });
  const [range, setRange] = useState<"24" | "48">("24");
  const models = useMemo(() => overview.data?.models ?? [], [overview.data]);
  const policies = usePolicies(models.map((m) => m.name));
  const perf = useQueries({
    queries: models.map((m) => ({
      queryKey: qk.performance(m.name, 14),
      queryFn: () => api.performance(m.name, 14),
      staleTime: 60_000,
    })),
  });

  if (overview.isError)
    return <ErrorState error={overview.error} onRetry={() => overview.refetch()} />;

  const data = overview.data;
  const series = completeBuckets(data?.traffic ?? []);
  const { last, prev } = splitDays(series);
  const mean = (pts: TrafficPoint[]) =>
    pts.length ? pts.reduce((a, p) => a + p.count, 0) / pts.length : 0;
  const perfSeries = perf.map((q) => q.data ?? []);
  const fleet = fleetAccuracy(perfSeries);
  const prevP95s = prev.map((p) => p.p95_latency_ms).filter((v): v is number => v !== null);
  const prevP95 = prevP95s.length ? Math.max(...prevP95s) : 0;
  const k = data?.kpis;
  const loading = overview.isPending;
  const traffic = range === "24" ? last : series;

  return (
    <>
      <PageHeader
        eyebrow={greeting() + (user ? `, ${user.name.split(" ")[0]}` : "")}
        title="Overview"
        description="Fleet health at a glance: traffic, live accuracy against ground truth, drift and the state of the closed loop."
        actions={
          <>
            <Button variant="secondary" size="sm" asChild>
              <Link to="/playground">
                <SquareTerminal /> Playground
              </Link>
            </Button>
            <PermissionGate capability="train">
              <Button variant="primary" size="sm" asChild>
                <Link to="/jobs?launch=train">
                  <Play /> Launch job
                </Link>
              </Button>
            </PermissionGate>
          </>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          loading={loading}
          label="Predictions · 24h"
          icon={Target}
          value={formatNumber(k?.predictions_24h)}
          delta={pctDelta(mean(last), mean(prev))}
          spark={last.map((p) => p.count)}
          footnote={k ? `${formatNumber(k.labeled_24h)} labelled with ground truth` : undefined}
        />
        <StatCard
          loading={loading}
          label="p95 latency · 24h"
          icon={Timer}
          value={formatMs(k?.p95_latency_ms_24h)}
          delta={
            k && prevP95
              ? {
                  label: `${k.p95_latency_ms_24h >= prevP95 ? "+" : "−"}${formatMs(Math.abs(k.p95_latency_ms_24h - prevP95))}`,
                  direction: k.p95_latency_ms_24h > prevP95 ? "up" : "down",
                  positive: k.p95_latency_ms_24h <= prevP95,
                  hint: "Compared with the previous 24 hours",
                }
              : undefined
          }
          spark={last.map((p) => p.p95_latency_ms).filter((v): v is number => v !== null)}
          sparkColor="var(--chart-2)"
          footnote={k ? `Average ${formatMs(k.avg_latency_ms_24h)}` : undefined}
        />
        <StatCard
          loading={loading}
          label="Live accuracy · 7d"
          icon={Gauge}
          value={formatPercent(k?.live_accuracy_7d)}
          spark={fleet}
          sparkColor="var(--chart-3)"
          footnote="Measured on labelled production predictions"
        />
        <StatCard
          loading={loading}
          label="Drift alerts · 7d"
          icon={Radar}
          value={formatNumber(k?.drift_alerts_7d)}
          footnote="Latest check per model"
        >
          {k && (
            <ul className="mt-3 flex flex-wrap gap-1.5" aria-label="Drift status by model">
              {models
                .filter((m) => m.last_drift_check_at !== null && m.drift_status !== "unknown")
                .map((m) => (
                  <li key={m.name}>
                    <Link
                      to={`/models/${m.name}/monitoring`}
                      title={`${m.display_name}: ${m.drift_status}`}
                    >
                      <Badge
                        dot
                        variant={
                          m.drift_status === "healthy"
                            ? "success"
                            : m.drift_status === "warning"
                              ? "warning"
                              : m.drift_status === "drifting"
                                ? "danger"
                                : "neutral"
                        }
                      >
                        {m.display_name.split(" ")[0]}
                      </Badge>
                    </Link>
                  </li>
                ))}
            </ul>
          )}
        </StatCard>
      </div>

      <div className="mt-4">
        {data ? (
          <LoopStrip
            events={events.data?.items ?? data.recent_events}
            models={models}
            policies={policies.data}
            requestsLastHour={last.at(-1)?.count ?? 0}
          />
        ) : (
          <Skeleton className="h-[118px] w-full rounded-xl" />
        )}
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Traffic</CardTitle>
              <CardDescription>
                Requests served by champion models and their latency
              </CardDescription>
            </div>
            <Segmented
              label="Time range"
              value={range}
              onChange={setRange}
              options={[
                { value: "24", label: "24h" },
                { value: "48", label: "48h" },
              ]}
            />
          </CardHeader>
          <CardContent>
            {loading ? (
              <Skeleton className="h-[340px] w-full" />
            ) : traffic.length ? (
              <>
                <TrafficCharts data={traffic} syncId="overview" />
                <Legend
                  className="mt-4"
                  items={[
                    { label: "Requests", color: "var(--chart-1)" },
                    { label: "p95 latency", color: "var(--chart-2)" },
                    { label: "Average latency", color: "var(--chart-3)", dashed: true },
                  ]}
                />
              </>
            ) : (
              <EmptyState
                icon={Activity}
                title="No traffic yet"
                description="Predictions will show up here as soon as a champion model starts serving."
              />
            )}
          </CardContent>
        </Card>

        <Card className="flex flex-col">
          <CardHeader>
            <div>
              <CardTitle>Recent activity</CardTitle>
              <CardDescription>Training, promotions, drift and more</CardDescription>
            </div>
            <Button variant="ghost" size="xs" asChild>
              <Link to="/activity">
                View all <ArrowRight />
              </Link>
            </Button>
          </CardHeader>
          <CardContent className="flex-1">
            {loading ? (
              <div className="space-y-4">
                {Array.from({ length: 6 }).map((_, i) => (
                  <div key={i} className="flex gap-3">
                    <Skeleton className="size-7 rounded-full" />
                    <div className="flex-1 space-y-2">
                      <Skeleton className="h-3.5 w-3/4" />
                      <Skeleton className="h-3 w-1/3" />
                    </div>
                  </div>
                ))}
              </div>
            ) : data?.recent_events.length ? (
              <ol className="relative space-y-4 before:absolute before:top-2 before:bottom-2 before:left-3.5 before:w-px before:bg-border">
                {data.recent_events.slice(0, 7).map((e) => (
                  <li key={e.id}>
                    <EventItem event={e} compact />
                  </li>
                ))}
              </ol>
            ) : (
              <EmptyState compact icon={Activity} title="Nothing has happened yet" />
            )}
          </CardContent>
        </Card>
      </div>

      <section className="mt-8" aria-labelledby="model-health">
        <div className="mb-3 flex items-end justify-between">
          <div>
            <h2 id="model-health" className="text-sm font-semibold">
              Model health
            </h2>
            <p className="text-[13px] text-muted-foreground">
              Champion, live accuracy and drift status per model
            </p>
          </div>
          <Button variant="ghost" size="xs" asChild>
            <Link to="/models">
              All models <ArrowRight />
            </Link>
          </Button>
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {loading
            ? Array.from({ length: 3 }).map((_, i) => (
                <Skeleton key={i} className="h-[196px] rounded-xl" />
              ))
            : models.map((m, i) => (
                <ModelHealthCard
                  key={m.name}
                  model={m}
                  accuracy={(perfSeries[i] ?? [])
                    .map((p) => p.accuracy)
                    .filter((v): v is number => v !== null)}
                />
              ))}
        </div>
      </section>
    </>
  );
}
