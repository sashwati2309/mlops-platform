import { FlaskConical } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import {
  axisProps,
  ChartFrame,
  gridProps,
  Legend,
  SERIES,
  TooltipCard,
} from "@/components/charts/chart-kit";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { DataTable, type Column } from "@/components/ui/data-table";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { useExperiments, useRuns } from "@/lib/api/hooks";
import type { Run } from "@/lib/api/types";
import {
  formatDate,
  formatDuration,
  formatMetric,
  humanizeAlgorithm,
  metricLabel,
} from "@/lib/format";
import { cn, evenTicks, niceScale } from "@/lib/utils";

const METRICS = ["accuracy", "f1_macro", "roc_auc_ovr", "log_loss"];

function RunStatus({ status }: { status: string }) {
  const variant =
    status === "FINISHED"
      ? "success"
      : status === "FAILED"
        ? "danger"
        : status === "RUNNING"
          ? "info"
          : "neutral";
  return (
    <Badge variant={variant} dot>
      {status.charAt(0) + status.slice(1).toLowerCase()}
    </Badge>
  );
}

/** MLflow experiments are namespaced `driftwise/<model>`; the prefix is noise in the UI. */
function shortExperiment(name: string | null | undefined): string {
  return (name ?? "").replace(/^driftwise\//, "");
}

export default function ExperimentsPage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const experimentId = params.get("experiment") ?? "all";
  const [metric, setMetric] = useState("accuracy");
  const experiments = useExperiments();
  const runs = useRuns({
    experiment_id: experimentId === "all" ? undefined : experimentId,
    limit: 200,
  });

  const expNames = useMemo(
    () =>
      Object.fromEntries(
        (experiments.data ?? []).map((e, i) => [
          e.id,
          { name: e.name, color: SERIES[i % SERIES.length]! },
        ]),
      ),
    [experiments.data],
  );

  const columns: Column<Run>[] = [
    {
      id: "name",
      header: "Run",
      sortValue: (r) => r.run_name ?? r.run_id,
      className: "sm:whitespace-nowrap",
      cell: (r) => (
        <div className="flex min-w-0 items-start gap-2.5">
          <span
            aria-hidden
            className="mt-1.5 size-2 shrink-0 rounded-[3px]"
            style={{ background: expNames[r.experiment_id]?.color }}
            title={r.experiment_name ?? undefined}
          />
          <div className="min-w-0">
            <Link
              to={`/runs/${r.run_id}`}
              className="font-medium hover:text-brand hover:underline"
              onClick={(e) => e.stopPropagation()}
            >
              {r.run_name ?? r.run_id.slice(0, 8)}
            </Link>
            <p className="font-mono text-[11px] text-muted-foreground">{r.run_id.slice(0, 12)}</p>
          </div>
        </div>
      ),
    },
    {
      id: "status",
      wide: true,
      header: "Status",
      sortValue: (r) => r.status,
      cell: (r) => <RunStatus status={r.status} />,
    },
    {
      id: "algorithm",
      wide: true,
      header: "Algorithm",
      className: "whitespace-nowrap",
      cell: (r) => humanizeAlgorithm(r.params.algorithm),
    },
    {
      id: "version",
      wide: true,
      header: "Version",
      cell: (r) =>
        r.model_name && r.model_version ? (
          <Link
            to={`/models/${r.model_name}/versions/${r.model_version}`}
            className="font-mono text-xs text-brand hover:underline"
            onClick={(e) => e.stopPropagation()}
          >
            v{r.model_version}
          </Link>
        ) : (
          <span className="text-xs text-muted-foreground">—</span>
        ),
    },
    ...METRICS.map<Column<Run>>((m) => ({
      id: m,
      wide: m !== metric,
      header: metricLabel(m),
      align: "right",
      sortValue: (r) => r.metrics[m],
      cell: (r) => (
        <span className={cn(m === metric && "font-medium")}>{formatMetric(m, r.metrics[m])}</span>
      ),
    })),
    {
      id: "duration",
      wide: true,
      header: "Duration",
      align: "right",
      className: "whitespace-nowrap",
      sortValue: (r) => r.duration_s,
      cell: (r) => formatDuration(r.duration_s),
    },
    {
      id: "started",
      wide: true,
      header: "Started",
      className: "whitespace-nowrap",
      sortValue: (r) => r.start_time,
      cell: (r) => <TimeAgo value={r.start_time} className="text-muted-foreground" />,
    },
  ];

  const scatter = (runs.data ?? [])
    .filter((r) => r.metrics[metric] !== undefined && r.start_time)
    .map((r) => ({ x: Date.parse(r.start_time!), y: r.metrics[metric]!, run: r }));
  const xs = scatter.map((p) => p.x);
  // Runs that started close together would all get the same date label.
  const span = Math.max(...xs) - Math.min(...xs);
  const xFormat = span < 3_600_000 ? "HH:mm:ss" : span < 2 * 86_400_000 ? "MMM d HH:mm" : "MMM d";
  const yScale = niceScale(scatter.map((p) => p.y));

  return (
    <>
      <PageHeader
        title="Experiments"
        description="Every training run tracked in MLflow — registered versions, sweeps and failures — with metrics you can sort and plot."
      />

      <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {experiments.isPending
          ? Array.from({ length: 3 }).map((_, i) => (
              <Skeleton key={i} className="h-[76px] rounded-xl" />
            ))
          : [
              {
                id: "all",
                name: "All experiments",
                n_runs: experiments.data?.reduce((a, e) => a + e.n_runs, 0) ?? 0,
                last_run_at: null,
              },
              ...(experiments.data ?? []),
            ].map((e) => {
              const active = experimentId === e.id;
              return (
                <button
                  key={e.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() =>
                    setParams(e.id === "all" ? {} : { experiment: e.id }, { replace: true })
                  }
                  className={cn(
                    "rounded-xl border bg-card p-3.5 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    active
                      ? "border-primary ring-1 ring-primary/30"
                      : "border-border hover:border-border-strong",
                  )}
                >
                  <div className="flex items-center gap-2">
                    {e.id !== "all" ? (
                      <span
                        aria-hidden
                        className="size-2 rounded-[3px]"
                        style={{ background: expNames[e.id]?.color }}
                      />
                    ) : (
                      <FlaskConical className="size-3.5 text-muted-foreground" aria-hidden />
                    )}
                    <span
                      className={cn("truncate text-xs", e.id !== "all" && "font-mono")}
                      title={e.name}
                    >
                      {e.id === "all" ? e.name : shortExperiment(e.name)}
                    </span>
                  </div>
                  <p className="tabular mt-2 text-lg font-semibold">
                    {e.n_runs}{" "}
                    <span className="text-xs font-normal text-muted-foreground">runs</span>
                  </p>
                  {e.last_run_at && (
                    <p className="text-[11px] text-muted-foreground">
                      last <TimeAgo value={e.last_run_at} />
                    </p>
                  )}
                </button>
              );
            })}
      </div>

      <Card className="mb-4">
        <CardHeader>
          <div>
            <CardTitle>{metricLabel(metric)} over time</CardTitle>
            <CardDescription>Each point is a run; click one to open it</CardDescription>
          </div>
          <Select value={metric} onValueChange={setMetric}>
            <SelectTrigger size="sm" className="w-44" aria-label="Metric to plot">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {METRICS.map((m) => (
                <SelectItem key={m} value={m}>
                  {metricLabel(m)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </CardHeader>
        <CardContent>
          {runs.isPending ? (
            <Skeleton className="h-[240px]" />
          ) : scatter.length ? (
            <>
              <ChartFrame height={240} label={`${metricLabel(metric)} by run start time`}>
                <ResponsiveContainer>
                  <ScatterChart margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid {...gridProps} />
                    <XAxis
                      type="number"
                      dataKey="x"
                      domain={["dataMin", "dataMax"]}
                      scale="time"
                      ticks={evenTicks(Math.min(...xs), Math.max(...xs), 6)}
                      minTickGap={16}
                      padding={{ left: 12, right: 12 }}
                      tickFormatter={(v: number) => formatDate(v, xFormat)}
                      {...axisProps}
                    />
                    <YAxis
                      type="number"
                      dataKey="y"
                      {...yScale}
                      tickFormatter={(v: number) =>
                        metric.includes("loss") ? v.toFixed(2) : `${(v * 100).toFixed(0)}%`
                      }
                      width={44}
                      {...axisProps}
                    />
                    <ZAxis range={[70, 70]} />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3", stroke: "var(--border-strong)" }}
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null;
                        const r = (payload[0]!.payload as { run: Run }).run;
                        return (
                          <TooltipCard
                            title={r.run_name ?? r.run_id.slice(0, 8)}
                            rows={[
                              {
                                label: metricLabel(metric),
                                value: formatMetric(metric, r.metrics[metric]),
                              },
                              { label: "Algorithm", value: humanizeAlgorithm(r.params.algorithm) },
                              { label: "Started", value: formatDate(r.start_time, "MMM d HH:mm") },
                            ]}
                          />
                        );
                      }}
                    />
                    {Object.entries(expNames).map(([id, e]) => (
                      <Scatter
                        key={id}
                        data={scatter.filter((p) => p.run.experiment_id === id)}
                        fill={e.color}
                        stroke="var(--card)"
                        strokeWidth={2}
                        onClick={(p) => {
                          const run = (p as unknown as { payload?: { run?: Run } }).payload?.run;
                          if (run) navigate(`/runs/${run.run_id}`);
                        }}
                        style={{ cursor: "pointer" }}
                        isAnimationActive={false}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </ChartFrame>
              <Legend
                className="mt-3"
                items={Object.values(expNames).map((e) => ({
                  label: shortExperiment(e.name),
                  color: e.color,
                }))}
              />
            </>
          ) : (
            <EmptyState compact title="No runs with this metric" />
          )}
        </CardContent>
      </Card>

      <Card className="overflow-hidden">
        {runs.isError ? (
          <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
        ) : (
          <DataTable
            data={runs.data}
            loading={runs.isPending}
            columns={columns}
            getRowId={(r) => r.run_id}
            onRowClick={(r) => navigate(`/runs/${r.run_id}`)}
            filterFn={(r, q) =>
              `${r.run_name} ${r.run_id} ${r.params.algorithm} ${r.experiment_name}`
                .toLowerCase()
                .includes(q)
            }
            filterPlaceholder="Filter runs…"
            initialSort={{ id: "started", direction: "desc" }}
            pageSize={12}
            caption="Runs"
            empty={
              <EmptyState
                icon={FlaskConical}
                title="No runs yet"
                description="Training jobs log a run to MLflow for every version."
              />
            }
          />
        )}
      </Card>
    </>
  );
}
