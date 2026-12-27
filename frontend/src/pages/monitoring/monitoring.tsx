import { useQueries } from "@tanstack/react-query";
import { Activity, Radar, ShieldCheck, TriangleAlert } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  axisProps,
  ChartFrame,
  gridProps,
  Legend,
  SERIES,
  TooltipCard,
} from "@/components/charts/chart-kit";
import { Sparkline } from "@/components/charts/sparkline";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import { StatCard } from "@/components/ui/stat-card";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { api } from "@/lib/api/endpoints";
import { qk, useMonitoringSummary, usePolicies } from "@/lib/api/hooks";
import { checkSchedule } from "@/lib/domain";
import type { DriftTimelinePoint } from "@/lib/api/types";
import { formatDate, formatPercent } from "@/lib/format";
import { dayTicks } from "@/lib/utils";

export default function MonitoringPage() {
  const navigate = useNavigate();
  const summary = useMonitoringSummary();
  const rows = summary.data ?? [];
  const timelines = useQueries({
    queries: rows.map((r) => ({
      queryKey: qk.driftTimeline(r.model_name, 14),
      queryFn: () => api.driftTimeline(r.model_name, 14),
      staleTime: 60_000,
    })),
  });
  const policies = usePolicies(rows.map((r) => r.model_name));
  const schedule = policies.data ? checkSchedule(policies.data) : null;
  const series = rows.map((r, i) => ({
    name: r.model_name,
    color: SERIES[i % SERIES.length]!,
    points: timelines[i]?.data ?? [],
  }));

  // Merge timelines by timestamp for one chart with a line per model. `ts` is epoch ms so the x-axis
  // is a real time scale: spacing follows time, not the number of checks (review R-15).
  const merged = new Map<number, Record<string, number>>();
  series.forEach((s) =>
    s.points.forEach((p: DriftTimelinePoint) => {
      const ts = Date.parse(p.created_at);
      const row = merged.get(ts) ?? { ts };
      row[s.name] = p.drift_share;
      merged.set(ts, row);
    }),
  );
  const chartData = [...merged.values()].sort((a, b) => a.ts! - b.ts!);
  const [windowEnd] = useState(() => Date.now());
  const windowStart = windowEnd - 14 * 86_400_000;

  const counts = { healthy: 0, warning: 0, drifting: 0, unknown: 0 };
  rows.forEach((r) => (counts[r.drift_status] += 1));

  if (summary.isError)
    return <ErrorState error={summary.error} onRetry={() => summary.refetch()} />;

  return (
    <>
      <PageHeader
        title="Monitoring"
        description="Data drift across the fleet. Each scheduled check compares a window of production traffic with the model's reference dataset using KS, PSI and Jensen–Shannon statistics."
      />
      <div className="mb-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          loading={summary.isPending}
          label="Models monitored"
          icon={Radar}
          value={rows.length}
          footnote={schedule ? `Scheduled checks ${schedule}` : "Scheduled checks per model policy"}
        />
        <StatCard
          loading={summary.isPending}
          label="Healthy"
          icon={ShieldCheck}
          tone="success"
          value={counts.healthy}
          footnote="No drifted features"
        />
        <StatCard
          loading={summary.isPending}
          label="Warning"
          icon={TriangleAlert}
          tone="warning"
          value={counts.warning}
          footnote="Some features drifted, below the dataset threshold"
        />
        <StatCard
          loading={summary.isPending}
          label="Drifting"
          icon={Activity}
          tone="danger"
          value={counts.drifting}
          footnote="Dataset drift — retrain recommended"
        />
      </div>

      <Card className="mb-4 overflow-hidden">
        <CardHeader className="pb-3">
          <div>
            <CardTitle>Fleet</CardTitle>
            <CardDescription>Latest check per model</CardDescription>
          </div>
        </CardHeader>
        <TableContainer>
          <Table>
            <caption className="sr-only">Monitoring summary per model</caption>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Model</TableHead>
                <TableHead>Status</TableHead>
                <TableHead className="text-right">Drift share</TableHead>
                <TableHead className="text-right max-sm:hidden">Drifted features</TableHead>
                <TableHead className="w-48 max-sm:hidden">14 days</TableHead>
                <TableHead className="max-sm:hidden">Last check</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {summary.isPending
                ? Array.from({ length: 3 }).map((_, i) => (
                    <TableRow key={i}>
                      {Array.from({ length: 6 }).map((__, j) => (
                        <TableCell key={j}>
                          <Skeleton className="h-4 w-20" />
                        </TableCell>
                      ))}
                    </TableRow>
                  ))
                : rows.map((r, i) => (
                    <TableRow
                      key={r.model_name}
                      interactive
                      onClick={() => navigate(`/models/${r.model_name}/monitoring`)}
                    >
                      <TableCell>
                        <Link
                          to={`/models/${r.model_name}/monitoring`}
                          className="font-medium hover:text-brand hover:underline"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {r.display_name}
                        </Link>
                        <p className="font-mono text-[11px] text-muted-foreground">
                          {r.model_name}
                        </p>
                      </TableCell>
                      <TableCell>
                        <StatusBadge status={r.drift_status} />
                      </TableCell>
                      <TableCell className="tabular text-right">
                        {formatPercent(r.drift_share, 0)}
                      </TableCell>
                      <TableCell className="tabular text-right max-sm:hidden">
                        {r.last_check_at && r.n_features ? `${r.n_drifted} / ${r.n_features}` : "—"}
                      </TableCell>
                      <TableCell className="max-sm:hidden">
                        <Sparkline
                          data={(timelines[i]?.data ?? []).map((p) => p.drift_share)}
                          height={26}
                          color={series[i]?.color}
                          fill={false}
                        />
                      </TableCell>
                      <TableCell className="text-muted-foreground max-sm:hidden">
                        <TimeAgo value={r.last_check_at} />
                      </TableCell>
                    </TableRow>
                  ))}
            </TableBody>
          </Table>
        </TableContainer>
        {!summary.isPending && rows.length === 0 && (
          <EmptyState
            icon={Radar}
            title="No models to monitor"
            description="Create a model and send traffic; drift checks start on the policy schedule."
          />
        )}
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Drift share by model · 14 days</CardTitle>
            <CardDescription>
              Share of features flagged per check. The dashed line is the default 50% dataset-drift
              threshold.
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          {chartData.length ? (
            <>
              <ChartFrame height={260} label="Drift share by model over time">
                <ResponsiveContainer>
                  <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid {...gridProps} />
                    <XAxis
                      dataKey="ts"
                      type="number"
                      scale="time"
                      domain={[windowStart, windowEnd]}
                      ticks={dayTicks(windowStart, windowEnd, 7)}
                      tickFormatter={(v: number) => formatDate(v, "MMM d")}
                      {...axisProps}
                    />
                    <YAxis
                      domain={[0, 1]}
                      tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                      width={44}
                      {...axisProps}
                    />
                    <ReferenceLine
                      y={0.5}
                      stroke="var(--danger)"
                      strokeDasharray="4 4"
                      strokeOpacity={0.7}
                    />
                    <Tooltip
                      cursor={{ stroke: "var(--border-strong)" }}
                      content={({ active, payload, label }) =>
                        active && payload?.length ? (
                          <TooltipCard
                            title={formatDate(Number(label), "EEE MMM d · HH:mm")}
                            rows={payload.map((p) => ({
                              label: String(p.dataKey),
                              value: formatPercent(Number(p.value), 0),
                              color: String(p.color),
                            }))}
                          />
                        ) : null
                      }
                    />
                    {series.map((s) => (
                      <Line
                        key={s.name}
                        type="stepAfter"
                        dataKey={s.name}
                        stroke={s.color}
                        strokeWidth={2}
                        dot={false}
                        connectNulls
                        activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </ChartFrame>
              <Legend
                className="mt-3"
                items={series.map((s) => ({ label: s.name, color: s.color }))}
              />
            </>
          ) : (
            <Skeleton className="h-[260px]" />
          )}
        </CardContent>
      </Card>
    </>
  );
}
