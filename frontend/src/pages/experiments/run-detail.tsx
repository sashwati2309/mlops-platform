import { FileBox, FileJson, Folder } from "lucide-react";
import { Link, useParams } from "react-router";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { axisProps, ChartFrame, gridProps, makeTooltip } from "@/components/charts/chart-kit";
import { ErrorState } from "@/components/common/states";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CopyButton } from "@/components/ui/code-block";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import { useRun } from "@/lib/api/hooks";
import { formatDateTime, formatDuration, formatMetric, metricLabel } from "@/lib/format";
import { niceScale } from "@/lib/utils";

const HISTORY_LABELS: Record<string, string> = {
  train_loss: "Training loss",
  oob_error: "Out-of-bag error",
  val_accuracy: "Validation accuracy",
};

function KeyValueTable({ entries }: { entries: [string, string][] }) {
  if (!entries.length)
    return <p className="px-5 pb-5 text-[13px] text-muted-foreground">None recorded.</p>;
  return (
    <Table className="table-fixed">
      <TableBody>
        {entries.map(([k, v]) => (
          <TableRow key={k}>
            <TableCell
              className="h-9 w-[55%] truncate font-mono text-xs text-muted-foreground"
              title={k}
            >
              {k}
            </TableCell>
            <TableCell className="h-9 truncate text-right font-mono text-xs" title={v}>
              {v}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

/** Nice y-axis domain + ticks for one metric curve. */
function scaleFor(pts: { value: number }[]) {
  const { domain, ticks } = niceScale(pts.map((p) => p.value));
  return { domain, ticks };
}

export default function RunDetailPage() {
  const { runId = "" } = useParams();
  const run = useRun(runId);
  if (run.isError) return <ErrorState error={run.error} onRetry={() => run.refetch()} />;
  if (run.isPending) return <Skeleton className="h-[480px] rounded-xl" />;
  const r = run.data;
  const curves = Object.entries(r.metric_history).filter(([, pts]) => pts.length > 1);
  const status = r.status.charAt(0) + r.status.slice(1).toLowerCase();

  return (
    <>
      <PageHeader
        eyebrow={<span className="font-mono">{r.experiment_name}</span>}
        title={r.run_name ?? r.run_id}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <Badge
              variant={
                r.status === "FINISHED" ? "success" : r.status === "FAILED" ? "danger" : "info"
              }
              dot
            >
              {status}
            </Badge>
            <span className="font-mono text-xs">{r.run_id}</span>
            <CopyButton value={r.run_id} label="Copy run id" />
          </span>
        }
        actions={
          r.model_name && r.model_version ? (
            <Link
              to={`/models/${r.model_name}/versions/${r.model_version}`}
              className="text-[13px] font-medium text-brand hover:underline"
            >
              Registered as {r.model_name} v{r.model_version} →
            </Link>
          ) : undefined
        }
      />

      <Card className="mb-4">
        <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-xl bg-border sm:grid-cols-4">
          {[
            ["Started", formatDateTime(r.start_time)],
            ["Finished", formatDateTime(r.end_time)],
            ["Duration", formatDuration(r.duration_s)],
            ["Run by", r.tags["mlflow.user"] ?? "—"],
          ].map(([k, v]) => (
            <div key={k} className="bg-card p-4">
              <dt className="text-xs text-muted-foreground">{k}</dt>
              <dd className="mt-1 text-[13px] font-medium">{v}</dd>
            </div>
          ))}
        </dl>
      </Card>

      {Object.keys(r.metrics).length > 0 && (
        <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {Object.entries(r.metrics).map(([k, v]) => (
            <Card key={k} className="p-4">
              <p className="text-xs text-muted-foreground">{metricLabel(k)}</p>
              <p className="tabular mt-1 text-lg font-semibold">{formatMetric(k, v)}</p>
            </Card>
          ))}
        </div>
      )}

      <Card className="mb-4">
        <CardHeader>
          <div>
            <CardTitle>Metric history</CardTitle>
            <CardDescription>Logged per training step</CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          {curves.length ? (
            <div className="grid gap-6 lg:grid-cols-2">
              {curves.map(([key, pts], i) => (
                <div key={key}>
                  <p className="mb-2 text-xs font-medium text-muted-foreground">
                    {HISTORY_LABELS[key] ?? metricLabel(key)}
                  </p>
                  <ChartFrame height={200} label={`${key} by step`}>
                    <ResponsiveContainer>
                      <LineChart data={pts} margin={{ top: 4, right: 12, left: 0, bottom: 0 }}>
                        <CartesianGrid {...gridProps} />
                        <XAxis
                          type="number"
                          dataKey="step"
                          domain={["dataMin", "dataMax"]}
                          allowDecimals={false}
                          {...axisProps}
                        />
                        <YAxis
                          {...scaleFor(pts)}
                          width={44}
                          tickFormatter={(v: number) => v.toFixed(2)}
                          {...axisProps}
                        />
                        <Tooltip
                          cursor={{ stroke: "var(--border-strong)" }}
                          content={makeTooltip({
                            title: (s) => `Step ${s}`,
                            names: { value: HISTORY_LABELS[key] ?? key },
                            format: (v) => v.toFixed(4),
                          })}
                        />
                        <Line
                          type="monotone"
                          dataKey="value"
                          stroke={i % 2 ? "var(--chart-3)" : "var(--chart-1)"}
                          strokeWidth={2}
                          dot={false}
                          activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </ChartFrame>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              compact
              title="No step history"
              description={
                r.status === "FAILED"
                  ? "This run failed before logging metrics."
                  : "Only final metrics were logged."
              }
            />
          )}
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="overflow-hidden">
          <CardHeader>
            <CardTitle>Parameters</CardTitle>
          </CardHeader>
          <KeyValueTable entries={Object.entries(r.params)} />
        </Card>
        <Card className="overflow-hidden">
          <CardHeader>
            <CardTitle>Tags</CardTitle>
          </CardHeader>
          <KeyValueTable entries={Object.entries(r.tags)} />
        </Card>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Artifacts</CardTitle>
              <CardDescription>Stored in the MLflow artifact store</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {r.artifacts.length ? (
              <ul className="space-y-1.5 font-mono text-xs">
                {r.artifacts.map((a) => {
                  const Icon = a.endsWith(".json") ? FileJson : a.includes("/") ? FileBox : Folder;
                  return (
                    <li
                      key={a}
                      className="flex items-center gap-2 rounded-md px-2 py-1.5 hover:bg-accent"
                    >
                      <Icon className="size-3.5 text-muted-foreground" aria-hidden />
                      {a}
                    </li>
                  );
                })}
              </ul>
            ) : (
              <p className="text-[13px] text-muted-foreground">No artifacts.</p>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
