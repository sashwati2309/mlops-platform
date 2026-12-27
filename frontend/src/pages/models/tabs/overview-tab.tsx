import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { InsightNotes } from "@/components/ai/insight-notes";
import { AccuracyChart } from "@/components/charts/accuracy-chart";
import {
  axisProps,
  ChartFrame,
  gridProps,
  Legend,
  makeTooltip,
  SERIES,
} from "@/components/charts/chart-kit";
import { TrafficCharts } from "@/components/charts/traffic-charts";
import { IfFeature } from "@/components/common/feature-gate";
import { ErrorState } from "@/components/common/states";
import { ShadowPanel } from "@/components/models/shadow-panel";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { useAccuracy, useFeature, usePerformance, useTraffic } from "@/lib/api/hooks";
import type { ModelDetail } from "@/lib/api/types";
import {
  formatDate,
  formatMetric,
  formatNumber,
  formatPercent,
  humanizeAlgorithm,
  metricLabel,
} from "@/lib/format";
import { Activity, ArrowRight, BarChart3 } from "lucide-react";
import { Link } from "react-router";
import { TimeAgo } from "@/components/common/time-ago";
import { completeBuckets, niceScale } from "@/lib/utils";

const METRICS = [
  "accuracy",
  "f1_macro",
  "precision_macro",
  "recall_macro",
  "roc_auc_ovr",
  "log_loss",
];

export function OverviewTab({ model }: { model: ModelDetail }) {
  const perf = usePerformance(model.name, 14);
  const traffic = useTraffic(model.name, 24, 60);
  const accuracyOn = useFeature("accuracy_alerts") === true;
  const accuracy = useAccuracy(model.name, 1, accuracyOn);
  const champ = model.champion;
  // The line shows the threshold the next check of the current champion will use.
  const threshold = accuracyOn && accuracy.data?.enabled ? accuracy.data.threshold : null;

  const classTotals = model.class_names.map((c) => ({
    c,
    n: (traffic.data ?? []).reduce((a, p) => a + (p.class_counts[c] ?? 0), 0),
  }));
  const total = classTotals.reduce((a, x) => a + x.n, 0);
  const series = completeBuckets(traffic.data ?? []);
  const stacked = series.map((p) => ({ ts: p.ts, ...p.class_counts }));

  return (
    <div className="space-y-4">
      <InsightNotes target={{ kind: "model", name: model.name }} />
      {!model.archived_at && (
        <IfFeature feature="shadow">
          <ShadowPanel model={model} />
        </IfFeature>
      )}
      <div className="grid gap-4 xl:grid-cols-5">
        <Card className="xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Champion metrics</CardTitle>
              <CardDescription>
                {champ
                  ? `v${champ.version} · ${humanizeAlgorithm(champ.algorithm)} · evaluated on the held-out split`
                  : "No champion yet"}
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {champ ? (
              <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-border bg-border sm:grid-cols-3">
                {METRICS.map((k) => (
                  <div key={k} className="bg-card p-3.5">
                    <dt className="text-[11px] text-muted-foreground">{metricLabel(k)}</dt>
                    <dd className="tabular mt-1 text-lg font-semibold tracking-tight">
                      {formatMetric(k, champ.metrics[k])}
                    </dd>
                  </div>
                ))}
              </dl>
            ) : null}
            {champ ? (
              <div className="mt-4 flex items-center justify-between gap-3 text-xs text-muted-foreground">
                <span>
                  Promoted <TimeAgo value={champ.promoted_at} />
                </span>
                <Link
                  to={`/models/${model.name}/versions/${champ.version}`}
                  className="inline-flex items-center gap-1 font-medium text-brand hover:underline"
                >
                  Version details <ArrowRight className="size-3.5" aria-hidden />
                </Link>
              </div>
            ) : (
              <EmptyState
                compact
                title="No champion yet"
                description="Train a version; the first one that passes the gate is promoted automatically."
              />
            )}
          </CardContent>
        </Card>
        <Card className="xl:col-span-3">
          <CardHeader>
            <div>
              <CardTitle>Live accuracy</CardTitle>
              <CardDescription>
                Daily accuracy on predictions that received ground-truth labels (14 days)
              </CardDescription>
            </div>
            <div className="text-right">
              <p className="tabular text-lg font-semibold">{formatPercent(model.live_accuracy)}</p>
              <p className="text-[11px] text-muted-foreground">7-day average</p>
            </div>
          </CardHeader>
          <CardContent>
            {perf.isError ? (
              <ErrorState compact error={perf.error} onRetry={() => perf.refetch()} />
            ) : perf.isPending ? (
              <Skeleton className="h-[220px]" />
            ) : perf.data.some((p) => p.accuracy !== null) ? (
              <AccuracyChart
                data={perf.data}
                offline={champ?.metrics.accuracy}
                threshold={threshold}
              />
            ) : (
              <EmptyState
                compact
                icon={Activity}
                title="No labelled predictions yet"
                description="Send feedback with POST /predictions/{id}/feedback to measure live accuracy."
              />
            )}
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-5">
        <Card className="xl:col-span-3">
          <CardHeader>
            <div>
              <CardTitle>Traffic · 24h</CardTitle>
              <CardDescription>
                {formatNumber(model.predictions_24h)} predictions served by the champion
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {traffic.isPending ? (
              <Skeleton className="h-[300px]" />
            ) : traffic.data?.length ? (
              <TrafficCharts data={series} syncId={`m-${model.name}`} height={170} />
            ) : (
              <EmptyState compact title="No traffic" />
            )}
          </CardContent>
        </Card>
        <Card className="xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Predicted classes · 24h</CardTitle>
              <CardDescription>How production predictions are distributed</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            {traffic.isPending ? (
              <Skeleton className="h-[260px]" />
            ) : total === 0 ? (
              <EmptyState compact icon={BarChart3} title="No predictions in the last 24 hours" />
            ) : (
              <>
                <div className="space-y-2.5">
                  {classTotals.map(({ c, n }, i) => (
                    <div key={c}>
                      <div className="mb-1 flex items-center justify-between text-[13px]">
                        <span className="flex items-center gap-2">
                          <span
                            aria-hidden
                            className="size-2 rounded-[3px]"
                            style={{ background: SERIES[i] }}
                          />
                          <span className="font-mono text-xs">{c}</span>
                        </span>
                        <span className="tabular text-muted-foreground">
                          {formatNumber(n)} ·{" "}
                          <span className="text-foreground">{formatPercent(n / total, 0)}</span>
                        </span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${(n / total) * 100}%`, background: SERIES[i] }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <ChartFrame height={120} label="Predicted classes per hour">
                  <ResponsiveContainer>
                    <BarChart
                      data={stacked}
                      margin={{ top: 10, right: 12, left: 0, bottom: 0 }}
                      barCategoryGap={2}
                    >
                      <CartesianGrid {...gridProps} />
                      <XAxis
                        dataKey="ts"
                        tickFormatter={(v: string) => formatDate(v, "HH:mm")}
                        minTickGap={36}
                        {...axisProps}
                      />
                      <YAxis
                        {...axisProps}
                        {...niceScale(
                          [
                            0,
                            ...series.map((p) =>
                              Object.values(p.class_counts).reduce((a, b) => a + b, 0),
                            ),
                          ],
                          3,
                        )}
                        interval={0}
                        width={44}
                      />
                      <Tooltip
                        cursor={{ fill: "var(--accent)" }}
                        content={makeTooltip({
                          title: (l) => formatDate(String(l), "EEE HH:mm"),
                          format: (v) => formatNumber(v),
                        })}
                      />
                      {model.class_names.map((c, i) => (
                        <Bar
                          key={c}
                          dataKey={c}
                          stackId="a"
                          fill={SERIES[i]}
                          isAnimationActive={false}
                          radius={i === model.class_names.length - 1 ? [2, 2, 0, 0] : 0}
                        />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </ChartFrame>
                <Legend
                  items={model.class_names.map((c, i) => ({ label: c, color: SERIES[i]! }))}
                />
              </>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Input schema</CardTitle>
            <CardDescription>
              {model.schema.features.length} numeric features · target{" "}
              <code className="font-mono text-xs text-foreground">{model.schema.target}</code> (
              {model.schema.class_names.join(", ")})
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-x-8 gap-y-0 sm:grid-cols-2 xl:grid-cols-3">
            {model.schema.features.map((f) => (
              <div
                key={f.name}
                className="flex items-baseline justify-between gap-3 border-b border-border py-2 text-[13px]"
              >
                <span className="truncate font-mono text-xs" title={f.description}>
                  {f.name}
                </span>
                <span className="shrink-0 truncate text-xs text-muted-foreground">
                  {f.unit || f.description || "numeric"}
                </span>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
