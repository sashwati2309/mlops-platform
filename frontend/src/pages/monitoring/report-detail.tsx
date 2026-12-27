import { ArrowRight, FlaskConical, Info } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { InsightNotes } from "@/components/ai/insight-notes";
import { HistogramOverlay } from "@/components/charts/histogram-overlay";
import { Legend } from "@/components/charts/chart-kit";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/ui/page-header";
import { Segmented } from "@/components/ui/segmented";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { useDriftReport, useModel } from "@/lib/api/hooks";
import type { DriftStats, DriftThresholds, FeatureDrift } from "@/lib/api/types";
import { isNumericStats } from "@/lib/domain";
import { formatNumber, formatPercent, formatWindow } from "@/lib/format";
import { cn } from "@/lib/utils";

function fmt(v: number): string {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3);
  return v.toPrecision(3);
}

function Stat({
  label,
  value,
  hint,
  alert,
}: {
  label: string;
  value: string;
  hint: string;
  alert?: boolean;
}) {
  return (
    <div>
      <dt className="flex items-center gap-1 text-[11px] text-muted-foreground">
        {label}
        <Tooltip content={hint}>
          <Info className="size-3" aria-label={`About ${label}`} />
        </Tooltip>
      </dt>
      <dd className={cn("tabular mt-0.5 text-sm font-semibold", alert && "text-danger")}>
        {value}
      </dd>
    </div>
  );
}

export function FeatureDriftCard({
  f,
  thresholds,
  categories,
}: {
  f: FeatureDrift;
  thresholds: DriftThresholds;
  categories?: string[];
}) {
  const psiAlert = f.psi >= thresholds.psi;
  const ksAlert = f.p_value < thresholds.ks_pvalue && f.psi >= thresholds.psi_min_for_ks;
  const ref = f.reference_stats;
  const cur = f.current_stats;
  // The backend sends class labels for categorical distributions; fall back to the caller's.
  const cats = f.histogram.labels ?? categories;
  const numeric = isNumericStats(ref) && isNumericStats(cur) ? { ref, cur } : null;
  const statRows: [string, keyof DriftStats][] = [
    ["Mean", "mean"],
    ["Std", "std"],
    ["Median", "p50"],
    ["P25 – P75", "p25"],
  ];
  return (
    <Card className={cn("flex flex-col", f.drifted && "border-danger/40")}>
      <div className="flex items-start justify-between gap-3 p-4 pb-2">
        <div className="min-w-0">
          <p className="truncate font-mono text-[13px] font-medium" title={f.feature}>
            {f.feature}
          </p>
        </div>
        {f.drifted ? (
          <Badge variant="danger">Drifted</Badge>
        ) : (
          <Badge variant="success">Stable</Badge>
        )}
      </div>
      <dl className="grid grid-cols-4 gap-3 px-4 pb-3">
        <Stat
          label="PSI"
          value={f.psi.toFixed(3)}
          alert={psiAlert}
          hint={`Population Stability Index. Drift when ≥ ${thresholds.psi}. 0.1–0.2 is a moderate shift.`}
        />
        <Stat
          label="KS"
          value={f.ks_statistic.toFixed(3)}
          hint="Kolmogorov–Smirnov statistic: the largest gap between the two cumulative distributions."
        />
        <Stat
          label="p-value"
          value={f.p_value < 0.0001 ? "<0.0001" : f.p_value.toFixed(4)}
          alert={ksAlert}
          hint={`KS test p-value. Drift when < ${thresholds.ks_pvalue} and PSI ≥ ${thresholds.psi_min_for_ks}.`}
        />
        <Stat
          label="JS"
          value={f.js_distance.toFixed(3)}
          hint="Jensen–Shannon distance between the binned distributions (0 = identical, 1 = disjoint)."
        />
      </dl>
      <div className="px-2">
        <HistogramOverlay
          edges={f.histogram.bin_edges}
          reference={f.histogram.reference}
          current={f.histogram.current}
          height={140}
          categories={cats}
        />
      </div>
      {numeric && !cats && (
        <table className="mx-4 mt-2 mb-4 text-xs">
          <thead>
            <tr className="text-muted-foreground">
              <th className="py-1 text-left font-normal" scope="col">
                Statistic
              </th>
              <th className="py-1 text-right font-normal" scope="col">
                Reference
              </th>
              <th className="py-1 text-right font-normal" scope="col">
                Current
              </th>
            </tr>
          </thead>
          <tbody className="tabular">
            {statRows.map(([label, key]) => (
              <tr key={label} className="border-t border-border">
                <td className="py-1 text-muted-foreground">{label}</td>
                <td className="py-1 text-right">
                  {key === "p25"
                    ? `${fmt(numeric.ref.p25)} – ${fmt(numeric.ref.p75)}`
                    : fmt(numeric.ref[key])}
                </td>
                <td
                  className={cn("py-1 text-right", f.drifted && key === "mean" && "font-semibold")}
                >
                  {key === "p25"
                    ? `${fmt(numeric.cur.p25)} – ${fmt(numeric.cur.p75)}`
                    : fmt(numeric.cur[key])}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  );
}

export default function ReportDetailPage() {
  const { id = "" } = useParams();
  const report = useDriftReport(Number(id) || undefined);
  const model = useModel(report.data?.model_name);
  const [filter, setFilter] = useState<"all" | "drifted">("all");

  if (report.isError) return <ErrorState error={report.error} onRetry={() => report.refetch()} />;
  if (report.isPending) return <Skeleton className="h-[480px] rounded-xl" />;
  const r = report.data;
  const sorted = [...r.features].sort(
    (a, b) => Number(b.drifted) - Number(a.drifted) || b.psi - a.psi,
  );
  const shown = filter === "drifted" ? sorted.filter((f) => f.drifted) : sorted;

  return (
    <>
      <PageHeader
        eyebrow={
          <Link
            to={`/models/${r.model_name}/monitoring`}
            className="font-mono hover:text-foreground"
          >
            {r.model_name}
          </Link>
        }
        title={`Drift report #${r.id}`}
        description={`Production window ${formatWindow(r.window_start, r.window_end, true)} compared with the reference dataset${r.model_version ? ` · champion v${r.model_version}` : ""}.`}
        actions={
          <Button variant="secondary" size="sm" asChild>
            <Link to={`/models/${r.model_name}/monitoring`}>
              Model monitoring <ArrowRight />
            </Link>
          </Button>
        }
      />

      {r.simulated && (
        <Card className="mb-4 flex items-start gap-2 border-warning/30 bg-warning-soft/30 p-4">
          <FlaskConical className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          <p className="text-[13px]">
            <span className="font-medium">Simulated traffic.</span>{" "}
            <span className="text-muted-foreground">
              This check covered made-up requests from a demo story (Simulate drift), not real
              users.
            </span>
          </p>
        </Card>
      )}

      <Card className="mb-4">
        <div className="grid gap-px overflow-hidden rounded-xl bg-border sm:grid-cols-2 lg:grid-cols-5">
          <div className="bg-card p-4">
            <p className="text-xs text-muted-foreground">Result</p>
            <div className="mt-1.5">
              <StatusBadge
                status={r.dataset_drift ? "drifting" : r.n_drifted ? "warning" : "healthy"}
                label={
                  r.dataset_drift ? "Dataset drift" : r.n_drifted ? "Feature drift" : "No drift"
                }
              />
            </div>
          </div>
          <div className="bg-card p-4">
            <p className="text-xs text-muted-foreground">Drift share</p>
            <p className="tabular mt-1 text-xl font-semibold">{formatPercent(r.drift_share, 0)}</p>
            <p className="text-[11px] text-muted-foreground">
              threshold {formatPercent(r.thresholds.drift_share, 0)}
            </p>
          </div>
          <div className="bg-card p-4">
            <p className="text-xs text-muted-foreground">Drifted features</p>
            <p className="tabular mt-1 text-xl font-semibold">
              {r.n_drifted}{" "}
              <span className="text-sm font-normal text-muted-foreground">/ {r.n_features}</span>
            </p>
          </div>
          <div className="bg-card p-4">
            <p className="text-xs text-muted-foreground">Rows compared</p>
            <p className="tabular mt-1 text-xl font-semibold">{formatNumber(r.n_current)}</p>
            <p className="text-[11px] text-muted-foreground">
              vs {formatNumber(r.n_reference)} reference rows
            </p>
          </div>
          <div className="bg-card p-4">
            <p className="text-xs text-muted-foreground">Feature rule</p>
            <p className="mt-1 text-[12px] leading-snug">
              PSI ≥ {r.thresholds.psi}, or KS p &lt; {r.thresholds.ks_pvalue} with PSI ≥{" "}
              {r.thresholds.psi_min_for_ks}
            </p>
          </div>
        </div>
      </Card>

      <InsightNotes target={{ kind: "drift_report", id: r.id }} className="mb-4" />

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Segmented
          label="Features to show"
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: `All features (${r.features.length})` },
            { value: "drifted", label: `Drifted (${r.n_drifted})` },
          ]}
        />
        <Legend
          className="ml-auto"
          items={[
            { label: "Reference", color: "color-mix(in oklch, var(--chart-6) 55%, transparent)" },
            { label: "Current window", color: "var(--chart-2)" },
          ]}
        />
      </div>

      {shown.length ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {shown.map((f) => (
            <FeatureDriftCard key={f.feature} f={f} thresholds={r.thresholds} />
          ))}
        </div>
      ) : (
        <Card className="p-10 text-center text-[13px] text-muted-foreground">
          No feature drifted in this window.
        </Card>
      )}

      {r.prediction_drift && (
        <section className="mt-8">
          <h2 className="text-sm font-semibold">Prediction drift</h2>
          <p className="mb-3 text-[13px] text-muted-foreground">
            Distribution of predicted classes in the window versus the reference — an early signal
            when ground-truth labels arrive late.
          </p>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            <FeatureDriftCard
              f={r.prediction_drift}
              thresholds={r.thresholds}
              categories={model.data?.class_names}
            />
            <Card className="md:col-span-1 xl:col-span-2">
              <CardHeader>
                <div>
                  <CardTitle>How to read this report</CardTitle>
                  <CardDescription>
                    Driftwise flags a feature when its distribution moved meaningfully, not just
                    measurably.
                  </CardDescription>
                </div>
              </CardHeader>
              <CardContent className="space-y-2 text-[13px] leading-relaxed text-muted-foreground">
                <p>
                  <span className="font-medium text-foreground">PSI</span> measures how much
                  probability mass moved between bins of the reference distribution. It is stable
                  for large samples, so it is the primary signal.
                </p>
                <p>
                  <span className="font-medium text-foreground">KS</span> is a statistical test;
                  with thousands of rows it calls tiny shifts significant, so it only counts when
                  PSI also shows at least a moderate shift ({r.thresholds.psi_min_for_ks}).
                </p>
                <p>
                  When {formatPercent(r.thresholds.drift_share, 0)} or more of the features drift,
                  the dataset is flagged and — if the model&apos;s policy enables it — a retrain on
                  labelled production data starts automatically.
                </p>
              </CardContent>
            </Card>
          </div>
        </section>
      )}
    </>
  );
}
