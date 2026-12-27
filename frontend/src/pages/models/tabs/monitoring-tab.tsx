import { ArrowRight, Info, Radar } from "lucide-react";
import { Link, useNavigate } from "react-router";
import { DriftShareChart } from "@/components/charts/drift-share-chart";
import { Heatmap } from "@/components/charts/heatmap";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import { AccuracyCard } from "@/components/models/accuracy-card";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { DataTable, type Column } from "@/components/ui/data-table";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { useDriftReport, useDriftReports, useDriftTimeline } from "@/lib/api/hooks";
import type { DriftReportSummary, ModelDetail } from "@/lib/api/types";
import {
  formatDate,
  formatDateTime,
  formatNumber,
  formatPercent,
  formatWindow,
} from "@/lib/format";

export function MonitoringTab({
  model,
  onRunCheck,
  running,
}: {
  model: ModelDetail;
  onRunCheck: () => void;
  running: boolean;
}) {
  const navigate = useNavigate();
  const timeline = useDriftTimeline(model.name, 14);
  const reports = useDriftReports(model.name, 60);
  const latestId = reports.data?.[0]?.id;
  const latest = useDriftReport(latestId);
  const policy = model.policy;

  if (timeline.isError)
    return <ErrorState error={timeline.error} onRetry={() => timeline.refetch()} back={null} />;

  const points = timeline.data ?? [];
  const features = model.schema.features.map((f) => f.name);
  // Order heatmap rows by peak PSI so the story is at the top.
  const peak = (f: string) => Math.max(0, ...points.map((p) => p.features[f] ?? 0));
  const rows = [...features].sort((a, b) => peak(b) - peak(a)).slice(0, 16);

  const reportColumns: Column<DriftReportSummary>[] = [
    { id: "id", header: "Report", cell: (r) => <span className="font-mono">#{r.id}</span> },
    {
      id: "created",
      header: "Checked",
      sortValue: (r) => r.created_at,
      cell: (r) => (
        <span title={formatDateTime(r.created_at)}>
          <TimeAgo value={r.created_at} />
        </span>
      ),
    },
    {
      id: "window",
      header: "Window",
      cell: (r) => (
        <span className="text-muted-foreground">{formatWindow(r.window_start, r.window_end)}</span>
      ),
    },
    { id: "rows", header: "Rows", align: "right", cell: (r) => formatNumber(r.n_current) },
    {
      id: "drifted",
      header: "Drifted",
      align: "right",
      sortValue: (r) => r.n_drifted,
      cell: (r) => `${r.n_drifted}/${r.n_features}`,
    },
    {
      id: "share",
      header: "Share",
      align: "right",
      sortValue: (r) => r.drift_share,
      cell: (r) => formatPercent(r.drift_share, 0),
    },
    {
      id: "status",
      header: "Result",
      cell: (r) => (
        <StatusBadge
          status={r.dataset_drift ? "drifting" : r.n_drifted > 0 ? "warning" : "healthy"}
          label={r.dataset_drift ? "Dataset drift" : r.n_drifted > 0 ? "Feature drift" : "No drift"}
        />
      ),
    },
  ];

  const lr = latest.data;
  const topFeatures = lr ? [...lr.features].sort((a, b) => b.psi - a.psi).slice(0, 5) : [];

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Drift share · 14 days</CardTitle>
              <CardDescription>
                Share of features flagged as drifted by each scheduled check. Click a point to open
                its report.
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {timeline.isPending ? (
              <Skeleton className="h-[200px]" />
            ) : points.length ? (
              <DriftShareChart
                data={points}
                threshold={policy.drift_share_threshold}
                onSelect={(id) => navigate(`/monitoring/reports/${id}`)}
              />
            ) : (
              <EmptyState
                compact
                icon={Radar}
                title="No drift checks yet"
                description="Checks run on the policy schedule, or launch one now."
              />
            )}
          </CardContent>
        </Card>
        <Card className="flex flex-col">
          <CardHeader>
            <div>
              <CardTitle>Latest check</CardTitle>
              <CardDescription>
                {lr ? (
                  <>
                    Report #{lr.id} · <TimeAgo value={lr.created_at} />
                  </>
                ) : (
                  "—"
                )}
              </CardDescription>
            </div>
            {!model.archived_at && (
              <PermissionGate capability="train">
                <Button size="xs" variant="secondary" onClick={onRunCheck} loading={running}>
                  <Radar /> Run now
                </Button>
              </PermissionGate>
            )}
          </CardHeader>
          <CardContent className="flex flex-1 flex-col">
            {reports.isPending || (latest.isPending && latestId) ? (
              <Skeleton className="h-40" />
            ) : lr ? (
              <>
                <div className="flex items-center gap-3">
                  <StatusBadge
                    status={lr.dataset_drift ? "drifting" : lr.n_drifted ? "warning" : "healthy"}
                    label={
                      lr.dataset_drift
                        ? "Dataset drift"
                        : lr.n_drifted
                          ? "Feature drift"
                          : "No drift"
                    }
                  />
                  <span className="tabular text-[13px] text-muted-foreground">
                    {lr.n_drifted}/{lr.n_features} features · {formatNumber(lr.n_current)} rows
                  </span>
                </div>
                <p className="mt-4 mb-2 flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                  Highest PSI
                  <Tooltip
                    content={`Population Stability Index. A feature drifts when PSI ≥ ${policy.psi_threshold}, or when the KS test p-value < ${policy.ks_pvalue_threshold} and PSI ≥ 0.1.`}
                  >
                    <Info className="size-3" aria-label="About PSI" />
                  </Tooltip>
                </p>
                <ul className="space-y-1.5">
                  {topFeatures.map((f) => (
                    <li key={f.feature} className="flex items-center gap-2 text-[13px]">
                      <span className="min-w-0 flex-1 truncate font-mono text-xs">{f.feature}</span>
                      {f.drifted && <Badge variant="danger">drifted</Badge>}
                      <span className="tabular w-12 text-right">{f.psi.toFixed(3)}</span>
                    </li>
                  ))}
                </ul>
                <Button variant="ghost" size="xs" asChild className="mt-auto self-start pt-3">
                  <Link to={`/monitoring/reports/${lr.id}`}>
                    Open full report <ArrowRight />
                  </Link>
                </Button>
              </>
            ) : (
              <EmptyState compact title="No reports yet" />
            )}
          </CardContent>
        </Card>
      </div>

      <IfFeature feature="accuracy_alerts">
        <AccuracyCard model={model} />
      </IfFeature>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Feature drift heatmap</CardTitle>
            <CardDescription>
              PSI per feature for every check over the last 14 days. Darker = larger shift from the
              reference data.
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          {timeline.isPending ? (
            <Skeleton className="h-48" />
          ) : points.length ? (
            <Heatmap
              label="Feature by time drift heatmap"
              rows={rows}
              columns={points.map((p) => p.created_at)}
              values={rows.map((f) => points.map((p) => p.features[f] ?? null))}
              max={Math.max(0.5, policy.psi_threshold * 2.5)}
              threshold={policy.psi_threshold}
              formatValue={(v) => `PSI ${v.toFixed(2)}`}
              formatColumn={(c) => formatDate(c, "MMM d")}
              columnLabelEvery={Math.max(1, Math.round(points.length / 7))}
              onCellClick={(_r, c) => navigate(`/monitoring/reports/${points[c]!.report_id}`)}
              rowLabelWidth={model.n_features > 10 ? 190 : 120}
            />
          ) : (
            <EmptyState compact title="Nothing to show yet" />
          )}
          {features.length > rows.length && (
            <p className="mt-2 text-xs text-muted-foreground">
              Showing the {rows.length} features with the highest PSI of {features.length}.
            </p>
          )}
        </CardContent>
      </Card>

      <Card className="overflow-hidden">
        <CardHeader className="pb-3">
          <div>
            <CardTitle>Drift reports</CardTitle>
            <CardDescription>
              Every check is stored with full per-feature statistics
            </CardDescription>
          </div>
        </CardHeader>
        <DataTable
          data={reports.data}
          loading={reports.isPending}
          columns={reportColumns}
          getRowId={(r) => String(r.id)}
          onRowClick={(r) => navigate(`/monitoring/reports/${r.id}`)}
          pageSize={8}
          caption="Drift reports"
        />
      </Card>
    </div>
  );
}
