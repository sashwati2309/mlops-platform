import { ArrowUpRight, Crown, GitCompareArrows, GitBranch, RotateCcw } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { ImportanceBars } from "@/components/charts/importance-bars";
import { formatActor } from "@/components/common/event-item";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { PromoteDialog, RollbackDialog } from "@/components/models/promote-dialogs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CopyButton } from "@/components/ui/code-block";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import { useEvents, useModel, useVersion, useVersions } from "@/lib/api/hooks";
import {
  formatDateTime,
  formatMetric,
  formatNumber,
  humanizeAlgorithm,
  humanizeTrigger,
  metricLabel,
} from "@/lib/format";

const METRIC_ORDER = [
  "accuracy",
  "f1_macro",
  "precision_macro",
  "recall_macro",
  "roc_auc_ovr",
  "log_loss",
];
const HIDDEN_PARAMS = new Set(["algorithm"]);

export default function VersionDetailPage() {
  const { name = "", version: vParam = "" } = useParams();
  const versionNumber = Number(vParam);
  const model = useModel(name);
  const versions = useVersions(name);
  const version = useVersion(name, versionNumber);
  const events = useEvents({ model: name, limit: 200 });
  const [promoteOpen, setPromoteOpen] = useState(false);
  const [rollbackOpen, setRollbackOpen] = useState(false);

  if (version.isError)
    return <ErrorState error={version.error} onRetry={() => version.refetch()} />;
  if (version.isPending)
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-28 w-full rounded-xl" />
        <div className="grid gap-4 lg:grid-cols-2">
          <Skeleton className="h-80 rounded-xl" />
          <Skeleton className="h-80 rounded-xl" />
        </div>
      </div>
    );

  const v = version.data;
  const list = versions.data ?? [];
  const listed = list.find((x) => x.version === v.version);
  const champion = list.find((x) => x.aliases.includes("champion")) ?? null;
  const isChampion = v.aliases.includes("champion");
  const trail = (events.data?.items ?? []).filter(
    (e) =>
      (e.payload as { version?: number } | null)?.version === v.version ||
      (e.payload as { to?: number } | null)?.to === v.version,
  );
  const metrics = [
    ...METRIC_ORDER.filter((m) => m in v.metrics),
    ...Object.keys(v.metrics).filter((m) => !METRIC_ORDER.includes(m)),
  ];

  return (
    <>
      <header className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="space-y-2">
          <p className="text-xs font-medium text-muted-foreground">
            <Link to={`/models/${name}`} className="hover:text-foreground">
              {model.data?.display_name ?? name}
            </Link>
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl font-semibold tracking-tight md:text-2xl">
              Version {v.version}
            </h1>
            {isChampion ? (
              <StatusBadge status="champion" />
            ) : v.aliases.includes("challenger") ? (
              <StatusBadge status="challenger" />
            ) : (
              <StatusBadge status={v.status} />
            )}
            {v.aliases.includes("previous") && (
              <Badge variant="outline" className="font-mono text-[10px]">
                @previous
              </Badge>
            )}
          </div>
          <p className="text-[13px] text-muted-foreground">
            {humanizeAlgorithm(v.algorithm)} · created <TimeAgo value={v.created_at} /> · trigger{" "}
            {humanizeTrigger(v.trigger).toLowerCase()}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {champion && !isChampion && (
            <Button variant="secondary" size="sm" asChild>
              <Link
                to={`/models/${name}/compare?versions=${Math.min(champion.version, v.version)},${Math.max(champion.version, v.version)}`}
              >
                <GitCompareArrows /> Compare with champion
              </Link>
            </Button>
          )}
          {listed && !isChampion && v.aliases.includes("previous") && (
            <PermissionGate capability="promote">
              <Button variant="secondary" size="sm" onClick={() => setRollbackOpen(true)}>
                <RotateCcw /> Roll back to v{v.version}
              </Button>
            </PermissionGate>
          )}
          {listed && !isChampion && !v.aliases.includes("previous") && (
            <PermissionGate capability="promote">
              <Button variant="primary" size="sm" onClick={() => setPromoteOpen(true)}>
                <Crown /> Promote to champion
              </Button>
            </PermissionGate>
          )}
        </div>
      </header>

      <Card className="mb-4">
        <dl className="grid grid-cols-2 divide-border sm:grid-cols-3 lg:grid-cols-6 lg:divide-x">
          {metrics.map((k, i) => (
            <div
              key={k}
              className={i >= 2 ? "border-t border-border p-4 sm:border-t-0 lg:border-t-0" : "p-4"}
            >
              <dt className="text-xs text-muted-foreground">{metricLabel(k)}</dt>
              <dd className="tabular mt-1 text-xl font-semibold tracking-tight">
                {formatMetric(k, v.metrics[k])}
              </dd>
            </div>
          ))}
        </dl>
      </Card>

      {v.reason && (
        <Card className="mb-4 flex gap-3 p-4">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-brand">
            <Crown className="size-4" aria-hidden />
          </span>
          <div>
            <p className="text-[13px] font-medium">Promotion decision</p>
            <p className="text-[13px] text-muted-foreground">{v.reason}</p>
            {v.promoted_at && (
              <p className="mt-1 text-xs text-muted-foreground">
                Promoted {formatDateTime(v.promoted_at)} by {formatActor(v.promoted_by)}
              </p>
            )}
          </div>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Confusion matrix</CardTitle>
              <CardDescription>
                Held-out split · rows are actual classes, columns are predictions
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <ConfusionMatrix matrix={v.confusion_matrix} classNames={v.class_names} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Feature importance</CardTitle>
              <CardDescription>
                {v.algorithm === "logistic_regression"
                  ? "Normalised absolute coefficients"
                  : "Impurity-based importance, normalised to 100%"}
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <ImportanceBars
              series={[{ label: `v${v.version}`, values: v.feature_importance }]}
              limit={12}
            />
          </CardContent>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Lineage</CardTitle>
              <CardDescription>Where this version came from</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-[13px]">
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted-foreground">MLflow run</span>
              {v.run_id ? (
                <span className="flex items-center gap-1">
                  <Link
                    to={`/runs/${v.run_id}`}
                    className="font-mono text-xs text-brand hover:underline"
                  >
                    {v.run_id.slice(0, 12)}…
                  </Link>
                  <CopyButton value={v.run_id} label="Copy run id" />
                </span>
              ) : (
                "—"
              )}
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted-foreground">Trigger</span>
              <Badge variant={v.trigger === "drift" ? "warning" : "neutral"}>
                {humanizeTrigger(v.trigger)}
              </Badge>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted-foreground">Training rows</span>
              <span className="tabular">{formatNumber(v.n_train)}</span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-muted-foreground">From production</span>
              <span className="tabular">{formatNumber(v.n_production_rows)}</span>
            </div>
            {v.n_train ? (
              <div>
                <div className="mb-1.5 flex justify-between text-[11px] text-muted-foreground">
                  <span>Reference data</span>
                  <span>Labelled production data</span>
                </div>
                <div className="flex h-2 overflow-hidden rounded-full bg-muted">
                  <div
                    className="bg-chart-6"
                    style={{
                      width: `${(1 - (v.n_production_rows ?? 0) / Math.max(1, v.n_train + Math.round(v.n_train / 4))) * 100}%`,
                    }}
                  />
                  <div className="bg-chart-2" style={{ flex: 1 }} />
                </div>
              </div>
            ) : null}
            <div className="flex items-center justify-between gap-3 border-t border-border pt-3">
              <span className="text-muted-foreground">Registered</span>
              <span>{formatDateTime(v.created_at)}</span>
            </div>
          </CardContent>
        </Card>

        <Card className="overflow-hidden">
          <CardHeader>
            <div>
              <CardTitle>Parameters</CardTitle>
              <CardDescription>Resolved hyper-parameters and data sizes</CardDescription>
            </div>
          </CardHeader>
          <Table>
            <TableBody>
              {Object.entries(v.params)
                .filter(([k]) => !HIDDEN_PARAMS.has(k))
                .map(([k, val]) => (
                  <TableRow key={k}>
                    <TableCell className="h-9 font-mono text-xs text-muted-foreground">
                      {k}
                    </TableCell>
                    <TableCell className="h-9 text-right font-mono text-xs">{val}</TableCell>
                  </TableRow>
                ))}
            </TableBody>
          </Table>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Promotion trail</CardTitle>
              <CardDescription>Gate decisions and alias moves for v{v.version}</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {trail.length ? (
              <ol className="space-y-3">
                {trail.map((e) => (
                  <li key={e.id} className="flex gap-3 text-[13px]">
                    <GitBranch
                      className="mt-0.5 size-3.5 shrink-0 text-muted-foreground"
                      aria-hidden
                    />
                    <div>
                      <p className="font-medium">{e.title}</p>
                      <p className="text-xs text-muted-foreground">
                        <TimeAgo value={e.created_at} /> · {formatActor(e.actor)}
                      </p>
                    </div>
                  </li>
                ))}
              </ol>
            ) : (
              <p className="text-[13px] text-muted-foreground">
                No promotion events recorded for this version.
              </p>
            )}
            <Link
              to={`/activity?model=${name}`}
              className="mt-4 inline-flex items-center gap-1 text-xs text-brand hover:underline"
            >
              Full activity log <ArrowUpRight className="size-3" />
            </Link>
          </CardContent>
        </Card>
      </div>

      {listed && (
        <PromoteDialog
          modelName={name}
          version={listed}
          champion={champion}
          open={promoteOpen}
          onOpenChange={setPromoteOpen}
        />
      )}
      {listed && (
        <RollbackDialog
          modelName={name}
          current={champion}
          target={listed}
          open={rollbackOpen}
          onOpenChange={setRollbackOpen}
        />
      )}
    </>
  );
}
