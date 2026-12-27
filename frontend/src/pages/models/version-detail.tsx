import {
  ArrowUpRight,
  Crown,
  FileText,
  GitCompareArrows,
  GitBranch,
  RotateCcw,
} from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { ImportanceBars } from "@/components/charts/importance-bars";
import { formatActor } from "@/components/common/event-item";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { LineageView } from "@/components/lineage/lineage-view";
import { GateDecisionCard } from "@/components/models/gate-decision";
import { ShadowPanel } from "@/components/models/shadow-panel";
import { PromoteDialog, RollbackDialog } from "@/components/models/promote-dialogs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CopyButton } from "@/components/ui/code-block";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import { useEvents, useJobs, useModel, useVersion, useVersions } from "@/lib/api/hooks";
import { displayReason } from "@/lib/domain";
import {
  formatDateTime,
  formatMetric,
  formatNumber,
  humanizeAlgorithm,
  humanizeJobType,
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
  const jobs = useJobs({ model: name, status: "succeeded", limit: 200 });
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
  // The gate's own verdict lives in the training job's result; `v.reason` is overwritten by a
  // manual promotion, so the two are shown separately (review R-37).
  const gateJob = (jobs.data?.items ?? []).find(
    (j) => j.result?.version === v.version && !!j.result.decision,
  );
  const decision = gateJob?.result?.decision;
  const reason = displayReason(v.reason);
  const promotedByGate =
    !!v.promoted_at && (!!v.reason?.startsWith("auto:") || reason === decision?.message);
  // Anything that isn't the gate's own message: a manual reason, or the only record we have.
  const note = reason && reason !== decision?.message ? reason : null;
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
          <IfFeature feature="model_cards">
            <Button variant="secondary" size="sm" asChild>
              <Link to={`/models/${name}/versions/${v.version}/card`}>
                <FileText /> Model card
              </Link>
            </Button>
          </IfFeature>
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

      {decision && gateJob && (
        <div className="mb-4">
          <GateDecisionCard
            decision={decision}
            outcome={
              gateJob.result?.promoted
                ? "Promoted"
                : decision.promote
                  ? "Passed the gate"
                  : decision.reason === "shadow_not_passed"
                    ? v.status === "rejected"
                      ? "Rejected after its shadow test"
                      : v.promoted_at
                        ? "Promoted after its shadow test"
                        : "Waiting for its shadow test"
                    : "Rejected"
            }
            action={
              <Button variant="ghost" size="xs" asChild>
                <Link to={`/jobs/${gateJob.id}`}>
                  {humanizeJobType(gateJob.type)} #{gateJob.id} <ArrowUpRight />
                </Link>
              </Button>
            }
          />
        </div>
      )}

      {model.data && (
        <IfFeature feature="shadow">
          <div className="mb-4">
            <ShadowPanel model={model.data} version={v.version} />
          </div>
        </IfFeature>
      )}

      {(v.promoted_at || (!decision && v.reason)) && (
        <Card className="mb-4 flex gap-3 p-4">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-brand">
            <Crown className="size-4" aria-hidden />
          </span>
          <div className="min-w-0">
            <p className="text-[13px] font-medium">{v.promoted_at ? "Promotion" : "Decision"}</p>
            {v.promoted_at && (
              <p className="text-[13px] text-muted-foreground">
                Promoted {formatDateTime(v.promoted_at)} by {formatActor(v.promoted_by)}
                {promotedByGate ? " after passing the gate." : "."}
              </p>
            )}
            {note && (
              <p className="mt-1 text-[13px]">
                <span className="text-muted-foreground">
                  {v.promoted_at && !promotedByGate ? "Reason given: " : "Note: "}
                </span>
                {note}
              </p>
            )}
          </div>
        </Card>
      )}

      <IfFeature feature="lineage">
        <Card className="mb-4">
          <CardHeader>
            <div>
              <CardTitle>Lineage</CardTitle>
              <CardDescription>
                From the data and the job that made v{v.version} to the predictions it served and
                the drift reports about them
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <LineageView model={name} version={v.version} />
          </CardContent>
        </Card>
      </IfFeature>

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

      <div className="mt-4 grid items-start gap-4 lg:grid-cols-2">
        <div className="grid gap-4">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Training data</CardTitle>
                <CardDescription>Where this version came from</CardDescription>
              </div>
            </CardHeader>
            <CardContent className="space-y-3 text-[13px]">
              <div className="flex items-center justify-between gap-3">
                <span className="text-muted-foreground">MLflow run</span>
                {v.run_id ? (
                  <span className="flex items-center gap-1">
                    <IfFeature
                      feature="experiments"
                      fallback={<span className="font-mono text-xs">{v.run_id.slice(0, 12)}…</span>}
                    >
                      <Link
                        to={`/runs/${v.run_id}`}
                        className="font-mono text-xs text-brand hover:underline"
                      >
                        {v.run_id.slice(0, 12)}…
                      </Link>
                    </IfFeature>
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
