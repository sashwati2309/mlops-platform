import type { UseQueryResult } from "@tanstack/react-query";
import { Crown, GitCompareArrows, History, List, RotateCcw, Rows3 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { MetricDelta } from "@/components/common/metric-delta";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { formatActor } from "@/components/common/event-item";
import { PromoteDialog, RollbackDialog } from "@/components/models/promote-dialogs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { DataTable, type Column } from "@/components/ui/data-table";
import { EmptyState } from "@/components/ui/empty-state";
import { Segmented } from "@/components/ui/segmented";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import type { ModelDetail, ModelVersion } from "@/lib/api/types";
import { displayReason } from "@/lib/domain";
import {
  formatDateTime,
  formatNumber,
  formatPercent,
  humanizeAlgorithm,
  humanizeTrigger,
} from "@/lib/format";
import { cn } from "@/lib/utils";

function aliasBadges(v: ModelVersion) {
  return (
    <span className="flex flex-wrap gap-1">
      {v.aliases.includes("champion") ? (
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
    </span>
  );
}

export function VersionsTab({
  model,
  versions,
}: {
  model: ModelDetail;
  versions: UseQueryResult<ModelVersion[]>;
}) {
  const navigate = useNavigate();
  const [view, setView] = useState<"timeline" | "table">("timeline");
  const [selected, setSelected] = useState<number[]>([]);
  const [promoteTarget, setPromoteTarget] = useState<ModelVersion | null>(null);
  const [rollbackTarget, setRollbackTarget] = useState<ModelVersion | null>(null);

  if (versions.isError)
    return <ErrorState error={versions.error} onRetry={() => versions.refetch()} back={null} />;
  if (versions.isPending) return <Skeleton className="h-96 rounded-xl" />;
  const list = versions.data;
  if (!list.length)
    return (
      <Card>
        <EmptyState
          icon={History}
          title="No versions yet"
          description="Launch a training job to create the first version."
        />
      </Card>
    );

  const champion = list.find((v) => v.aliases.includes("champion")) ?? null;
  const toggle = (v: number) =>
    setSelected((s) =>
      s.includes(v) ? s.filter((x) => x !== v) : s.length >= 3 ? [...s.slice(1), v] : [...s, v],
    );
  const prevOf = (v: ModelVersion) =>
    list.find((x) => x.version < v.version && x.status !== "rejected");

  const actions = (v: ModelVersion) =>
    model.archived_at ? null : (
      <div className="flex items-center gap-1">
        {!v.aliases.includes("champion") && v.aliases.includes("previous") && champion && (
          <PermissionGate capability="promote">
            <Button
              size="xs"
              variant="ghost"
              onClick={(e) => {
                e.stopPropagation();
                setRollbackTarget(v);
              }}
            >
              <RotateCcw /> Roll back
            </Button>
          </PermissionGate>
        )}
        {!v.aliases.includes("champion") && !v.aliases.includes("previous") && (
          <PermissionGate capability="promote">
            <Button
              size="xs"
              variant={v.aliases.includes("challenger") ? "primary" : "ghost"}
              onClick={(e) => {
                e.stopPropagation();
                setPromoteTarget(v);
              }}
            >
              <Crown /> Promote
            </Button>
          </PermissionGate>
        )}
      </div>
    );

  const columns: Column<ModelVersion>[] = [
    {
      id: "select",
      header: <span className="sr-only">Select for comparison</span>,
      cell: (v) => (
        <Checkbox
          aria-label={`Select v${v.version} for comparison`}
          checked={selected.includes(v.version)}
          onCheckedChange={() => toggle(v.version)}
          onClick={(e) => e.stopPropagation()}
        />
      ),
    },
    {
      id: "version",
      header: "Version",
      sortValue: (v) => v.version,
      cell: (v) => <span className="font-mono font-medium">v{v.version}</span>,
    },
    { id: "status", header: "Status", cell: aliasBadges },
    { id: "algorithm", header: "Algorithm", cell: (v) => humanizeAlgorithm(v.algorithm) },
    {
      id: "accuracy",
      header: "Accuracy",
      align: "right",
      sortValue: (v) => v.metrics.accuracy,
      cell: (v) => formatPercent(v.metrics.accuracy),
    },
    {
      id: "f1",
      wide: true,
      header: "F1",
      align: "right",
      sortValue: (v) => v.metrics.f1_macro,
      cell: (v) => formatPercent(v.metrics.f1_macro),
    },
    {
      id: "rows",
      wide: true,
      header: "Training rows",
      align: "right",
      sortValue: (v) => v.n_train,
      cell: (v) => formatNumber(v.n_train),
    },
    {
      id: "trigger",
      wide: true,
      header: "Trigger",
      cell: (v) => (
        <Badge variant={v.trigger === "drift" ? "warning" : "neutral"}>
          {humanizeTrigger(v.trigger)}
        </Badge>
      ),
    },
    {
      id: "created",
      wide: true,
      header: "Created",
      sortValue: (v) => v.created_at,
      cell: (v) => <TimeAgo value={v.created_at} className="text-muted-foreground" />,
    },
    { id: "actions", header: <span className="sr-only">Actions</span>, cell: actions },
  ];

  return (
    <>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Segmented
          label="Versions view"
          value={view}
          onChange={setView}
          options={[
            { value: "timeline", label: "Timeline", icon: <Rows3 /> },
            { value: "table", label: "Table", icon: <List /> },
          ]}
        />
        <p className="text-[13px] text-muted-foreground">
          {selected.length ? `${selected.length} selected` : "Select 2–3 versions to compare"}
        </p>
        <Button
          size="sm"
          variant="secondary"
          className="ml-auto"
          disabled={selected.length < 2}
          onClick={() =>
            navigate(
              `/models/${model.name}/compare?versions=${[...selected].sort((a, b) => a - b).join(",")}`,
            )
          }
        >
          <GitCompareArrows /> Compare{selected.length >= 2 ? ` ${selected.length}` : ""}
        </Button>
      </div>

      {view === "table" ? (
        <Card className="overflow-hidden">
          <DataTable
            data={list}
            columns={columns}
            getRowId={(v) => String(v.version)}
            onRowClick={(v) => navigate(`/models/${model.name}/versions/${v.version}`)}
            initialSort={{ id: "version", direction: "desc" }}
            caption="Model versions"
          />
        </Card>
      ) : (
        <ol className="relative space-y-3 before:absolute before:top-4 before:bottom-4 before:left-[19px] before:w-px before:bg-border">
          {list.map((v) => {
            const prev = prevOf(v);
            const isChamp = v.aliases.includes("champion");
            return (
              <li key={v.version} className="relative flex gap-3 sm:gap-4">
                <span
                  className={cn(
                    "z-10 flex size-10 shrink-0 items-center justify-center rounded-full border font-mono text-xs font-semibold ring-4 ring-background",
                    isChamp
                      ? "border-primary bg-primary text-primary-foreground"
                      : v.status === "rejected"
                        ? "border-danger/40 bg-danger-soft text-danger"
                        : "border-border-strong bg-card",
                  )}
                >
                  v{v.version}
                </span>
                <Card
                  className={cn(
                    "min-w-0 flex-1 cursor-pointer p-4 transition-colors hover:border-border-strong",
                    isChamp && "border-primary/40",
                  )}
                  onClick={() => navigate(`/models/${model.name}/versions/${v.version}`)}
                >
                  <div className="flex flex-col items-start gap-3 sm:flex-row">
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <Link
                          to={`/models/${model.name}/versions/${v.version}`}
                          onClick={(e) => e.stopPropagation()}
                          className="text-sm font-semibold hover:text-brand"
                        >
                          {humanizeAlgorithm(v.algorithm)}
                        </Link>
                        {aliasBadges(v)}
                        <Badge variant={v.trigger === "drift" ? "warning" : "neutral"}>
                          {humanizeTrigger(v.trigger)}
                        </Badge>
                      </div>
                      {v.reason && (
                        <p className="text-[13px] leading-relaxed text-muted-foreground">
                          {displayReason(v.reason)}
                        </p>
                      )}
                      <p className="text-xs text-muted-foreground">
                        Created <TimeAgo value={v.created_at} />
                        {v.promoted_at && (
                          <>
                            {" · "}promoted{" "}
                            <Tooltip content={formatDateTime(v.promoted_at)}>
                              <span>
                                <TimeAgo value={v.promoted_at} />
                              </span>
                            </Tooltip>{" "}
                            by {formatActor(v.promoted_by)}
                          </>
                        )}
                        {v.n_train !== null && (
                          <>
                            {" "}
                            · {formatNumber(v.n_train)} training rows
                            {v.n_production_rows
                              ? ` (${formatNumber(v.n_production_rows)} from production)`
                              : ""}
                          </>
                        )}
                      </p>
                    </div>
                    <div className="flex w-full items-start justify-between gap-4 max-sm:border-t max-sm:border-border max-sm:pt-3 sm:w-auto">
                      <div className="w-28 sm:text-right">
                        <p className="tabular text-lg font-semibold">
                          {formatPercent(v.metrics.accuracy)}
                        </p>
                        <p className="text-[11px] text-muted-foreground">
                          accuracy{" "}
                          {prev && (
                            <MetricDelta
                              metric="accuracy"
                              delta={(v.metrics.accuracy ?? 0) - (prev.metrics.accuracy ?? 0)}
                              className="ml-1 text-[11px]"
                            />
                          )}
                        </p>
                      </div>
                      <div
                        className="flex w-28 flex-col items-start gap-1.5"
                        onClick={(e) => e.stopPropagation()}
                        onKeyDown={(e) => e.stopPropagation()}
                        role="presentation"
                      >
                        <div className="flex items-center gap-1.5 px-2 text-xs text-muted-foreground">
                          <Checkbox
                            id={`cmp-${v.version}`}
                            checked={selected.includes(v.version)}
                            onCheckedChange={() => toggle(v.version)}
                            aria-label={`Select v${v.version} for comparison`}
                          />
                          <label htmlFor={`cmp-${v.version}`}>Compare</label>
                        </div>
                        {isChamp ? (
                          <span className="inline-flex h-7 items-center gap-1.5 px-2 text-xs text-success">
                            <span className="size-1.5 rounded-full bg-success" aria-hidden />
                            Serving
                          </span>
                        ) : (
                          actions(v)
                        )}
                      </div>
                    </div>
                  </div>
                </Card>
              </li>
            );
          })}
        </ol>
      )}
      <PromoteDialog
        modelName={model.name}
        version={promoteTarget}
        champion={champion}
        open={!!promoteTarget}
        onOpenChange={(o) => !o && setPromoteTarget(null)}
      />
      <RollbackDialog
        modelName={model.name}
        current={champion}
        target={rollbackTarget}
        open={!!rollbackTarget}
        onOpenChange={(o) => !o && setRollbackTarget(null)}
      />
    </>
  );
}
