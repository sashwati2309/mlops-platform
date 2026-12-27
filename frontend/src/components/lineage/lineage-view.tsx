import {
  ArrowRight,
  Brain,
  Database,
  FlaskConical,
  GitBranch,
  List,
  Radar,
  Tags,
  Workflow,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Segmented } from "@/components/ui/segmented";
import { Skeleton } from "@/components/ui/skeleton";
import { useFeature, useLineage } from "@/lib/api/hooks";
import type { LineageGraph, LineageNode, LineageNodeKind } from "@/lib/api/types";
import { formatNumber, humanizeAlgorithm } from "@/lib/format";
import { buildLanes, LANE_STEPS, statusLabel, statusTone, type LineageLane } from "@/lib/lineage";
import { cn } from "@/lib/utils";

const ICON: Record<LineageNodeKind, LucideIcon> = {
  dataset: Database,
  feedback: Tags,
  job: Workflow,
  run: FlaskConical,
  version: Brain,
  predictions: Zap,
  drift_report: Radar,
};

function detail(node: LineageNode): string | null {
  const d = node.details as Record<string, unknown>;
  switch (node.kind) {
    case "dataset":
    case "feedback":
      return d.rows != null ? `${formatNumber(Number(d.rows))} rows` : null;
    case "version":
      return d.algorithm ? humanizeAlgorithm(String(d.algorithm)) : null;
    case "predictions":
      return d.labelled ? `${formatNumber(Number(d.labelled))} labelled` : null;
    case "drift_report":
      return d.drift_share != null ? `${Math.round(Number(d.drift_share) * 100)}% drifted` : null;
    case "job":
      return d.data_checks ? `Data checks ${String(d.data_checks)}` : null;
    default:
      return null;
  }
}

function NodeLink({ node, className }: { node: LineageNode; className?: string }) {
  const experiments = useFeature("experiments") !== false;
  const linkable = node.link && (node.kind !== "run" || experiments);
  return linkable ? (
    <Link to={node.link!} className={cn("font-medium text-brand hover:underline", className)}>
      {node.label}
    </Link>
  ) : (
    <span className={cn("font-medium", className)}>{node.label}</span>
  );
}

function NodeBox({ node }: { node: LineageNode }) {
  const Icon = ICON[node.kind];
  const status = statusLabel(node);
  const extra = detail(node);
  return (
    <div className="min-w-0 rounded-lg border border-border bg-card px-3 py-2 text-[13px] shadow-xs">
      <div className="flex min-w-0 items-center gap-1.5">
        <Icon className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        <NodeLink node={node} className="truncate" />
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        {status && <Badge variant={statusTone(node)}>{status}</Badge>}
        {extra && <span>{extra}</span>}
        {node.timestamp && <TimeAgo value={node.timestamp} />}
      </div>
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return <p className="px-1 py-2 text-xs text-muted-foreground">{text}</p>;
}

function cells(lane: LineageLane): Record<(typeof LANE_STEPS)[number]["key"], React.ReactNode> {
  return {
    data: lane.data.length ? (
      lane.data.map((n) => <NodeBox key={n.id} node={n} />)
    ) : (
      <Empty text="Not recorded" />
    ),
    job: lane.job ? (
      <>
        <NodeBox node={lane.job} />
        {lane.triggeredBy && (
          <p className="px-1 text-xs text-muted-foreground">
            Started by <NodeLink node={lane.triggeredBy} />
          </p>
        )}
      </>
    ) : (
      <Empty text="Not recorded" />
    ),
    run: lane.run ? <NodeBox node={lane.run} /> : <Empty text="Not recorded" />,
    version: <NodeBox node={lane.version} />,
    predictions: lane.predictions ? (
      <NodeBox node={lane.predictions} />
    ) : (
      <Empty text="None served yet" />
    ),
    reports: lane.reports.length ? (
      lane.reports.map((n) => <NodeBox key={n.id} node={n} />)
    ) : (
      <Empty text="No drift checks yet" />
    ),
  };
}

/** Wide screens: one row of boxes per version, joined by arrows. */
function GraphView({ lanes }: { lanes: LineageLane[] }) {
  return (
    <div className="overflow-x-auto">
      <p className="sr-only">
        One row per version, from its data to its drift reports. The List view reads more easily
        with a screen reader.
      </p>
      <div className="grid min-w-[900px] grid-cols-[repeat(6,minmax(0,1fr))] gap-x-6 gap-y-4">
        {LANE_STEPS.map((s) => (
          <p key={s.key} className="text-xs font-medium text-muted-foreground">
            {s.label}
          </p>
        ))}
        {lanes.map((lane) => {
          const c = cells(lane);
          return LANE_STEPS.map((s, i) => (
            <div
              key={`${lane.version.id}-${s.key}`}
              data-lane={lane.version.id}
              className="relative flex min-w-0 flex-col gap-1.5"
            >
              {c[s.key]}
              {i < LANE_STEPS.length - 1 && (
                <ArrowRight
                  className="absolute top-4 -right-5 size-4 text-muted-foreground/60"
                  aria-hidden
                />
              )}
            </div>
          ));
        })}
      </div>
    </div>
  );
}

function ListItem({ label, nodes, empty }: { label: string; nodes: LineageNode[]; empty: string }) {
  return (
    <li className="flex flex-col gap-0.5 sm:flex-row sm:gap-3">
      <span className="w-32 shrink-0 text-xs text-muted-foreground">{label}</span>
      {nodes.length ? (
        <span className="flex min-w-0 flex-col gap-0.5">
          {nodes.map((n) => {
            const extra = [statusLabel(n), detail(n)].filter(Boolean).join(" · ");
            return (
              <span key={n.id} className="text-[13px]">
                <NodeLink node={n} />
                {extra && <span className="text-muted-foreground"> — {extra}</span>}
                {n.timestamp && (
                  <span className="text-muted-foreground">
                    {" "}
                    · <TimeAgo value={n.timestamp} />
                  </span>
                )}
              </span>
            );
          })}
        </span>
      ) : (
        <span className="text-[13px] text-muted-foreground">{empty}</span>
      )}
    </li>
  );
}

/** Phones and screen readers: the same lanes as ordered lists. */
function ListView({ lanes }: { lanes: LineageLane[] }) {
  return (
    <div className="space-y-5">
      {lanes.map((lane) => (
        <section key={lane.version.id} aria-label={`Lineage of ${lane.version.label}`}>
          {lanes.length > 1 && (
            <h3 className="mb-2 flex items-center gap-1.5 text-[13px] font-semibold">
              <GitBranch className="size-3.5 text-muted-foreground" aria-hidden />
              {lane.version.label}
            </h3>
          )}
          <ol className="space-y-2 border-l border-border pl-4">
            <ListItem label="Data" nodes={lane.data} empty="Not recorded" />
            <ListItem
              label="Training job"
              nodes={[lane.job, lane.triggeredBy].filter((n): n is LineageNode => !!n)}
              empty="Not recorded"
            />
            <ListItem label="MLflow run" nodes={lane.run ? [lane.run] : []} empty="Not recorded" />
            <ListItem label="Version" nodes={[lane.version]} empty="" />
            <ListItem
              label="Predictions"
              nodes={lane.predictions ? [lane.predictions] : []}
              empty="None served yet"
            />
            <ListItem label="Drift reports" nodes={lane.reports} empty="No drift checks yet" />
          </ol>
        </section>
      ))}
    </div>
  );
}

export function LineageGraphView({
  graph,
  className,
}: {
  graph: LineageGraph;
  className?: string;
}) {
  // `null` follows the screen: boxes from md up, the list below.
  const [view, setView] = useState<"graph" | "list" | null>(null);
  const lanes = buildLanes(graph);
  if (!lanes.length)
    return <p className="text-[13px] text-muted-foreground">No versions to trace yet.</p>;
  return (
    <div className={className}>
      <div className="mb-3 hidden justify-end md:flex">
        <Segmented
          label="Lineage view"
          size="xs"
          value={view ?? "graph"}
          onChange={setView}
          options={[
            { value: "graph", label: "Boxes", icon: <Workflow aria-hidden /> },
            { value: "list", label: "List", icon: <List aria-hidden /> },
          ]}
        />
      </div>
      {/* Exactly one of the two is displayed, so nothing is read twice. */}
      <div
        className={cn(view === "list" ? "hidden" : view === "graph" ? "block" : "hidden md:block")}
      >
        <GraphView lanes={lanes} />
      </div>
      <div className={cn(view === "list" ? "block" : view === "graph" ? "hidden" : "md:hidden")}>
        <ListView lanes={lanes} />
      </div>
      {graph.truncated && (
        <p className="mt-3 text-xs text-muted-foreground">Showing the newest 20 versions.</p>
      )}
    </div>
  );
}

/** Loads and shows the lineage of a model, or of one version. */
export function LineageView({ model, version }: { model: string; version?: number }) {
  const lineage = useLineage(model, version);
  if (lineage.isError)
    return <ErrorState error={lineage.error} onRetry={() => lineage.refetch()} />;
  if (lineage.isPending)
    return (
      <div className="grid gap-3 md:grid-cols-6">
        {Array.from({ length: 6 }, (_, i) => (
          <Skeleton key={i} className="h-14 rounded-lg" />
        ))}
      </div>
    );
  return <LineageGraphView graph={lineage.data} />;
}
