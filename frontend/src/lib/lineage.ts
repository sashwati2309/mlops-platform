/**
 * Turns the lineage graph of the API (`GET /models/{name}/lineage`) into one lane per version:
 * data → training job → MLflow run → version → predictions → drift reports. The console draws
 * lanes as a row of linked boxes on wide screens and as an ordered list on phones and for
 * screen readers; both read the same lanes, so they never disagree.
 */
import type { LineageGraph, LineageNode } from "@/lib/api/types";

export interface LineageLane {
  version: LineageNode;
  /** The reference dataset and the labelled predictions it was trained on. */
  data: LineageNode[];
  job: LineageNode | null;
  /** A drift report that started the job. */
  triggeredBy: LineageNode | null;
  run: LineageNode | null;
  predictions: LineageNode | null;
  reports: LineageNode[];
}

export const LANE_STEPS = [
  { key: "data", label: "Data" },
  { key: "job", label: "Training job" },
  { key: "run", label: "MLflow run" },
  { key: "version", label: "Version" },
  { key: "predictions", label: "Predictions" },
  { key: "reports", label: "Drift reports" },
] as const;

function versionNumber(node: LineageNode): number {
  return Number(node.id.split(":")[1] ?? 0);
}

/** Lanes, newest version first. Nodes the graph does not reach from a version are left out. */
export function buildLanes(graph: LineageGraph): LineageLane[] {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const into = (id: string, kind?: string) =>
    graph.edges.filter((e) => e.target === id && (!kind || e.kind === kind));
  const out = (id: string, kind?: string) =>
    graph.edges.filter((e) => e.source === id && (!kind || e.kind === kind));
  const pick = (ids: string[]) =>
    ids.map((id) => byId.get(id)).filter((n): n is LineageNode => !!n);

  return graph.nodes
    .filter((n) => n.kind === "version")
    .sort((a, b) => versionNumber(b) - versionNumber(a))
    .map((version) => {
      const run = pick(into(version.id, "registered").map((e) => e.source))[0] ?? null;
      const producedBy = run ?? version;
      const job =
        pick(into(producedBy.id).map((e) => e.source)).find((n) => n.kind === "job") ?? null;
      const trainedFrom = job ?? producedBy;
      const data = pick(into(trainedFrom.id, "trained").map((e) => e.source));
      const triggeredBy = job
        ? (pick(into(job.id, "triggered").map((e) => e.source))[0] ?? null)
        : null;
      const predictions = pick(out(version.id, "served").map((e) => e.target))[0] ?? null;
      const reports = pick(out((predictions ?? version).id, "checked").map((e) => e.target));
      return { version, data, job, triggeredBy, run, predictions, reports };
    });
}

/** Words for a node's status, as the console shows it. */
export function statusLabel(node: LineageNode): string | null {
  const s = node.status;
  if (!s) return null;
  if (node.kind === "drift_report") return s === "drift" ? "Drift" : "No drift";
  if (node.kind === "dataset")
    return s === "deleted"
      ? "Deleted"
      : s === "passed"
        ? "Checks passed"
        : s === "warning"
          ? "Check warnings"
          : s === "failed"
            ? "Checks failed"
            : s;
  return s.charAt(0).toUpperCase() + s.slice(1).replace(/_/g, " ");
}

export type StatusTone = "neutral" | "success" | "warning" | "danger" | "info" | "brand";

export function statusTone(node: LineageNode): StatusTone {
  switch (node.status) {
    case "champion":
      return "brand";
    case "challenger":
      return "info";
    case "succeeded":
    case "passed":
    case "no_drift":
      return "success";
    case "warning":
    case "drift":
      return "warning";
    case "failed":
    case "rejected":
    case "deleted":
      return "danger";
    default:
      return "neutral";
  }
}
