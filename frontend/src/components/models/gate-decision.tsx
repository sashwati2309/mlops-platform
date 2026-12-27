import { CheckCircle2, Ghost, ShieldAlert, ShieldX, XCircle } from "lucide-react";
import { MetricDelta } from "@/components/common/metric-delta";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { GuardrailCheck, PromotionDecision } from "@/lib/api/types";
import { formatDeltaPp, formatMetric, metricLabel } from "@/lib/format";
import { cn, isLowerBetter } from "@/lib/utils";

type Tone = "success" | "warning" | "danger" | "info";

/** Promotion-gate reason code → headline and tone (backend `core/promotion.py`). */
export const DECISION_COPY: Readonly<Record<string, { title: string; tone: Tone }>> = {
  no_champion: { title: "First version — promoted", tone: "success" },
  beats_champion: { title: "Beat the champion", tone: "success" },
  did_not_beat_champion: { title: "Did not beat the champion", tone: "warning" },
  guardrail_failed: { title: "Failed a guardrail", tone: "danger" },
  below_floor: { title: "Below the metric floor", tone: "danger" },
  metric_missing: { title: "Promotion metric missing", tone: "danger" },
  shadow_not_passed: { title: "Waiting for a shadow test", tone: "info" },
};

export function decisionCopy(reason: string): { title: string; tone: Tone } {
  return DECISION_COPY[reason] ?? { title: reason.replace(/_/g, " "), tone: "info" };
}

const isRatio = (metric: string) => !metric.includes("loss") && !metric.includes("error");

/** "≤ 0.050 higher" for losses, "≤ 1.0 pp lower" for ratios. */
export function formatTolerance(metric: string, tolerance: number): string {
  const amount = isRatio(metric)
    ? formatDeltaPp(tolerance).replace(/^[+±]/, "")
    : tolerance.toFixed(3);
  return `≤ ${amount} ${isLowerBetter(metric) ? "higher" : "lower"}`;
}

/** Secondary metrics the candidate must not regress on (W4 contract §7). */
export function GuardrailTable({ guardrails }: { guardrails: GuardrailCheck[] }) {
  return (
    <TableContainer className="rounded-lg border border-border">
      <Table>
        <caption className="sr-only">Guardrail checks</caption>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>Guardrail</TableHead>
            <TableHead className="text-right">Candidate</TableHead>
            <TableHead className="text-right">Champion</TableHead>
            <TableHead className="text-right">Change</TableHead>
            <TableHead className="text-right">Allowed regression</TableHead>
            <TableHead className="text-right">Result</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {guardrails.map((g) => (
            <TableRow key={g.metric}>
              <TableCell className="font-medium">{metricLabel(g.metric)}</TableCell>
              <TableCell className="tabular text-right">
                {formatMetric(g.metric, g.candidate)}
              </TableCell>
              <TableCell className="tabular text-right">
                {formatMetric(g.metric, g.champion)}
              </TableCell>
              <TableCell className="text-right">
                <MetricDelta
                  metric={g.metric}
                  delta={
                    g.candidate !== null && g.champion !== null ? g.candidate - g.champion : null
                  }
                />
              </TableCell>
              <TableCell className="tabular text-right text-muted-foreground">
                {formatTolerance(g.metric, g.tolerance)}
              </TableCell>
              <TableCell className="text-right">
                {g.passed ? (
                  <Badge variant="success" dot>
                    Passed
                  </Badge>
                ) : (
                  <Badge variant="danger" dot>
                    Failed
                  </Badge>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

/**
 * The promotion gate's verdict on a candidate: headline, the gate's own message, the primary metric
 * (the champion re-scored on the candidate's hold-out split) and any guardrail checks.
 */
export function GateDecisionCard({
  decision,
  outcome,
  action,
  footer,
}: {
  decision: PromotionDecision;
  /** "Promoted", "Awaiting review" or "Rejected"; omitted = derived from `decision.promote`. */
  outcome?: string;
  /** Header action, e.g. a link to the version or the job. */
  action?: React.ReactNode;
  footer?: React.ReactNode;
}) {
  const d = decision;
  const copy = decisionCopy(d.reason);
  const Icon = d.promote
    ? CheckCircle2
    : d.reason === "guardrail_failed"
      ? ShieldAlert
      : d.reason === "shadow_not_passed"
        ? Ghost
        : copy.tone === "danger"
          ? XCircle
          : ShieldX;
  const cells: [string, React.ReactNode, string?][] = [
    [`Candidate · ${metricLabel(d.metric)}`, formatMetric(d.metric, d.candidate_value)],
    [
      `Champion · ${metricLabel(d.metric)}`,
      d.champion_value === null ? "—" : formatMetric(d.metric, d.champion_value),
      d.champion_value === null ? undefined : "re-scored on this candidate's hold-out",
    ],
    ["Change", <MetricDelta key="d" metric={d.metric} delta={d.delta} className="text-sm" />],
    ["Outcome", outcome ?? (d.promote ? "Passed the gate" : "Rejected")],
  ];
  return (
    <Card>
      <CardHeader className="max-sm:flex-col">
        <div className="flex min-w-0 gap-3">
          <span
            className={cn(
              "flex size-9 shrink-0 items-center justify-center rounded-lg",
              d.promote
                ? "bg-success-soft text-success"
                : copy.tone === "danger"
                  ? "bg-danger-soft text-danger"
                  : copy.tone === "info"
                    ? "bg-info-soft text-info"
                    : "bg-warning-soft text-warning",
            )}
          >
            <Icon className="size-4" aria-hidden />
          </span>
          <div>
            <CardTitle>Promotion gate · {copy.title}</CardTitle>
            <CardDescription>{d.message}</CardDescription>
          </div>
        </div>
        {action}
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-border bg-border sm:grid-cols-4">
          {cells.map(([label, value, note]) => (
            <div key={label} className="bg-card p-3">
              <p className="text-[11px] text-muted-foreground">{label}</p>
              <p className="tabular mt-1 text-sm font-semibold">{value}</p>
              {note && <p className="mt-0.5 text-[11px] text-muted-foreground">{note}</p>}
            </div>
          ))}
        </div>
        {d.guardrails && d.guardrails.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-medium text-muted-foreground">
              Guardrails — the candidate must not regress on these beyond the allowed amount
            </p>
            <GuardrailTable guardrails={d.guardrails} />
          </div>
        )}
        {d.shadow && (
          <div className="rounded-lg border border-border bg-subtle px-3.5 py-3 text-[13px]">
            <p className="font-medium">
              Shadow test {d.shadow.passed ? "passed" : "not passed"}
              {d.shadow.test_id != null && (
                <span className="font-normal text-muted-foreground"> · #{d.shadow.test_id}</span>
              )}
            </p>
            <p className="mt-0.5 text-muted-foreground">
              The policy requires a passed shadow test against the champion
              {d.shadow.message ? `: ${d.shadow.message}.` : "."}
            </p>
          </div>
        )}
        {footer}
      </CardContent>
    </Card>
  );
}
