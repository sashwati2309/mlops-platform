import { CircleCheck, ShieldAlert, ShieldCheck, ShieldX, TriangleAlert } from "lucide-react";
import { Link } from "react-router";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { DataCheckReport } from "@/lib/api/types";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

const STATUS = {
  passed: { label: "Passed", variant: "success", icon: ShieldCheck },
  warning: { label: "Warnings", variant: "warning", icon: ShieldAlert },
  failed: { label: "Blocked training", variant: "danger", icon: ShieldX },
} as const;

function facts(report: DataCheckReport): string {
  if (report.source === "dataset")
    return `${formatNumber(report.n_rows)} rows of this file, compared with the reference's profile`;
  const prod = report.n_production_rows
    ? ` and ${formatNumber(report.n_production_rows)} labelled production rows`
    : "";
  return `${formatNumber(report.n_reference_rows)} reference rows${prod}, compared with the reference's profile`;
}

/** The data checks of a training job or a dataset: outcome, policy and every problem found. */
export function DataChecksCard({
  report,
  context,
  action,
  className,
}: {
  report: DataCheckReport;
  /** Where the card is: a job page links to the dataset, a dataset page to the job. */
  context: "job" | "dataset";
  action?: React.ReactNode;
  className?: string;
}) {
  const status = STATUS[report.status];
  return (
    <Card className={className}>
      <CardHeader>
        <div className="min-w-0">
          <CardTitle className="flex flex-wrap items-center gap-2">
            Data checks
            <Badge variant={status.variant}>
              <status.icon aria-hidden /> {status.label}
            </Badge>
          </CardTitle>
          <CardDescription>
            {facts(report)} · checked <TimeAgo value={report.checked_at} />
          </CardDescription>
        </div>
        {action}
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-[13px]">
          {report.summary}{" "}
          <span className="text-muted-foreground">
            {report.policy === "block"
              ? "The model's policy blocks training when a check finds a problem."
              : "The model's policy lets training go on and warns."}
          </span>
        </p>
        <ul className="grid gap-3 sm:grid-cols-2" aria-label="Checks">
          {report.checks.map((c) => (
            <li
              key={c.key}
              className={cn(
                "rounded-lg border px-3 py-2.5",
                c.passed ? "border-border" : "border-warning/40 bg-warning-soft/30",
              )}
            >
              <p className="flex items-center gap-1.5 text-[13px] font-medium">
                {c.passed ? (
                  <CircleCheck className="size-3.5 text-success" aria-hidden />
                ) : (
                  <TriangleAlert className="size-3.5 text-warning" aria-hidden />
                )}
                {c.label}
                <span className="sr-only">{c.passed ? ": passed" : ": problems found"}</span>
              </p>
              {c.passed ? (
                <p className="mt-0.5 text-xs text-muted-foreground">No problem found.</p>
              ) : (
                <ul className="mt-1 space-y-1 text-xs">
                  {c.issues.map((i, n) => (
                    <li key={n}>{i.message}</li>
                  ))}
                  {c.n_issues > c.issues.length && (
                    <li className="text-muted-foreground">
                      and {c.n_issues - c.issues.length} more
                    </li>
                  )}
                </ul>
              )}
            </li>
          ))}
        </ul>
        {context === "job" && report.reference_dataset_id && (
          <p className="text-xs text-muted-foreground">
            Reference:{" "}
            <Link
              to={`/datasets/${report.reference_dataset_id}`}
              className="text-brand hover:underline"
            >
              dataset #{report.reference_dataset_id}
            </Link>
          </p>
        )}
        {context === "dataset" && report.job_id && (
          <p className="text-xs text-muted-foreground">
            From the training in{" "}
            <Link to={`/jobs/${report.job_id}`} className="text-brand hover:underline">
              job #{report.job_id}
            </Link>
            , which used this file as its reference.
          </p>
        )}
      </CardContent>
    </Card>
  );
}
