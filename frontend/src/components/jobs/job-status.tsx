import { StatusBadge } from "@/components/common/status-badge";
import { Progress } from "@/components/ui/progress";
import type { Job } from "@/lib/api/types";

export function JobStatusCell({
  job,
  showProgress = true,
}: {
  job: Pick<Job, "status" | "progress" | "cancel_requested">;
  /** The job page shows a full-width progress card, so its header shows the badge only. */
  showProgress?: boolean;
}) {
  if (job.status === "running" && !showProgress) {
    return <StatusBadge status="running" label={job.cancel_requested ? "Cancelling" : undefined} />;
  }
  if (job.status === "running") {
    return (
      <div className="flex items-center gap-2.5 sm:min-w-36">
        <StatusBadge status="running" label={job.cancel_requested ? "Cancelling" : undefined} />
        <Progress
          value={job.progress * 100}
          className="w-16 max-sm:hidden"
          label="Job progress"
          indicatorClassName="bg-info"
        />
        <span className="tabular text-[11px] text-muted-foreground">
          {Math.round(job.progress * 100)}%
        </span>
      </div>
    );
  }
  return <StatusBadge status={job.status} />;
}
