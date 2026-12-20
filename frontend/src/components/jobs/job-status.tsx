import { StatusBadge } from "@/components/common/status-badge";
import { Progress } from "@/components/ui/progress";
import type { Job } from "@/lib/api/types";

export function JobStatusCell({
  job,
}: {
  job: Pick<Job, "status" | "progress" | "cancel_requested">;
}) {
  if (job.status === "running") {
    return (
      <div className="flex min-w-36 items-center gap-2.5">
        <StatusBadge status="running" label={job.cancel_requested ? "Cancelling" : undefined} />
        <Progress
          value={job.progress * 100}
          className="w-16"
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
