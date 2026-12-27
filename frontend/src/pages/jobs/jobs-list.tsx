import { Play, Workflow } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { formatActor } from "@/components/common/event-item";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { JobStatusCell } from "@/components/jobs/job-status";
import { LaunchJobDialog, type LaunchableJob } from "@/components/jobs/launch-job-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Pagination } from "@/components/ui/data-table";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Segmented } from "@/components/ui/segmented";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useJobs, useModels } from "@/lib/api/hooks";
import type { JobStatus, JobType } from "@/lib/api/types";
import { formatDuration, humanizeJobType, humanizeTrigger } from "@/lib/format";
import { cn } from "@/lib/utils";

const PAGE = 20;
const LAUNCHABLE: LaunchableJob[] = [
  "train",
  "tune",
  "drift_check",
  "retrain_pipeline",
  "simulate_traffic",
];

export default function JobsListPage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const models = useModels();
  const [status, setStatus] = useState<JobStatus | "all">("all");
  const [type, setType] = useState<JobType | "all">("all");
  const [model, setModel] = useState<string>("all");
  const [page, setPage] = useState(0);
  const launchParam = params.get("launch");
  const launchType = LAUNCHABLE.includes(launchParam as LaunchableJob)
    ? (launchParam as LaunchableJob)
    : "train";

  const jobs = useJobs({
    status: status === "all" ? undefined : status,
    type: type === "all" ? undefined : type,
    model: model === "all" ? undefined : model,
    limit: PAGE,
    offset: page * PAGE,
  });

  const setLaunch = (open: boolean, t: LaunchableJob = "train") => {
    const next = new URLSearchParams(params);
    if (open) next.set("launch", t);
    else next.delete("launch");
    setParams(next, { replace: true });
  };
  const resetPage =
    <T,>(fn: (v: T) => void) =>
    (v: T) => {
      fn(v);
      setPage(0);
    };

  return (
    <>
      <PageHeader
        title="Jobs"
        description="Training, drift checks, retrain pipelines and traffic simulations run on the worker. Running jobs update live."
        actions={
          <PermissionGate capability="jobs">
            <Button variant="primary" size="sm" onClick={() => setLaunch(true)}>
              <Play /> Launch job
            </Button>
          </PermissionGate>
        }
      />

      <Card className="overflow-hidden">
        <div className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-3 sm:px-5">
          <Segmented
            label="Filter by status"
            value={status}
            onChange={resetPage(setStatus)}
            options={(["all", "running", "queued", "succeeded", "failed"] as const).map((s) => ({
              value: s,
              label: <span className="capitalize">{s}</span>,
            }))}
          />
          <div className="flex flex-wrap gap-2 sm:ml-auto">
            <Select
              value={type}
              onValueChange={resetPage((v: string) => setType(v as JobType | "all"))}
            >
              <SelectTrigger size="sm" className="w-44" aria-label="Filter by job type">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All types</SelectItem>
                {(
                  [
                    "train",
                    "drift_check",
                    "retrain_pipeline",
                    "simulate_traffic",
                    "seed_demo",
                    "batch_predict",
                    "accuracy_check",
                    "tune",
                    "demo_story",
                  ] as const
                ).map((t) => (
                  <SelectItem key={t} value={t}>
                    {humanizeJobType(t)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Select value={model} onValueChange={resetPage(setModel)}>
              <SelectTrigger size="sm" className="w-52" aria-label="Filter by model">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All models</SelectItem>
                {(models.data ?? []).map((m) => (
                  <SelectItem key={m.name} value={m.name}>
                    {m.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {jobs.isError ? (
          <ErrorState error={jobs.error} onRetry={() => jobs.refetch()} />
        ) : (
          <>
            <TableContainer>
              <Table>
                <caption className="sr-only">Jobs</caption>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Job</TableHead>
                    <TableHead className="max-sm:hidden">Type</TableHead>
                    <TableHead className="max-sm:hidden">Model</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="max-sm:hidden">Trigger</TableHead>
                    <TableHead className="max-sm:hidden">Created by</TableHead>
                    <TableHead className="max-sm:hidden">Created</TableHead>
                    <TableHead className="text-right max-sm:hidden">Duration</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className={cn(jobs.isPlaceholderData && "opacity-60")}>
                  {jobs.isPending
                    ? Array.from({ length: 8 }).map((_, i) => (
                        <TableRow key={i}>
                          {Array.from({ length: 8 }).map((__, j) => (
                            <TableCell key={j}>
                              <Skeleton className="h-4 w-20" />
                            </TableCell>
                          ))}
                        </TableRow>
                      ))
                    : jobs.data.items.map((j) => (
                        <TableRow key={j.id} interactive onClick={() => navigate(`/jobs/${j.id}`)}>
                          <TableCell>
                            <Link
                              to={`/jobs/${j.id}`}
                              className="font-mono font-medium hover:text-brand"
                              onClick={(e) => e.stopPropagation()}
                            >
                              #{j.id}
                            </Link>
                            <p className="text-[13px] whitespace-nowrap sm:hidden">
                              {humanizeJobType(j.type)}
                            </p>
                            <p className="font-mono text-[11px] whitespace-nowrap text-muted-foreground sm:hidden">
                              {j.model_name}
                            </p>
                          </TableCell>
                          <TableCell className="whitespace-nowrap max-sm:hidden">
                            {humanizeJobType(j.type)}
                          </TableCell>
                          <TableCell className="font-mono text-xs text-muted-foreground max-sm:hidden">
                            {j.model_name}
                          </TableCell>
                          <TableCell>
                            <JobStatusCell job={j} />
                            <p className="mt-1 text-[11px] whitespace-nowrap text-muted-foreground sm:hidden">
                              <TimeAgo value={j.created_at} />
                            </p>
                          </TableCell>
                          <TableCell className="max-sm:hidden">
                            <Badge
                              variant={
                                j.trigger === "drift"
                                  ? "warning"
                                  : j.trigger === "schedule"
                                    ? "outline"
                                    : "neutral"
                              }
                            >
                              {humanizeTrigger(j.trigger)}
                            </Badge>
                          </TableCell>
                          <TableCell className="text-muted-foreground max-sm:hidden">
                            {formatActor(j.created_by)}
                          </TableCell>
                          <TableCell className="whitespace-nowrap text-muted-foreground max-sm:hidden">
                            <TimeAgo value={j.created_at} />
                          </TableCell>
                          <TableCell className="tabular text-right text-muted-foreground max-sm:hidden">
                            {j.status === "running" ? "…" : formatDuration(j.duration_s)}
                          </TableCell>
                        </TableRow>
                      ))}
                </TableBody>
              </Table>
            </TableContainer>
            {jobs.data?.items.length === 0 && (
              <EmptyState
                icon={Workflow}
                title="No jobs match these filters"
                description="Clear a filter, or launch a job to train or monitor a model."
              />
            )}
            {jobs.data && jobs.data.total > PAGE && (
              <Pagination
                page={page}
                pageCount={Math.ceil(jobs.data.total / PAGE)}
                total={jobs.data.total}
                pageSize={PAGE}
                onPageChange={setPage}
              />
            )}
          </>
        )}
      </Card>
      <LaunchJobDialog
        open={!!launchParam}
        onOpenChange={(o) => setLaunch(o, launchType)}
        defaultType={launchType}
      />
    </>
  );
}
