import { Ban, FileSpreadsheet, Upload } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { BatchDownloadButton } from "@/components/jobs/batch-download";
import { JobStatusCell } from "@/components/jobs/job-status";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { Field } from "@/components/ui/label";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  isJobActive,
  useCancelJob,
  useCreateBatch,
  useJobs,
  useModel,
  useVersions,
} from "@/lib/api/hooks";
import type { BatchPredictJobParams, Job, ModelDetail } from "@/lib/api/types";
import { formatNumber } from "@/lib/format";
import { toastError } from "@/lib/notify";
import { checkAgainstSchema, type CsvPreview } from "@/pages/datasets/csv";
import { CsvDropzone, SchemaCheckNote } from "@/pages/datasets/csv-upload";

const CHAMPION = "champion";

export default function BatchPage() {
  const { name = "" } = useParams();
  const model = useModel(name);
  if (model.isError) return <ErrorState error={model.error} onRetry={() => model.refetch()} />;
  return (
    <>
      <PageHeader
        title="Batch predictions"
        description={`Upload a CSV and get it back with the predictions of ${model.data?.display_name ?? name}.`}
      />
      <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-2">
        {model.data ? (
          <UploadCard model={model.data} />
        ) : (
          <Skeleton className="h-[420px] rounded-xl" />
        )}
        <BatchList model={name} />
      </div>
    </>
  );
}

function UploadCard({ model }: { model: ModelDetail }) {
  const versions = useVersions(model.name);
  const create = useCreateBatch();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<CsvPreview | null>(null);
  const [version, setVersion] = useState(CHAMPION);
  const check =
    preview &&
    checkAgainstSchema(
      preview.columns,
      model.schema.features.map((f) => f.name),
      model.schema.target,
    );
  const noVersion = version === CHAMPION && !model.champion;

  const submit = async () => {
    try {
      const job = await create.mutateAsync({
        file: file!,
        model_name: model.name,
        version: version === CHAMPION ? undefined : Number(version),
      });
      toast.success(`Batch #${job.id} queued`);
      setFile(null);
      setPreview(null);
    } catch (err) {
      toastError(err, { title: "Couldn't start the batch" });
    }
  };

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>New batch</CardTitle>
          <CardDescription>
            The file needs one column for each of the {model.schema.features.length} inputs. Other
            columns are kept.
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <CsvDropzone
          key={file ? "chosen" : "empty"}
          file={file}
          preview={preview}
          minColumns={1}
          onAccept={(f, p) => {
            setFile(f);
            setPreview(p);
          }}
        />
        {check && <SchemaCheckNote check={check} />}
        <Field label="Version" htmlFor="batch-version">
          <Select value={version} onValueChange={setVersion}>
            <SelectTrigger id="batch-version">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={CHAMPION}>
                Champion{model.champion ? ` (v${model.champion.version})` : " (none yet)"}
              </SelectItem>
              {(versions.data ?? []).map((v) => (
                <SelectItem key={v.version} value={String(v.version)}>
                  v{v.version} · {v.status}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-muted-foreground">
            {noVersion
              ? "This model has no champion yet. Train and promote a version, or choose one."
              : "The rows are not added to the prediction log."}
          </p>
          <PermissionGate capability="predict">
            <Button
              variant="primary"
              size="sm"
              onClick={submit}
              loading={create.isPending}
              disabled={!file || noVersion || !!check?.missing.length}
            >
              <Upload /> Score file
            </Button>
          </PermissionGate>
        </div>
      </CardContent>
    </Card>
  );
}

function BatchList({ model }: { model: string }) {
  const jobs = useJobs({ model, type: "batch_predict", limit: 10 });
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Recent batches</CardTitle>
          <CardDescription>Results are deleted after a few days.</CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {jobs.isError ? (
          <ErrorState error={jobs.error} onRetry={() => jobs.refetch()} back={null} />
        ) : jobs.isPending ? (
          <Skeleton className="h-40" />
        ) : jobs.data.items.length === 0 ? (
          <EmptyState
            compact
            icon={FileSpreadsheet}
            title="No batches yet"
            description="Scored files show up here with their progress and result."
          />
        ) : (
          <ul className="divide-y divide-border" aria-label="Recent batches">
            {jobs.data.items.map((job) => (
              <BatchRow key={job.id} job={job} />
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function BatchRow({ job }: { job: Job }) {
  const cancel = useCancelJob();
  const p = job.params as BatchPredictJobParams;
  const failed = job.result?.n_failed ?? 0;
  return (
    <li className="flex flex-wrap items-center gap-x-3 gap-y-2 py-3 first:pt-0 last:pb-0">
      <div className="min-w-0 flex-1 basis-48">
        <Link
          to={`/jobs/${job.id}`}
          className="block truncate text-[13px] font-medium hover:underline"
          title={p.filename}
        >
          {p.filename}
        </Link>
        <p className="text-xs text-muted-foreground">
          #{job.id} · {formatNumber(p.n_rows)} {p.n_rows === 1 ? "row" : "rows"} · v{p.version} ·{" "}
          <TimeAgo value={job.created_at} />
        </p>
        {failed > 0 && (
          <p className="text-xs text-warning">
            {formatNumber(failed)} without a prediction, see the error column
          </p>
        )}
        {job.error && job.status === "failed" && (
          <p className="text-xs break-words text-danger">{job.error}</p>
        )}
      </div>
      <JobStatusCell job={job} />
      {job.status === "succeeded" && <BatchDownloadButton job={job} />}
      {isJobActive(job) && (
        <PermissionGate capability="jobs">
          <Button
            size="xs"
            variant="ghost"
            aria-label={`Cancel job ${job.id}`}
            disabled={job.cancel_requested}
            loading={cancel.isPending}
            onClick={() =>
              cancel.mutate(job.id, {
                onError: (err) => toastError(err, { title: "Couldn't cancel the batch" }),
              })
            }
          >
            <Ban /> Cancel
          </Button>
        </PermissionGate>
      )}
    </li>
  );
}
