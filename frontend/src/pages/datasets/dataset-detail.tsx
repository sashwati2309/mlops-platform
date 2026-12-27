import { Anchor, BarChart3, Database, ShieldCheck, Trash2, TriangleAlert } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { toast } from "sonner";
import { SERIES } from "@/components/charts/chart-kit";
import { DataChecksCard } from "@/components/data-checks/data-checks-card";
import { formatActor } from "@/components/common/event-item";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogBody,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/dialog";
import { datasetSnippet, OpenInNotebook } from "@/components/common/notebook-link";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import { buttonVariants } from "@/components/ui/button";
import { toastError } from "@/lib/notify";
import {
  useCheckDataset,
  useDataset,
  useDeleteDataset,
  useModel,
  useSetReference,
} from "@/lib/api/hooks";
import type { FeatureProfile } from "@/lib/api/types";
import { formatNumber, formatPercent } from "@/lib/format";

function fmt(v: number) {
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : v.toPrecision(3);
}

function MiniHistogram({ profile }: { profile: FeatureProfile }) {
  const max = Math.max(1, ...profile.histogram.counts);
  return (
    <div className="flex h-14 items-end gap-[2px]" aria-hidden>
      {profile.histogram.counts.map((c, i) => (
        <div
          key={i}
          className="flex-1 rounded-t-[2px] bg-chart-1/70 transition-colors hover:bg-chart-1"
          style={{ height: `${Math.max(3, (c / max) * 100)}%` }}
          title={`${fmt(profile.histogram.bin_edges[i]!)}–${fmt(profile.histogram.bin_edges[i + 1]!)}: ${c}`}
        />
      ))}
    </div>
  );
}

export default function DatasetDetailPage() {
  const { id = "" } = useParams();
  const ds = useDataset(Number(id) || undefined);
  const model = useModel(ds.data?.model_name ?? undefined);
  const setRef = useSetReference();
  const remove = useDeleteDataset();
  const navigate = useNavigate();
  const [confirm, setConfirm] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const check = useCheckDataset(Number(id));

  if (ds.isError) return <ErrorState error={ds.error} onRetry={() => ds.refetch()} />;
  if (ds.isPending) return <Skeleton className="h-[480px] rounded-xl" />;
  const d = ds.data;
  const profile = d.profile;
  const target = profile.target;
  const targetTotal = target ? Object.values(target).reduce((a, b) => a + b, 0) : 0;
  // The model says which dataset is its reference; `kind` only records how it was created (an
  // upload switched in as the reference keeps kind "upload"). Older APIs: fall back to `kind`.
  const isReference =
    model.data?.reference_dataset_id != null
      ? model.data.reference_dataset_id === d.id
      : d.kind === "reference";
  const ignored = d.ignored_columns ?? [];

  return (
    <>
      <PageHeader
        eyebrow={
          d.model_name ? (
            <Link to={`/models/${d.model_name}`} className="font-mono hover:text-foreground">
              {d.model_name}
            </Link>
          ) : (
            "Unattached dataset"
          )
        }
        title={d.name}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <Badge variant={isReference ? "brand" : "neutral"}>{d.kind}</Badge> uploaded{" "}
            <TimeAgo value={d.created_at} /> by {formatActor(d.created_by)}
          </span>
        }
        actions={
          <>
            {d.model_name && !isReference ? (
              <PermissionGate capability="upload">
                <Button variant="primary" size="sm" onClick={() => setConfirm(true)}>
                  <Anchor /> Set as reference
                </Button>
              </PermissionGate>
            ) : isReference && model.data ? (
              <Badge variant="brand" className="h-7 px-3">
                <Anchor /> Drift reference for {model.data.display_name}
              </Badge>
            ) : null}
            <OpenInNotebook
              title={d.name}
              code={datasetSnippet(d.id)}
              file="02-try-a-model-and-log-it.ipynb"
            />
            <PermissionGate capability="delete_datasets">
              <Button variant="danger-ghost" size="sm" onClick={() => setConfirmDelete(true)}>
                <Trash2 /> Delete
              </Button>
            </PermissionGate>
          </>
        }
      />

      {ignored.length > 0 && (
        <div
          role="note"
          className="mb-4 flex gap-3 rounded-lg border border-warning/30 bg-warning-soft/50 px-4 py-3 text-[13px]"
        >
          <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          <p>
            <span className="font-medium">
              {ignored.length === 1 ? "1 column is" : `${ignored.length} columns are`} ignored for
              training:
            </span>{" "}
            <span className="font-mono text-xs">{ignored.join(", ")}</span>. Driftwise trains on
            numeric features only; non-numeric or unused columns are dropped.
          </p>
        </div>
      )}

      {d.model_name && (
        <IfFeature feature="data_checks">
          {(() => {
            const button = (
              <PermissionGate capability="upload">
                <Button
                  variant="secondary"
                  size="sm"
                  loading={check.isPending}
                  onClick={async () => {
                    try {
                      const report = await check.mutateAsync();
                      toast.success("Data checks done", { description: report.summary });
                    } catch (err) {
                      toastError(err, { title: "Couldn't check the dataset" });
                    }
                  }}
                >
                  <ShieldCheck /> {d.checks ? "Check again" : "Check against the reference"}
                </Button>
              </PermissionGate>
            );
            return d.checks ? (
              <DataChecksCard
                report={d.checks}
                context="dataset"
                action={button}
                className="mb-4"
              />
            ) : (
              <Card className="mb-4 flex flex-wrap items-center justify-between gap-3 p-4">
                <p className="text-[13px] text-muted-foreground">
                  Not checked yet. Data checks compare a file with the reference of its model:
                  missing values, types, ranges and new classes.
                </p>
                {button}
              </Card>
            );
          })()}
        </IfFeature>
      )}

      <div className="mb-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ["Rows", formatNumber(d.n_rows)],
          ["Columns", formatNumber(d.n_cols)],
          ["Numeric features", formatNumber(Object.keys(profile.features).length)],
          [
            "Missing values",
            formatNumber(Object.values(profile.features).reduce((a, f) => a + f.missing, 0)),
          ],
        ].map(([k, v]) => (
          <Card key={k} className="p-4">
            <p className="text-[13px] text-muted-foreground">{k}</p>
            <p className="tabular mt-1 text-2xl font-semibold tracking-tight">{v}</p>
          </Card>
        ))}
      </div>

      {target && (
        <Card className="mb-4">
          <CardHeader>
            <div>
              <CardTitle>Target distribution</CardTitle>
              <CardDescription>Class balance of the label column</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <div className="flex h-3 overflow-hidden rounded-full">
              {Object.entries(target).map(([c, n], i) => (
                <div
                  key={c}
                  style={{ width: `${(n / targetTotal) * 100}%`, background: SERIES[i] }}
                  title={`${c}: ${n}`}
                />
              ))}
            </div>
            <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-[13px]">
              {Object.entries(target).map(([c, n], i) => (
                <li key={c} className="flex items-center gap-2">
                  <span
                    aria-hidden
                    className="size-2 rounded-[3px]"
                    style={{ background: SERIES[i] }}
                  />
                  <span className="font-mono text-xs">{c}</span>
                  <span className="tabular text-muted-foreground">
                    {formatNumber(n)} · {formatPercent(n / targetTotal, 0)}
                  </span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}

      <section className="mb-4" aria-labelledby="profile-heading">
        <h2 id="profile-heading" className="mb-3 flex items-center gap-2 text-sm font-semibold">
          <BarChart3 className="size-4 text-muted-foreground" aria-hidden /> Feature profile
        </h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {Object.entries(profile.features).map(([name, f]) => (
            <Card key={name} className="p-4">
              <div className="mb-3 flex items-center justify-between gap-2">
                <p className="truncate font-mono text-xs font-medium" title={name}>
                  {name}
                </p>
                {f.missing > 0 && <Badge variant="warning">{f.missing} missing</Badge>}
              </div>
              <MiniHistogram profile={f} />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-muted-foreground">
                <span>{fmt(f.min)}</span>
                <span>{fmt(f.max)}</span>
              </div>
              <dl className="mt-3 grid grid-cols-3 gap-2 text-[11px]">
                {[
                  ["mean", f.mean],
                  ["std", f.std],
                  ["median", f.p50],
                ].map(([k, v]) => (
                  <div key={k as string}>
                    <dt className="text-muted-foreground">{k}</dt>
                    <dd className="tabular font-medium">{fmt(v as number)}</dd>
                  </div>
                ))}
              </dl>
            </Card>
          ))}
        </div>
      </section>

      <Card className="overflow-hidden">
        <CardHeader className="pb-3">
          <div>
            <CardTitle>Preview</CardTitle>
            <CardDescription>First {d.preview.length} rows</CardDescription>
          </div>
        </CardHeader>
        <div className="max-h-[420px] overflow-auto border-t border-border">
          <table className="w-full text-xs">
            <thead className="sticky top-0 z-10 bg-card shadow-[0_1px_0_var(--border)]">
              <tr>
                <th className="px-3 py-2 text-right font-normal text-muted-foreground" scope="col">
                  #
                </th>
                {d.columns.map((c) => (
                  <th
                    key={c}
                    scope="col"
                    className="px-3 py-2 text-left font-mono font-medium whitespace-nowrap"
                  >
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono">
              {d.preview.map((row, i) => (
                <tr key={i} className="border-t border-border hover:bg-accent/40">
                  <td className="px-3 py-1.5 text-right text-muted-foreground">{i + 1}</td>
                  {d.columns.map((c) => (
                    <td key={c} className="tabular px-3 py-1.5 whitespace-nowrap">
                      {row[c] ?? <span className="text-muted-foreground">∅</span>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {d.preview.length === 0 && (
          <div className="flex items-center justify-center gap-2 p-8 text-[13px] text-muted-foreground">
            <Database className="size-4" /> No rows to preview.
          </div>
        )}
      </Card>

      <AlertDialog open={confirmDelete} onOpenChange={setConfirmDelete}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete {d.name}?</AlertDialogTitle>
            <AlertDialogDescription>
              The file and its profile are removed for good. Models trained on it keep their
              versions.{" "}
              {isReference && model.data
                ? `It is the drift reference of ${model.data.display_name}, so the server will refuse until another reference is set.`
                : "A dataset that is still a model's drift reference can't be deleted."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogBody />
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "danger", size: "sm" })}
              onClick={async () => {
                try {
                  await remove.mutateAsync(d.id);
                  toast.success(`Deleted ${d.name}`);
                  navigate("/datasets");
                } catch (err) {
                  toastError(err, { title: "Couldn't delete the dataset" });
                }
              }}
            >
              Delete dataset
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog open={confirm} onOpenChange={setConfirm}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Use {d.name} as the drift reference?</AlertDialogTitle>
            <AlertDialogDescription>
              Future drift checks for{" "}
              <span className="font-medium text-foreground">{d.model_name}</span> compare production
              traffic with this dataset instead of the current reference. Past reports are
              unchanged.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogBody />
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "primary", size: "sm" })}
              onClick={async () => {
                try {
                  await setRef.mutateAsync({ model: d.model_name!, datasetId: d.id });
                  void ds.refetch();
                  toast.success("Reference dataset updated", {
                    description: `${d.model_name} now measures drift against ${d.name}.`,
                  });
                } catch (err) {
                  toastError(err, { title: "Couldn't set the reference dataset" });
                }
              }}
            >
              Set as reference
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
