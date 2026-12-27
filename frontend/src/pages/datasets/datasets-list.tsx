import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Upload,
  XCircle,
} from "lucide-react";
import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { toast } from "sonner";
import { formatActor } from "@/components/common/event-item";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { DataTable, type Column } from "@/components/ui/data-table";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { toastError } from "@/lib/notify";
import { useDatasets, useModel, useModels, useSystemInfo, useUploadDataset } from "@/lib/api/hooks";
import type { Dataset, DatasetKind } from "@/lib/api/types";
import { UPLOAD_LIMITS } from "@/lib/constants";
import { formatBytes, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";
import { checkAgainstSchema, checkUploadFile, parseCsvPreview, type CsvPreview } from "./csv";

const KIND_VARIANT: Record<DatasetKind, "brand" | "info" | "neutral"> = {
  reference: "brand",
  training: "info",
  upload: "neutral",
};

function UploadForm({ onDone }: { onDone: () => void }) {
  const models = useModels();
  const upload = useUploadDataset();
  const info = useSystemInfo();
  const navigate = useNavigate();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<CsvPreview | null>(null);
  const [name, setName] = useState("");
  const [modelName, setModelName] = useState<string>("none");
  const [kind, setKind] = useState<DatasetKind>("upload");
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const model = useModel(modelName === "none" ? undefined : modelName);
  const check =
    preview && model.data
      ? checkAgainstSchema(
          preview.columns,
          model.data.schema.features.map((f) => f.name),
          model.data.schema.target,
        )
      : null;

  const maxMb = info.data?.max_upload_mb ?? UPLOAD_LIMITS.maxMb;

  const accept = async (f: File | undefined) => {
    setFileError(null);
    if (!f) return;
    const problem = checkUploadFile(f, maxMb);
    if (problem) {
      setFileError(problem);
      return;
    }
    const p = parseCsvPreview(await f.text());
    if (p.columns.length < 2) {
      setFileError("The file needs a header row with at least two columns.");
      return;
    }
    if (p.rowCount > UPLOAD_LIMITS.maxRows) {
      setFileError(
        `This file has ${formatNumber(p.rowCount)} rows; one upload holds at most ${formatNumber(UPLOAD_LIMITS.maxRows)}. Split it or upload a sample.`,
      );
      return;
    }
    setFile(f);
    setPreview(p);
    if (!name) setName(f.name.replace(/\.(csv|txt)$/i, ""));
  };

  const submit = async () => {
    if (!file) return;
    try {
      const ds = await upload.mutateAsync({
        file,
        name: name.trim(),
        model_name: modelName === "none" ? undefined : modelName,
        kind,
      });
      toast.success(`Uploaded ${ds.name}`, {
        description: `${formatNumber(ds.n_rows)} rows × ${ds.n_cols} columns`,
      });
      onDone();
      navigate(`/datasets/${ds.id}`);
    } catch (err) {
      toastError(err, { title: "Upload failed" });
    }
  };

  return (
    <>
      <DialogHeader>
        <DialogTitle>Upload dataset</DialogTitle>
        <DialogDescription>
          CSV with a header row. Attach it to a model to validate the columns against the
          model&apos;s schema before upload.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        <label
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void accept(e.dataTransfer.files[0]);
          }}
          className={cn(
            "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors focus-within:ring-2 focus-within:ring-ring",
            dragging
              ? "border-primary bg-brand-soft"
              : "border-border-strong hover:border-primary/60 hover:bg-accent/40",
          )}
        >
          <input
            type="file"
            accept={UPLOAD_LIMITS.accept}
            className="sr-only"
            aria-label="CSV file"
            onChange={(e) => void accept(e.target.files?.[0])}
          />
          {file ? (
            <>
              <FileSpreadsheet className="size-8 text-brand" aria-hidden />
              <p className="text-[13px] font-medium">{file.name}</p>
              <p className="text-xs text-muted-foreground">
                {formatBytes(file.size)} · {formatNumber(preview?.rowCount)} rows ·{" "}
                {preview?.columns.length} columns — click to replace
              </p>
            </>
          ) : (
            <>
              <Upload className="size-8 text-muted-foreground" aria-hidden />
              <p className="text-[13px] font-medium">Drop a CSV here, or click to browse</p>
              <p className="text-xs text-muted-foreground">
                .csv or .txt · up to {maxMb} MB and {formatNumber(UPLOAD_LIMITS.maxRows)} rows
              </p>
            </>
          )}
        </label>
        {fileError && (
          <p role="alert" className="text-xs text-danger">
            {fileError}
          </p>
        )}

        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Name" htmlFor="ds-name">
            <Input
              id="ds-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="iris-production-week-51"
            />
          </Field>
          <Field label="Kind" htmlFor="ds-kind">
            <Select value={kind} onValueChange={(v) => setKind(v as DatasetKind)}>
              <SelectTrigger id="ds-kind">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="upload">Upload</SelectItem>
                <SelectItem value="training">Training</SelectItem>
                <SelectItem value="reference">Reference</SelectItem>
              </SelectContent>
            </Select>
          </Field>
        </div>
        <Field
          label="Model"
          htmlFor="ds-model"
          hint="Optional — validates columns against the model's input schema."
        >
          <Select value={modelName} onValueChange={setModelName}>
            <SelectTrigger id="ds-model">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="none">No model</SelectItem>
              {(models.data ?? []).map((m) => (
                <SelectItem key={m.name} value={m.name}>
                  {m.display_name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>

        {check && (
          <div
            className={cn(
              "rounded-lg border p-3 text-[13px]",
              check.missing.length
                ? "border-danger/40 bg-danger-soft/40"
                : "border-success/30 bg-success-soft/40",
            )}
            role={check.missing.length ? "alert" : "status"}
          >
            <p className="flex items-center gap-2 font-medium">
              {check.missing.length ? (
                <XCircle className="size-4 text-danger" aria-hidden />
              ) : (
                <CheckCircle2 className="size-4 text-success" aria-hidden />
              )}
              {check.missing.length
                ? `${check.missing.length} required column${check.missing.length > 1 ? "s" : ""} missing`
                : `All ${check.matched.length} feature columns found`}
            </p>
            {check.missing.length > 0 && (
              <p className="mt-1 font-mono text-xs">{check.missing.join(", ")}</p>
            )}
            {check.extra.length > 0 && (
              <p className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
                <AlertTriangle className="size-3.5 text-warning" aria-hidden /> Extra columns are
                kept in the file but ignored by the model:{" "}
                <span className="font-mono">{check.extra.join(", ")}</span>
              </p>
            )}
          </div>
        )}

        {preview && (
          <div className="overflow-hidden rounded-lg border border-border">
            <p className="border-b border-border bg-subtle px-3 py-1.5 text-[11px] font-medium text-muted-foreground">
              Preview · first {preview.rows.length} rows
            </p>
            <div className="max-h-48 overflow-auto">
              <table className="w-full text-xs">
                <thead className="sticky top-0 bg-card">
                  <tr>
                    {preview.columns.map((c) => (
                      <th
                        key={c}
                        className={cn(
                          "px-3 py-1.5 text-left font-mono font-medium whitespace-nowrap",
                          check?.missing.length === 0 &&
                            check.matched.includes(c) &&
                            "text-success",
                        )}
                      >
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {preview.rows.map((r, i) => (
                    <tr key={i} className="border-t border-border">
                      {preview.columns.map((c, j) => (
                        <td key={c} className="px-3 py-1 whitespace-nowrap text-muted-foreground">
                          {r[j] ?? ""}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </DialogBody>
      <DialogFooter>
        <Button variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button
          variant="primary"
          size="sm"
          onClick={submit}
          loading={upload.isPending}
          disabled={!file || !name.trim() || !!check?.missing.length}
        >
          <Upload /> Upload
        </Button>
      </DialogFooter>
    </>
  );
}

export default function DatasetsListPage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const models = useModels();
  const [model, setModel] = useState("all");
  const datasets = useDatasets(model === "all" ? undefined : model);
  const uploadOpen = params.get("upload") === "1";
  const setUploadOpen = (open: boolean) =>
    setParams(open ? { upload: "1" } : {}, { replace: true });

  const columns: Column<Dataset>[] = [
    {
      id: "name",
      header: "Dataset",
      sortValue: (d) => d.name,
      cell: (d) => (
        <div className="flex items-center gap-3">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-border bg-muted">
            <Database className="size-4 text-muted-foreground" aria-hidden />
          </span>
          <div>
            <p className="font-medium">{d.name}</p>
            <p className="font-mono text-[11px] text-muted-foreground">
              #{d.id}
              <span className="sm:hidden"> · {formatNumber(d.n_rows)} rows</span>
            </p>
          </div>
        </div>
      ),
    },
    {
      id: "kind",
      header: "Kind",
      sortValue: (d) => d.kind,
      cell: (d) => <Badge variant={KIND_VARIANT[d.kind]}>{d.kind}</Badge>,
    },
    {
      id: "model",
      wide: true,
      header: "Model",
      sortValue: (d) => d.model_name ?? "",
      cell: (d) => (
        <span className="font-mono text-xs text-muted-foreground">{d.model_name ?? "—"}</span>
      ),
    },
    {
      id: "rows",
      wide: true,
      header: "Rows",
      align: "right",
      sortValue: (d) => d.n_rows,
      cell: (d) => formatNumber(d.n_rows),
    },
    {
      id: "cols",
      wide: true,
      header: "Columns",
      align: "right",
      sortValue: (d) => d.n_cols,
      cell: (d) => d.n_cols,
    },
    {
      id: "by",
      wide: true,
      header: "Created by",
      cell: (d) => <span className="text-muted-foreground">{formatActor(d.created_by)}</span>,
    },
    {
      id: "created",
      wide: true,
      header: "Created",
      sortValue: (d) => d.created_at,
      cell: (d) => <TimeAgo value={d.created_at} className="text-muted-foreground" />,
    },
  ];

  return (
    <>
      <PageHeader
        title="Datasets"
        description="Reference datasets anchor drift detection; uploads and labelled exports feed training. Every file is profiled on upload."
        actions={
          <PermissionGate capability="upload">
            <Button variant="primary" size="sm" onClick={() => setUploadOpen(true)}>
              <Upload /> Upload dataset
            </Button>
          </PermissionGate>
        }
      />
      <Card className="overflow-hidden">
        {datasets.isError ? (
          <ErrorState error={datasets.error} onRetry={() => datasets.refetch()} />
        ) : (
          <DataTable
            data={datasets.data}
            loading={datasets.isPending}
            columns={columns}
            getRowId={(d) => String(d.id)}
            onRowClick={(d) => navigate(`/datasets/${d.id}`)}
            filterFn={(d, q) =>
              `${d.name} ${d.model_name ?? ""} ${d.kind}`.toLowerCase().includes(q)
            }
            filterPlaceholder="Filter datasets…"
            initialSort={{ id: "created", direction: "desc" }}
            caption="Datasets"
            toolbar={
              <Select value={model} onValueChange={setModel}>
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
            }
            empty={
              <EmptyState
                icon={Database}
                title="No datasets"
                description="Upload a CSV to profile it and use it for training or as a drift reference."
              />
            }
          />
        )}
      </Card>
      <Dialog open={uploadOpen} onOpenChange={setUploadOpen}>
        <DialogContent size="lg">
          <UploadForm onDone={() => setUploadOpen(false)} />
        </DialogContent>
      </Dialog>
    </>
  );
}
