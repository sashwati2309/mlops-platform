import { zodResolver } from "@hookform/resolvers/zod";
import { Archive, Boxes, LayoutGrid, List, Plus, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Controller, useForm, useWatch } from "react-hook-form";
import { Link, useNavigate, useSearchParams } from "react-router";
import { toast } from "sonner";
import { z } from "zod";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Sparkline } from "@/components/charts/sparkline";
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
import { Input, Textarea } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { PageHeader } from "@/components/ui/page-header";
import { Segmented } from "@/components/ui/segmented";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { errorMessage } from "@/lib/api/errors";
import {
  useArchivedModels,
  useCreateModel,
  useDatasets,
  useModels,
  usePerformance,
} from "@/lib/api/hooks";
import type { DriftStatus, ModelSummary } from "@/lib/api/types";
import { STORAGE_KEYS } from "@/lib/constants";
import { ALGORITHMS, BUILTIN_DATASETS, slugify } from "@/lib/domain";
import { formatCompact, formatPercent, humanizeAlgorithm } from "@/lib/format";

const createSchema = z.object({
  name: z
    .string()
    .trim()
    .min(3, "At least 3 characters")
    .max(64, "At most 64 characters")
    .regex(
      /^[a-z0-9][a-z0-9-]*[a-z0-9]$/,
      "Lowercase letters, digits and hyphens; start and end with a letter or digit",
    ),
  display_name: z.string().trim().min(1, "Display name is required").max(80),
  description: z.string().max(500).optional(),
  /** A builtin dataset key or an upload as `dataset:<id>`. */
  dataset: z.string().min(1, "Pick a dataset"),
  target: z.string().optional(),
  algorithm: z.enum(["random_forest", "gradient_boosting", "logistic_regression"]),
  train_now: z.boolean(),
});
type CreateValues = z.infer<typeof createSchema>;

function CreateModelDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        {/* Mounted per open, so the form starts empty every time. */}
        <CreateModelForm onDone={() => onOpenChange(false)} />
      </DialogContent>
    </Dialog>
  );
}

function CreateModelForm({ onDone }: { onDone: () => void }) {
  const create = useCreateModel();
  const navigate = useNavigate();
  const [nameTouched, setNameTouched] = useState(false);
  const form = useForm<CreateValues>({
    resolver: zodResolver(createSchema),
    defaultValues: {
      name: "",
      display_name: "",
      description: "",
      dataset: "iris",
      algorithm: "random_forest",
      train_now: true,
    },
  });
  const { errors } = form.formState;

  const onSubmit = form.handleSubmit(async (values) => {
    const fromUpload = values.dataset.startsWith("dataset:");
    try {
      const model = await create.mutateAsync({
        ...values,
        description: values.description || undefined,
        target: fromUpload ? values.target || undefined : undefined,
      });
      toast.success(`Model ${model.display_name} created`, {
        description: model.initial_job_id
          ? `Training job #${model.initial_job_id} queued.`
          : "Train a first version to start serving.",
      });
      const ignored = model.ignored_columns ?? [];
      if (ignored.length)
        toast.warning(
          `${ignored.length === 1 ? "1 column" : `${ignored.length} columns`} ignored`,
          {
            description: `${ignored.join(", ")} — Driftwise trains on numeric features only, so non-numeric or unused columns were dropped.`,
            duration: 12_000,
          },
        );
      onDone();
      navigate(`/models/${model.name}`);
    } catch (err) {
      form.setError("root", { message: errorMessage(err) });
    }
  });

  const dataset = useWatch({ control: form.control, name: "dataset" });
  const datasets = useDatasets();
  const uploads = (datasets.data ?? []).filter((d) => d.kind !== "reference");
  const upload = dataset.startsWith("dataset:")
    ? uploads.find((d) => `dataset:${d.id}` === dataset)
    : undefined;
  const datasetHint = upload
    ? `${upload.n_rows.toLocaleString("en-US")} rows · ${upload.n_cols} columns · numeric columns become features`
    : BUILTIN_DATASETS.find((d) => d.value === dataset)?.detail;

  return (
    <form onSubmit={onSubmit} noValidate>
      <DialogHeader>
        <DialogTitle>Create model</DialogTitle>
        <DialogDescription>
          Register a model on a builtin dataset or one of your CSV uploads. Driftwise trains,
          evaluates and promotes the first version.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        {errors.root && (
          <p
            role="alert"
            className="rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-[13px]"
          >
            {errors.root.message}
          </p>
        )}
        <Field label="Display name" htmlFor="display_name" error={errors.display_name?.message}>
          <Input
            id="display_name"
            placeholder="Fraud Scoring"
            aria-invalid={!!errors.display_name}
            {...form.register("display_name", {
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => {
                if (!nameTouched)
                  form.setValue("name", slugify(e.target.value), {
                    shouldValidate: form.formState.isSubmitted,
                  });
              },
            })}
          />
        </Field>
        <Field
          label="Name"
          htmlFor="name"
          error={errors.name?.message}
          hint="Used in URLs, the API and as the MLflow registered model name."
        >
          <Input
            id="name"
            className="font-mono text-[13px]"
            placeholder="fraud-scoring"
            aria-invalid={!!errors.name}
            {...form.register("name", { onChange: () => setNameTouched(true) })}
          />
        </Field>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Dataset" htmlFor="dataset" hint={datasetHint}>
            <Controller
              control={form.control}
              name="dataset"
              render={({ field }) => (
                <Select
                  value={field.value}
                  onValueChange={(v) => {
                    field.onChange(v);
                    // Default target, like the API: `target` if present, else the last column.
                    const ds = uploads.find((d) => `dataset:${d.id}` === v);
                    form.setValue(
                      "target",
                      ds
                        ? ds.columns.includes("target")
                          ? "target"
                          : ds.columns.at(-1)
                        : undefined,
                    );
                  }}
                >
                  <SelectTrigger id="dataset">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectGroup>
                      <SelectLabel>Built-in</SelectLabel>
                      {BUILTIN_DATASETS.map((d) => (
                        <SelectItem key={d.value} value={d.value}>
                          {d.label}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                    {uploads.length > 0 && (
                      <SelectGroup>
                        <SelectLabel>Your uploads</SelectLabel>
                        {uploads.map((d) => (
                          <SelectItem key={d.id} value={`dataset:${d.id}`}>
                            {d.name}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    )}
                  </SelectContent>
                </Select>
              )}
            />
          </Field>
          <Field label="Algorithm" htmlFor="algorithm">
            <Controller
              control={form.control}
              name="algorithm"
              render={({ field }) => (
                <Select value={field.value} onValueChange={field.onChange}>
                  <SelectTrigger id="algorithm">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {ALGORITHMS.map((a) => (
                      <SelectItem key={a.value} value={a.value}>
                        {a.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            />
          </Field>
        </div>
        {upload && (
          <Field
            label="Target column"
            htmlFor="target"
            hint="The label to predict. Other numeric columns become features."
          >
            <Controller
              control={form.control}
              name="target"
              render={({ field }) => (
                <Select value={field.value ?? ""} onValueChange={field.onChange}>
                  <SelectTrigger id="target">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {upload.columns.map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            />
          </Field>
        )}
        <Field label="Description" htmlFor="description" optional>
          <Textarea
            id="description"
            rows={2}
            placeholder="What does this model predict, and who relies on it?"
            {...form.register("description")}
          />
        </Field>
        <div className="flex items-start justify-between gap-4 rounded-lg border border-border bg-subtle px-3.5 py-3">
          <div>
            <label htmlFor="train_now" className="text-[13px] font-medium">
              Train now
            </label>
            <p className="text-xs text-muted-foreground">
              Queue a training job immediately. The first version is promoted automatically.
            </p>
          </div>
          <Controller
            control={form.control}
            name="train_now"
            render={({ field }) => (
              <Switch id="train_now" checked={field.value} onCheckedChange={field.onChange} />
            )}
          />
        </div>
      </DialogBody>
      <DialogFooter>
        <Button type="button" variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" size="sm" loading={create.isPending}>
          Create model
        </Button>
      </DialogFooter>
    </form>
  );
}

function ModelCard({ m }: { m: ModelSummary }) {
  const perf = usePerformance(m.name, 14);
  const accuracy = (perf.data ?? []).map((p) => p.accuracy).filter((v): v is number => v !== null);
  return (
    <Link
      to={`/models/${m.name}`}
      className="group block rounded-xl outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
    >
      <Card className="flex h-full flex-col p-5 transition-all group-hover:-translate-y-0.5 group-hover:border-border-strong group-hover:shadow-md">
        <div className="flex items-start gap-3">
          <span className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-border bg-brand-soft text-brand">
            <Boxes className="size-4" aria-hidden />
          </span>
          <div className="min-w-0 flex-1">
            <p className="line-clamp-2 text-sm leading-snug font-semibold">{m.display_name}</p>
            <p className="truncate font-mono text-[11px] text-muted-foreground">{m.name}</p>
          </div>
          {m.archived_at ? (
            <Badge variant="neutral">Archived</Badge>
          ) : (
            <StatusBadge status={m.drift_status} />
          )}
        </div>
        {m.description && (
          <p className="mt-3 line-clamp-2 text-[13px] leading-relaxed text-muted-foreground">
            {m.description}
          </p>
        )}
        <div className="mt-auto pt-4">
          <div className="flex flex-wrap gap-1.5">
            {m.champion && (
              <StatusBadge status="champion" label={`Champion v${m.champion.version}`} />
            )}
            {m.challenger && (
              <StatusBadge status="challenger" label={`Challenger v${m.challenger.version}`} />
            )}
            <Badge variant="outline" className="font-normal text-muted-foreground">
              {m.n_features} features
            </Badge>
          </div>
          <dl className="mt-4 grid grid-cols-3 gap-3 border-t border-border pt-4 text-[13px]">
            <div>
              <dt className="text-[11px] text-muted-foreground">Accuracy</dt>
              <dd className="tabular mt-0.5 font-medium">
                {formatPercent(m.champion?.metrics.accuracy)}
              </dd>
            </div>
            <div>
              <dt className="text-[11px] text-muted-foreground">Live</dt>
              <dd className="tabular mt-0.5 font-medium">{formatPercent(m.live_accuracy)}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-muted-foreground">Requests 24h</dt>
              <dd className="tabular mt-0.5 font-medium">{formatCompact(m.predictions_24h)}</dd>
            </div>
          </dl>
          <Sparkline
            data={accuracy}
            className="mt-4"
            height={32}
            color={
              m.drift_status === "drifting"
                ? "var(--danger)"
                : m.drift_status === "warning"
                  ? "var(--warning)"
                  : "var(--chart-1)"
            }
          />
          <div className="mt-2 flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Live accuracy · 14 days</span>
            <span>
              Checked <TimeAgo value={m.last_drift_check_at} />
            </span>
          </div>
        </div>
      </Card>
    </Link>
  );
}

const columns: Column<ModelSummary>[] = [
  {
    id: "name",
    header: "Model",
    sortValue: (m) => m.display_name,
    cell: (m) => (
      <div className="min-w-0">
        <Link
          to={`/models/${m.name}`}
          className="font-medium hover:text-brand hover:underline"
          onClick={(e) => e.stopPropagation()}
        >
          {m.display_name}
        </Link>
        <p className="font-mono text-[11px] text-muted-foreground">{m.name}</p>
      </div>
    ),
  },
  {
    id: "status",
    header: "Drift",
    sortValue: (m) => m.drift_share ?? -1,
    cell: (m) =>
      m.archived_at ? (
        <Badge variant="neutral">Archived</Badge>
      ) : (
        <StatusBadge status={m.drift_status} />
      ),
  },
  {
    id: "champion",
    header: "Champion",
    sortValue: (m) => m.champion?.version ?? 0,
    cell: (m) =>
      m.champion ? (
        <span className="text-[13px] whitespace-nowrap">
          v{m.champion.version}{" "}
          <span className="text-muted-foreground">· {humanizeAlgorithm(m.champion.algorithm)}</span>
        </span>
      ) : (
        <span className="text-muted-foreground">None</span>
      ),
  },
  {
    id: "accuracy",
    header: "Accuracy",
    align: "right",
    sortValue: (m) => m.champion?.metrics.accuracy,
    cell: (m) => formatPercent(m.champion?.metrics.accuracy),
  },
  {
    id: "live",
    header: "Live accuracy",
    align: "right",
    sortValue: (m) => m.live_accuracy,
    cell: (m) => formatPercent(m.live_accuracy),
  },
  {
    id: "traffic",
    header: "Requests 24h",
    align: "right",
    sortValue: (m) => m.predictions_24h,
    cell: (m) => formatCompact(m.predictions_24h),
  },
  {
    id: "versions",
    header: "Versions",
    align: "right",
    sortValue: (m) => m.n_versions,
    cell: (m) => m.n_versions,
  },
  {
    id: "updated",
    header: "Updated",
    sortValue: (m) => m.updated_at,
    cell: (m) => <TimeAgo value={m.updated_at} className="text-muted-foreground" />,
  },
];

function readView(): "cards" | "table" {
  try {
    return localStorage.getItem(STORAGE_KEYS.modelsView) === "table" ? "table" : "cards";
  } catch {
    return "cards";
  }
}

export default function ModelsListPage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const showArchived = params.get("archived") === "1";
  const active = useModels();
  const archived = useArchivedModels(showArchived);
  const models = showArchived ? archived : active;
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState<DriftStatus | "all">("all");
  const [view, setView] = useState<"cards" | "table">(readView);
  const createOpen = params.get("create") === "1";
  const setCreateOpen = (open: boolean) => {
    const next = new URLSearchParams(params);
    if (open) next.set("create", "1");
    else next.delete("create");
    setParams(next, { replace: true });
  };

  const setShowArchived = (show: boolean) => {
    const next = new URLSearchParams(params);
    if (show) next.set("archived", "1");
    else next.delete("archived");
    setParams(next, { replace: true });
    setStatus("all");
  };

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEYS.modelsView, view);
    } catch {
      /* ignore */
    }
  }, [view]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (models.data ?? []).filter(
      (m) =>
        (status === "all" || m.drift_status === status) &&
        (!q ||
          `${m.name} ${m.display_name} ${m.description ?? ""} ${m.dataset}`
            .toLowerCase()
            .includes(q)),
    );
  }, [models.data, query, status]);

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: models.data?.length ?? 0 };
    for (const m of models.data ?? []) c[m.drift_status] = (c[m.drift_status] ?? 0) + 1;
    return c;
  }, [models.data]);

  return (
    <>
      <PageHeader
        title="Models"
        description="Every registered model with its champion, challenger and live health. Open a model to manage versions, monitoring and automation."
        actions={
          <PermissionGate capability="train">
            <Button variant="primary" size="sm" onClick={() => setCreateOpen(true)}>
              <Plus /> Create model
            </Button>
          </PermissionGate>
        }
      />
      <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-center">
        <div className="relative w-full md:w-72">
          <Search
            className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden
          />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search models…"
            aria-label="Search models"
            className="h-8 pl-8 text-[13px]"
          />
        </div>
        <div className="flex items-center gap-3 overflow-x-auto">
          <Segmented
            label="Filter by drift status"
            value={status}
            onChange={setStatus}
            options={(["all", "healthy", "warning", "drifting"] as const).map((s) => ({
              value: s,
              label: (
                <>
                  <span className="capitalize">{s}</span>
                  <span className="tabular text-muted-foreground">{counts[s] ?? 0}</span>
                </>
              ),
            }))}
          />
        </div>
        <div className="flex items-center gap-3 md:ml-auto">
          <Segmented
            label="Show models"
            value={showArchived ? "archived" : "active"}
            onChange={(v) => setShowArchived(v === "archived")}
            options={[
              { value: "active", label: "In use" },
              { value: "archived", label: "Archived" },
            ]}
          />
          <Segmented
            label="View"
            value={view}
            onChange={setView}
            options={[
              { value: "cards", label: "", icon: <LayoutGrid />, ariaLabel: "Card view" },
              { value: "table", label: "", icon: <List />, ariaLabel: "Table view" },
            ]}
          />
        </div>
      </div>

      {models.isError ? (
        <Card>
          <ErrorState error={models.error} onRetry={() => models.refetch()} />
        </Card>
      ) : models.isPending ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <Skeleton key={i} className="h-[232px] rounded-xl" />
          ))}
        </div>
      ) : (models.data ?? []).length === 0 && showArchived ? (
        <Card>
          <EmptyState
            icon={Archive}
            title="No archived models"
            description="Archive a model from its page when it is no longer needed. Its history is kept and you can restore it."
          />
        </Card>
      ) : (models.data ?? []).length === 0 ? (
        <Card>
          <EmptyState
            icon={Boxes}
            title="No models yet"
            description="Create your first model from a builtin dataset. Driftwise trains it, registers it in MLflow and starts serving the champion."
            action={
              <PermissionGate capability="train">
                <Button variant="primary" size="sm" onClick={() => setCreateOpen(true)}>
                  <Plus /> Create model
                </Button>
              </PermissionGate>
            }
          />
        </Card>
      ) : filtered.length === 0 ? (
        <Card>
          <EmptyState
            icon={Search}
            title="No models match"
            description="Try a different search or clear the status filter."
            action={
              <Button
                size="sm"
                onClick={() => {
                  setQuery("");
                  setStatus("all");
                }}
              >
                Clear filters
              </Button>
            }
          />
        </Card>
      ) : view === "cards" ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((m) => (
            <ModelCard key={m.name} m={m} />
          ))}
        </div>
      ) : (
        <Card className="overflow-hidden">
          <DataTable
            data={filtered}
            columns={columns}
            getRowId={(m) => m.name}
            onRowClick={(m) => navigate(`/models/${m.name}`)}
            caption="Models"
          />
        </Card>
      )}
      <CreateModelDialog open={createOpen} onOpenChange={setCreateOpen} />
    </>
  );
}
