import { Check, ListChecks, PanelRightOpen, X } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Explanation } from "@/components/common/explanation";
import { IfFeature } from "@/components/common/feature-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Pagination } from "@/components/ui/data-table";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { EmptyState } from "@/components/ui/empty-state";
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
import { Tooltip } from "@/components/ui/tooltip";
import { toastError } from "@/lib/notify";
import { useFeedback, usePredictions } from "@/lib/api/hooks";
import type { ModelDetail, Prediction } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDateTime, formatMs, formatNumber, formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";

const PAGE = 15;

export function CorrectnessIcon({ correct }: { correct: boolean | null }) {
  if (correct === null) return <span className="text-xs text-muted-foreground">—</span>;
  return correct ? (
    <span
      className="inline-flex size-5 items-center justify-center rounded-full bg-success-soft text-success"
      title="Correct"
    >
      <Check className="size-3" aria-hidden />
      <span className="sr-only">Correct</span>
    </span>
  ) : (
    <span
      className="inline-flex size-5 items-center justify-center rounded-full bg-danger-soft text-danger"
      title="Incorrect"
    >
      <X className="size-3" aria-hidden />
      <span className="sr-only">Incorrect</span>
    </span>
  );
}

function FeatureSummary({ features }: { features: Record<string, number> }) {
  const entries = Object.entries(features);
  const shown = entries.slice(0, 3);
  return (
    <Tooltip
      content={
        <div className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 font-mono text-[11px]">
          {entries.slice(0, 14).map(([k, v]) => (
            <span key={k} className="contents">
              <span className="text-muted-foreground">{k}</span>
              <span className="text-right">{v}</span>
            </span>
          ))}
          {entries.length > 14 && (
            <span className="col-span-2 text-muted-foreground">… {entries.length - 14} more</span>
          )}
        </div>
      }
    >
      <button
        type="button"
        className="block max-w-[260px] cursor-default truncate rounded text-left font-mono text-[11px] text-muted-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {shown.map(([k, v]) => `${k}=${v}`).join("  ")}
        {entries.length > 3 ? "  …" : ""}
      </button>
    </Tooltip>
  );
}

function LabelCell({
  p,
  classes,
  modelName,
}: {
  p: Prediction;
  classes: string[];
  modelName: string;
}) {
  const { can } = useAuth();
  const feedback = useFeedback(modelName);
  if (!can("feedback")) {
    return p.label ? (
      <span className="font-mono text-xs">{p.label}</span>
    ) : (
      <span className="text-xs text-muted-foreground">Unlabelled</span>
    );
  }
  return (
    <Select
      value={p.label ?? undefined}
      onValueChange={async (label) => {
        try {
          const updated = await feedback.mutateAsync({ id: p.id, label });
          toast.success(
            updated.correct
              ? "Labelled — prediction was correct"
              : "Labelled — prediction was wrong",
            { description: `Ground truth "${label}" recorded for ${p.id.slice(0, 8)}.` },
          );
        } catch (err) {
          toastError(err, { title: "Couldn't record the label" });
        }
      }}
    >
      <SelectTrigger
        size="sm"
        className={cn(
          "h-7 w-32 font-mono text-xs max-sm:w-28 max-sm:px-2",
          !p.label && "border-dashed",
        )}
        aria-label={`Ground-truth label for prediction ${p.id.slice(0, 8)}`}
      >
        <SelectValue placeholder="Add label" />
      </SelectTrigger>
      <SelectContent>
        {classes.map((c) => (
          <SelectItem key={c} value={c} className="font-mono text-xs">
            {c}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function FeatureList({ features }: { features: Record<string, number> }) {
  return (
    <dl className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 font-mono text-xs">
      {Object.entries(features).map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="truncate text-muted-foreground" title={k}>
            {k}
          </dt>
          <dd className="text-right">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function PredictionDialog({ p, onClose }: { p: Prediction; onClose: () => void }) {
  const { can } = useAuth();
  const inputs = <FeatureList features={p.features} />;
  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>
            Prediction <span className="font-mono">{p.prediction}</span>
          </DialogTitle>
          <DialogDescription>
            By version {p.model_version}, {formatDateTime(p.created_at)}
          </DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-3">
          <IfFeature feature="explanations" fallback={inputs}>
            {can("predict") ? (
              <>
                <h3 className="text-sm font-semibold">Why this prediction?</h3>
                <Explanation model={p.model_name} version={p.model_version} instance={p.features} />
              </>
            ) : (
              <>
                <p className="text-xs text-muted-foreground">
                  Explaining a prediction needs the Editor role.
                </p>
                {inputs}
              </>
            )}
          </IfFeature>
        </DialogBody>
      </DialogContent>
    </Dialog>
  );
}

export function PredictionsTab({ model }: { model: ModelDetail }) {
  const [filter, setFilter] = useState<"all" | "labeled" | "unlabeled">("all");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<Prediction | null>(null);
  const labeled = filter === "all" ? undefined : filter === "labeled";
  const q = usePredictions(model.name, { limit: PAGE, offset: page * PAGE, labeled });

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-3 border-b border-border px-5 py-3">
        <div>
          <h2 className="text-sm font-semibold">Prediction log</h2>
          <p className="text-[13px] text-muted-foreground">
            Every request served, with ground truth when it arrives. Labels feed live accuracy and
            retraining.
          </p>
        </div>
        <Segmented
          className="sm:ml-auto"
          label="Filter predictions"
          value={filter}
          onChange={(v) => {
            setFilter(v);
            setPage(0);
          }}
          options={[
            { value: "all", label: "All" },
            { value: "labeled", label: "Labelled" },
            { value: "unlabeled", label: "Unlabelled" },
          ]}
        />
      </div>
      {q.isError ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} back={null} />
      ) : (
        <>
          <TableContainer>
            <Table>
              <caption className="sr-only">Predictions for {model.name}</caption>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Time</TableHead>
                  <TableHead>Prediction</TableHead>
                  <TableHead className="text-right max-sm:hidden">Confidence</TableHead>
                  <TableHead className="max-sm:hidden">Features</TableHead>
                  <TableHead>Ground truth</TableHead>
                  <TableHead className="text-center max-sm:hidden">Correct</TableHead>
                  <TableHead className="text-right max-sm:hidden">Latency</TableHead>
                  <TableHead className="max-sm:hidden">Source</TableHead>
                  <TableHead className="max-sm:hidden">
                    <span className="sr-only">Details</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className={cn(q.isPlaceholderData && "opacity-60 transition-opacity")}>
                {q.isPending
                  ? Array.from({ length: 8 }).map((_, i) => (
                      <TableRow key={i}>
                        {Array.from({ length: 9 }).map((__, j) => (
                          <TableCell key={j}>
                            <Skeleton className="h-4 w-20" />
                          </TableCell>
                        ))}
                      </TableRow>
                    ))
                  : q.data.items.map((p) => {
                      const conf = p.probabilities
                        ? Math.max(...Object.values(p.probabilities))
                        : null;
                      return (
                        <TableRow key={p.id}>
                          <TableCell className="whitespace-nowrap">
                            <span title={formatDateTime(p.created_at)}>
                              <TimeAgo value={p.created_at} />
                            </span>
                            <p className="font-mono text-[10px] text-muted-foreground">
                              {p.id.slice(0, 8)} · v{p.model_version}
                            </p>
                          </TableCell>
                          <TableCell>
                            <span className="font-mono text-xs font-medium max-sm:hidden">
                              {p.prediction}
                            </span>
                            {/* No room for a details column on a phone. */}
                            <button
                              type="button"
                              className="min-h-8 rounded-sm text-left sm:hidden"
                              onClick={() => setSelected(p)}
                              aria-label={`Details of prediction ${p.id.slice(0, 8)}: ${p.prediction}`}
                            >
                              <span className="block font-mono text-xs font-medium underline decoration-dotted underline-offset-4">
                                {p.prediction}
                              </span>
                              {conf !== null && (
                                <span className="tabular block text-[11px] text-muted-foreground">
                                  {formatPercent(conf, 0)}
                                </span>
                              )}
                            </button>
                          </TableCell>
                          <TableCell className="tabular text-right max-sm:hidden">
                            {conf !== null ? (
                              <span className={cn(conf < 0.6 && "text-warning")}>
                                {formatPercent(conf, 0)}
                              </span>
                            ) : (
                              "—"
                            )}
                          </TableCell>
                          <TableCell className="max-sm:hidden">
                            <FeatureSummary features={p.features} />
                          </TableCell>
                          <TableCell>
                            <LabelCell p={p} classes={model.class_names} modelName={model.name} />
                          </TableCell>
                          <TableCell className="text-center max-sm:hidden">
                            <CorrectnessIcon correct={p.correct} />
                          </TableCell>
                          <TableCell className="tabular text-right text-muted-foreground max-sm:hidden">
                            {formatMs(p.latency_ms)}
                          </TableCell>
                          <TableCell className="max-sm:hidden">
                            <Badge
                              variant={
                                p.source === "ui"
                                  ? "brand"
                                  : p.source === "simulator"
                                    ? "neutral"
                                    : "outline"
                              }
                            >
                              {p.source}
                            </Badge>
                          </TableCell>
                          <TableCell className="pl-0 text-right max-sm:hidden">
                            <Button
                              size="icon-sm"
                              variant="ghost"
                              onClick={() => setSelected(p)}
                              aria-label={`Details of prediction ${p.id.slice(0, 8)}`}
                            >
                              <PanelRightOpen />
                            </Button>
                          </TableCell>
                        </TableRow>
                      );
                    })}
              </TableBody>
            </Table>
          </TableContainer>
          {q.data && q.data.items.length === 0 && (
            <EmptyState
              icon={ListChecks}
              title={filter === "unlabeled" ? "Everything is labelled" : "No predictions yet"}
              description="Requests to POST /models/{name}/predict show up here."
            />
          )}
          {q.data && q.data.total > PAGE && (
            <Pagination
              page={page}
              pageCount={Math.ceil(q.data.total / PAGE)}
              total={q.data.total}
              pageSize={PAGE}
              onPageChange={setPage}
            />
          )}
          {q.data && <p className="sr-only">{formatNumber(q.data.total)} predictions</p>}
        </>
      )}
      {selected && <PredictionDialog p={selected} onClose={() => setSelected(null)} />}
    </Card>
  );
}
