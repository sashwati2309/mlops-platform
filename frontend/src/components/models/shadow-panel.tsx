import { Check, Ghost, Play, Square, TriangleAlert, X } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { toast } from "sonner";
import { formatActor } from "@/components/common/event-item";
import { PermissionGate } from "@/components/common/permission-gate";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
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
import { errorMessage } from "@/lib/api/errors";
import {
  useShadowRows,
  useShadowTests,
  useStartShadowTest,
  useStopShadowTest,
  useVersions,
} from "@/lib/api/hooks";
import type {
  ModelDetail,
  ModelVersion,
  ShadowCheck,
  ShadowReason,
  ShadowTest,
} from "@/lib/api/types";
import { formatDateTime, formatDeltaPp, formatMs, formatNumber, formatPercent } from "@/lib/format";
import { toastError } from "@/lib/notify";
import { cn } from "@/lib/utils";

/** Shadow verdict code → short label (backend `core/shadow.py`). */
export const SHADOW_REASON_LABEL: Readonly<Record<ShadowReason, string>> = {
  passed: "Passed",
  too_few_samples: "Collecting rows",
  too_few_labels: "Waiting for labels",
  low_agreement: "Low agreement",
  accuracy_dropped: "Less accurate",
};

const FINISH_LABEL: Readonly<Record<string, string>> = {
  manual: "stopped by hand",
  budget: "request budget used",
  time: "end time reached",
  evidence: "enough rows collected",
  promoted: "the version was promoted",
  replaced: "a newer candidate replaced it",
  archived: "the model was archived",
};

const CHECK_LABEL: Readonly<Record<ShadowCheck["name"], string>> = {
  samples: "Rows scored by both",
  labels: "Labelled rows",
  agreement: "Agreement",
  accuracy_delta: "Accuracy vs champion",
};

function formatCheckValue(check: ShadowCheck, value: number | null): string {
  if (value === null) return "—";
  if (check.name === "agreement") return formatPercent(value);
  if (check.name === "accuracy_delta") return formatDeltaPp(value);
  return formatNumber(value);
}

/** "Running", "Completed" or "Stopped" with the verdict as the tone once it ended. */
function StatusBadges({ test }: { test: ShadowTest }) {
  const v = test.verdict;
  return (
    <span className="flex flex-wrap items-center gap-1.5">
      {test.status === "running" ? (
        <Badge variant="info" dot pulse>
          Running
        </Badge>
      ) : (
        <Badge variant="neutral">{test.status === "completed" ? "Completed" : "Stopped"}</Badge>
      )}
      <Badge
        variant={
          v.passed
            ? "success"
            : v.reason === "too_few_samples" || v.reason === "too_few_labels"
              ? "neutral"
              : "danger"
        }
      >
        {SHADOW_REASON_LABEL[v.reason] ?? v.reason}
      </Badge>
    </span>
  );
}

function Stat({
  label,
  children,
  note,
}: {
  label: string;
  children: React.ReactNode;
  note?: React.ReactNode;
}) {
  return (
    <div className="bg-card p-3">
      <p className="text-[11px] text-muted-foreground">{label}</p>
      <div className="tabular mt-1 text-sm font-semibold">{children}</div>
      {note && <p className="mt-0.5 text-[11px] text-muted-foreground">{note}</p>}
    </div>
  );
}

function describeLimits(test: ShadowTest): string {
  const parts = [`${formatPercent(test.sample_rate, 0)} of live requests`];
  if (test.max_requests != null) parts.push(`up to ${formatNumber(test.max_requests)} requests`);
  if (test.ends_at) parts.push(`until ${formatDateTime(test.ends_at)}`);
  return parts.join(" · ");
}

/** One shadow test with its live comparison, the policy's checks and the latest disagreements. */
export function ShadowTestCard({ test, modelName }: { test: ShadowTest; modelName: string }) {
  const stop = useStopShadowTest(modelName);
  const [showRows, setShowRows] = useState(false);
  const s = test.stats;
  const running = test.status === "running";
  const progress = Math.min(100, (s.samples / Math.max(1, test.rule.min_samples)) * 100);

  const onStop = async () => {
    try {
      await stop.mutateAsync(test.id);
      toast.success(`Shadow test #${test.id} stopped`);
    } catch (err) {
      toastError(err, { title: "Couldn't stop the shadow test" });
    }
  };

  return (
    <Card>
      <CardHeader className="max-sm:flex-col">
        <div className="flex min-w-0 gap-3">
          <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-info-soft text-info">
            <Ghost className="size-4" aria-hidden />
          </span>
          <div className="min-w-0 space-y-1">
            <CardTitle className="flex flex-wrap items-center gap-2">
              <span>
                Shadow test #{test.id} ·{" "}
                <Link
                  to={`/models/${modelName}/versions/${test.version}`}
                  className="hover:text-brand hover:underline"
                >
                  v{test.version}
                </Link>{" "}
                against champion v{test.champion_version ?? "—"}
              </span>
              <StatusBadges test={test} />
            </CardTitle>
            <CardDescription>
              {describeLimits(test)}
              {test.origin === "gate" ? " · started by the promotion gate" : ""}
              {test.auto_promote ? " · promotes the version when it passes" : ""}
            </CardDescription>
          </div>
        </div>
        {running && (
          <PermissionGate capability="shadow">
            <Button variant="secondary" size="sm" onClick={onStop} loading={stop.isPending}>
              <Square /> Stop
            </Button>
          </PermissionGate>
        )}
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-border bg-border lg:grid-cols-4">
          <Stat
            label="Agreement"
            note={`${formatNumber(s.agreements)} of ${formatNumber(s.samples)} rows`}
          >
            {formatPercent(s.agreement_rate)}
          </Stat>
          <Stat
            label="Accuracy · champion → shadow"
            note={
              s.labeled
                ? `${formatNumber(s.labeled)} labelled rows · ${formatDeltaPp(s.accuracy_delta)}`
                : "No labelled rows yet"
            }
          >
            {formatPercent(s.champion_accuracy)} → {formatPercent(s.shadow_accuracy)}
          </Stat>
          <Stat
            label="Latency per row · mean"
            note={`p95 ${formatMs(s.champion_latency.p95_ms)} → ${formatMs(s.shadow_latency.p95_ms)}`}
          >
            {formatMs(s.champion_latency.mean_ms)} → {formatMs(s.shadow_latency.mean_ms)}
          </Stat>
          <Stat
            label="Requests scored"
            note={
              test.dropped || test.errors
                ? `${formatNumber(test.dropped)} dropped · ${formatNumber(test.errors)} failed`
                : "none dropped or failed"
            }
          >
            {formatNumber(test.requests_sampled)}
          </Stat>
        </div>

        {running && !test.verdict.passed && test.verdict.reason === "too_few_samples" && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-[11px] text-muted-foreground">
              <span>Rows collected for a verdict</span>
              <span className="tabular">
                {formatNumber(s.samples)} / {formatNumber(test.rule.min_samples)}
              </span>
            </div>
            <Progress value={progress} label="Rows collected for a verdict" />
          </div>
        )}

        <div>
          <p className="mb-2 text-xs font-medium text-muted-foreground">
            {test.required_by_gate
              ? "What the promotion gate requires (model policy)"
              : "Checks from the model policy"}
          </p>
          <ul className="grid gap-1.5 sm:grid-cols-2">
            {test.verdict.checks.map((c) => (
              <li
                key={c.name}
                className="flex items-center justify-between gap-3 rounded-md border border-border px-3 py-2 text-[13px]"
              >
                <span className="flex items-center gap-2">
                  {c.passed ? (
                    <Check className="size-3.5 text-success" aria-label="Met" />
                  ) : (
                    <X className="size-3.5 text-danger" aria-label="Not met" />
                  )}
                  {CHECK_LABEL[c.name]}
                </span>
                <span className="tabular text-muted-foreground">
                  {formatCheckValue(c, c.actual)}{" "}
                  <span className="text-[11px]">(needs ≥ {formatCheckValue(c, c.required)})</span>
                </span>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-[13px] text-muted-foreground">
            {test.verdict.message.charAt(0).toUpperCase() + test.verdict.message.slice(1)}.
          </p>
        </div>

        {test.errors > 0 && test.last_error && (
          <p className="flex items-start gap-2 rounded-md bg-warning-soft/60 px-3 py-2 text-[13px] text-warning">
            <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
            <span>
              The shadow version failed on {formatNumber(test.errors)} request
              {test.errors === 1 ? "" : "s"}: <code className="text-xs">{test.last_error}</code>.
              The champion answered every one of them.
            </span>
          </p>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>
            Started <TimeAgo value={test.started_at} /> by {formatActor(test.started_by)}
            {test.finished_at && (
              <>
                {" "}
                · ended <TimeAgo value={test.finished_at} />
                {test.finish_reason ? ` (${FINISH_LABEL[test.finish_reason]})` : ""}
              </>
            )}
            {test.result?.promoted ? " · promoted" : ""}
          </span>
          {s.samples > s.agreements && (
            <Button variant="ghost" size="xs" onClick={() => setShowRows((v) => !v)}>
              {showRows ? "Hide disagreements" : `Show disagreements (${s.samples - s.agreements})`}
            </Button>
          )}
        </div>
        {showRows && <Disagreements modelName={modelName} test={test} />}
      </CardContent>
    </Card>
  );
}

function Disagreements({ modelName, test }: { modelName: string; test: ShadowTest }) {
  const rows = useShadowRows(
    modelName,
    test.id,
    { disagreements: true, limit: 10 },
    { live: test.status === "running" },
  );
  if (rows.isPending) return <Skeleton className="h-32 rounded-lg" />;
  const items = rows.data?.items ?? [];
  return (
    <TableContainer className="rounded-lg border border-border">
      <Table>
        <caption className="sr-only">Rows where the two versions disagree</caption>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>When</TableHead>
            <TableHead>Champion v{test.champion_version}</TableHead>
            <TableHead>Shadow v{test.version}</TableHead>
            <TableHead>Label</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {items.map((r) => (
            <TableRow key={r.prediction_id}>
              <TableCell className="text-xs text-muted-foreground">
                <TimeAgo value={r.created_at} />
              </TableCell>
              <TableCell className={cn(r.label === r.champion_prediction && "text-success")}>
                {r.champion_prediction}
              </TableCell>
              <TableCell className={cn(r.label === r.shadow_prediction && "text-success")}>
                {r.shadow_prediction}
              </TableCell>
              <TableCell className="text-muted-foreground">{r.label ?? "—"}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

const DURATIONS = [
  { value: "none", label: "No end time", hours: 0 },
  { value: "1", label: "1 hour", hours: 1 },
  { value: "24", label: "1 day", hours: 24 },
  { value: "72", label: "3 days", hours: 72 },
  { value: "168", label: "7 days", hours: 168 },
];

/** Start a shadow test: version, sample rate, optional request budget and duration. */
export function StartShadowDialog({
  model,
  versions,
  defaultVersion,
  open,
  onOpenChange,
}: {
  model: ModelDetail;
  versions: ModelVersion[];
  defaultVersion?: number;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        {/* Mounted with the dialog, so the form starts fresh on every open. */}
        <StartShadowBody
          model={model}
          versions={versions}
          defaultVersion={defaultVersion}
          onDone={() => onOpenChange(false)}
        />
      </DialogContent>
    </Dialog>
  );
}

function StartShadowBody({
  model,
  versions,
  defaultVersion,
  onDone,
}: {
  model: ModelDetail;
  versions: ModelVersion[];
  defaultVersion?: number;
  onDone: () => void;
}) {
  const start = useStartShadowTest(model.name);
  const choices = versions.filter((v) => !v.aliases.includes("champion"));
  const initial =
    defaultVersion ??
    choices.find((v) => v.aliases.includes("challenger"))?.version ??
    choices[0]?.version;
  const [version, setVersion] = useState(initial ? String(initial) : "");
  const [percent, setPercent] = useState("25");
  const [budget, setBudget] = useState("");
  const [duration, setDuration] = useState("24");
  const [error, setError] = useState<string | null>(null);

  const rate = Number(percent) / 100;
  const rateError = !(rate > 0 && rate <= 1) ? "Between 1 and 100 percent" : undefined;
  const budgetValue = budget.trim() ? Number(budget) : null;
  const budgetError =
    budgetValue !== null && !(Number.isInteger(budgetValue) && budgetValue >= 1)
      ? "A whole number of requests, at least 1"
      : undefined;

  const submit = async () => {
    if (!version || rateError || budgetError) return;
    const hours = DURATIONS.find((d) => d.value === duration)?.hours ?? 0;
    try {
      const test = await start.mutateAsync({
        version: Number(version),
        sample_rate: rate,
        max_requests: budgetValue,
        ends_at: hours ? new Date(Date.now() + hours * 3_600_000).toISOString() : null,
      });
      toast.success(`Shadow test #${test.id} started`, {
        description: `v${test.version} now scores ${formatPercent(test.sample_rate, 0)} of live requests in the background.`,
      });
      onDone();
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <Ghost className="size-4 text-info" aria-hidden /> Start a shadow test
        </DialogTitle>
        <DialogDescription>
          The version also scores a share of live requests to{" "}
          <span className="font-medium text-foreground">{model.display_name}</span>, after the
          champion has answered. Callers only ever get the champion&apos;s answer, and a slow or
          failing shadow never holds them up.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        <Field label="Version" htmlFor="shadow-version">
          <Select value={version} onValueChange={setVersion}>
            <SelectTrigger id="shadow-version">
              <SelectValue placeholder="Choose a version" />
            </SelectTrigger>
            <SelectContent>
              {choices.map((v) => (
                <SelectItem key={v.version} value={String(v.version)}>
                  v{v.version}
                  {v.aliases.includes("challenger") ? " · challenger" : ""}
                  {v.status === "rejected" ? " · rejected" : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field
            label="Share of requests (%)"
            htmlFor="shadow-rate"
            error={rateError}
            hint="Sampled per request, at random."
          >
            <Input
              id="shadow-rate"
              type="number"
              min={1}
              max={100}
              value={percent}
              onChange={(e) => setPercent(e.target.value)}
              aria-invalid={!!rateError}
            />
          </Field>
          <Field
            label="Request budget"
            htmlFor="shadow-budget"
            optional
            error={budgetError}
            hint="Completes after this many."
          >
            <Input
              id="shadow-budget"
              type="number"
              min={1}
              placeholder="No limit"
              value={budget}
              onChange={(e) => setBudget(e.target.value)}
              aria-invalid={!!budgetError}
            />
          </Field>
        </div>
        <Field label="Runs for" htmlFor="shadow-duration">
          <Select value={duration} onValueChange={setDuration}>
            <SelectTrigger id="shadow-duration">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {DURATIONS.map((d) => (
                <SelectItem key={d.value} value={d.value}>
                  {d.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        {model.policy.require_shadow && (
          <p className="rounded-md bg-subtle px-3 py-2 text-[13px] text-muted-foreground">
            This model&apos;s policy requires a passed shadow test before the gate promotes a
            candidate: at least {formatNumber(model.policy.shadow_min_samples)} rows
            {model.policy.shadow_min_agreement
              ? ` and ${formatPercent(model.policy.shadow_min_agreement, 0)} agreement`
              : ""}
            .
          </p>
        )}
        {error && (
          <p role="alert" className="text-[13px] text-danger">
            {error}
          </p>
        )}
      </DialogBody>
      <DialogFooter>
        <Button variant="ghost" onClick={onDone}>
          Cancel
        </Button>
        <Button
          variant="primary"
          onClick={submit}
          loading={start.isPending}
          disabled={!version || !!rateError || !!budgetError}
        >
          <Play /> Start test
        </Button>
      </DialogFooter>
    </>
  );
}

/**
 * Shadow tests of a model (or of one version): the running or newest one in full, older ones as
 * a short list, and a button to start one. Polls while a test runs.
 */
export function ShadowPanel({
  model,
  version,
}: {
  model: ModelDetail;
  /** Only tests of this version (version page). */
  version?: number;
}) {
  const tests = useShadowTests(model.name, version ? { version, limit: 5 } : { limit: 5 });
  const versions = useVersions(model.name).data ?? [];
  const [open, setOpen] = useState(false);
  const items = tests.data?.items ?? [];
  const current = items.find((t) => t.status === "running") ?? items[0];
  const older = items.filter((t) => t !== current);
  const running = items.some((t) => t.status === "running");
  const isChampion = version !== undefined && version === model.champion?.version;
  const candidates = versions.filter((v) => !v.aliases.includes("champion"));
  const canStart =
    !model.archived_at && !!model.champion && !running && candidates.length > 0 && !isChampion;

  if (tests.isPending) return <Skeleton className="h-40 rounded-xl" />;
  if (tests.isError) return null; // the rest of the page still works
  // Nothing to shadow and nothing to show: stay out of the way.
  if (!current && !canStart) return null;

  const startButton = canStart ? (
    <PermissionGate capability="shadow">
      <Button variant="secondary" size="sm" onClick={() => setOpen(true)}>
        <Ghost /> Start shadow test
      </Button>
    </PermissionGate>
  ) : null;

  return (
    <section aria-label="Shadow tests" className="space-y-3">
      {current ? (
        <ShadowTestCard test={current} modelName={model.name} />
      ) : (
        <Card className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center">
          <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-info-soft text-info">
            <Ghost className="size-4" aria-hidden />
          </span>
          <div className="flex-1">
            <p className="text-[13px] font-medium">
              {version ? `No shadow test of v${version} yet` : "No shadow test yet"}
            </p>
            <p className="text-[13px] text-muted-foreground">
              Let a version answer live requests in the background, next to the champion, and
              compare agreement, accuracy and latency before you promote it.
            </p>
          </div>
          {startButton}
        </Card>
      )}
      {current && (older.length > 0 || startButton) && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <ul className="flex flex-wrap gap-2 text-xs text-muted-foreground">
            {older.map((t) => (
              <li key={t.id} className="rounded-md border border-border px-2 py-1">
                #{t.id} · v{t.version} · {SHADOW_REASON_LABEL[t.verdict.reason]} ·{" "}
                <TimeAgo value={t.started_at} />
              </li>
            ))}
          </ul>
          {startButton}
        </div>
      )}
      {open && (
        <StartShadowDialog
          model={model}
          versions={versions}
          defaultVersion={version && !isChampion ? version : undefined}
          open={open}
          onOpenChange={setOpen}
        />
      )}
    </section>
  );
}
