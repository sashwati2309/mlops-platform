import { ArrowRight, Crown, RotateCcw } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { MetricDelta } from "@/components/common/metric-delta";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { errorMessage } from "@/lib/api/errors";
import { toastError } from "@/lib/notify";
import { usePromote, useRollback } from "@/lib/api/hooks";
import type { ModelVersion, VersionRef } from "@/lib/api/types";
import { formatMetric, metricLabel } from "@/lib/format";

const KEY_METRICS = ["accuracy", "f1_macro", "log_loss"];

function MetricsCompare({
  from,
  to,
}: {
  from: Pick<ModelVersion, "metrics" | "version"> | VersionRef | null;
  to: Pick<ModelVersion, "metrics" | "version">;
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-border">
      <div className="grid grid-cols-[1fr_auto_auto_auto] items-center gap-x-4 bg-subtle px-3 py-2 text-[11px] font-medium text-muted-foreground">
        <span>Metric</span>
        <span className="text-right">Champion{from ? ` v${from.version}` : ""}</span>
        <span className="text-right">v{to.version}</span>
        <span className="w-20 text-right">Change</span>
      </div>
      {KEY_METRICS.map((m) => {
        const a = from?.metrics[m];
        const b = to.metrics[m];
        return (
          <div
            key={m}
            className="grid grid-cols-[1fr_auto_auto_auto] items-center gap-x-4 border-t border-border px-3 py-2 text-[13px]"
          >
            <span className="text-muted-foreground">{metricLabel(m)}</span>
            <span className="tabular text-right">{formatMetric(m, a)}</span>
            <span className="tabular text-right font-medium">{formatMetric(m, b)}</span>
            <span className="w-20 text-right">
              <MetricDelta metric={m} delta={a !== undefined && b !== undefined ? b - a : null} />
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function PromoteDialog({
  modelName,
  version,
  champion,
  open,
  onOpenChange,
}: {
  modelName: string;
  version: ModelVersion | null;
  champion: VersionRef | ModelVersion | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  if (!version) return null;
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        {/* Body mounts with the dialog, so its form state resets on every open. */}
        <PromoteBody
          modelName={modelName}
          version={version}
          champion={champion}
          onDone={() => onOpenChange(false)}
        />
      </DialogContent>
    </Dialog>
  );
}

function PromoteBody({
  modelName,
  version,
  champion,
  onDone,
}: {
  modelName: string;
  version: ModelVersion;
  champion: VersionRef | ModelVersion | null;
  onDone: () => void;
}) {
  const promote = usePromote(modelName);
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const needsReason = version.status === "rejected";

  const submit = async () => {
    if (needsReason && !reason.trim()) {
      setError(
        "This version was rejected by the promotion gate — explain why you are overriding it.",
      );
      return;
    }
    try {
      await promote.mutateAsync({ version: version.version, reason: reason.trim() || undefined });
      toast.success(`v${version.version} is now the champion`, {
        description: "Serving picks up the new alias within seconds.",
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
          <Crown className="size-4 text-brand" aria-hidden /> Promote v{version.version} to champion
        </DialogTitle>
        <DialogDescription>
          The <code className="rounded bg-muted px-1 text-foreground">champion</code> alias of{" "}
          <span className="font-medium text-foreground">{modelName}</span> moves to v
          {version.version}
          {champion ? (
            <>
              . The current champion v{champion.version} is archived and kept as{" "}
              <code className="rounded bg-muted px-1 text-foreground">previous</code> for one-click
              rollback.
            </>
          ) : (
            "."
          )}
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        <MetricsCompare from={champion} to={version} />
        <Field
          label="Reason"
          htmlFor="promote-reason"
          optional={!needsReason}
          error={error ?? undefined}
          hint="Recorded on the version and in the activity log."
        >
          <Textarea
            id="promote-reason"
            rows={3}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="e.g. Reviewed the confusion matrix with the clinical lead; recall on malignant improved."
            aria-invalid={!!error}
          />
        </Field>
      </DialogBody>
      <DialogFooter>
        <Button variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button variant="primary" size="sm" onClick={submit} loading={promote.isPending}>
          Promote v{version.version} <ArrowRight />
        </Button>
      </DialogFooter>
    </>
  );
}

export function RollbackDialog({
  modelName,
  current,
  target,
  open,
  onOpenChange,
}: {
  modelName: string;
  current: ModelVersion | null;
  target: ModelVersion | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  if (!target) return null;
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md">
        <RollbackBody
          modelName={modelName}
          current={current}
          target={target}
          onDone={() => onOpenChange(false)}
        />
      </DialogContent>
    </Dialog>
  );
}

function RollbackBody({
  modelName,
  current,
  target,
  onDone,
}: {
  modelName: string;
  current: ModelVersion | null;
  target: ModelVersion;
  onDone: () => void;
}) {
  const rollback = useRollback(modelName);
  const [reason, setReason] = useState("");
  const submit = async () => {
    try {
      await rollback.mutateAsync({ version: target.version, reason: reason.trim() || undefined });
      toast.success(`Rolled back to v${target.version}`, {
        description: `v${current?.version ?? "?"} is no longer serving.`,
      });
      onDone();
    } catch (err) {
      toastError(err, { title: "Rollback failed" });
    }
  };
  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <RotateCcw className="size-4 text-warning" aria-hidden /> Roll back to v{target.version}?
        </DialogTitle>
        <DialogDescription>
          Production traffic for <span className="font-medium text-foreground">{modelName}</span>{" "}
          switches from v{current?.version} back to v{target.version} immediately. You can promote v
          {current?.version} again later.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        {current && <MetricsCompare from={current} to={target} />}
        <Field
          label="Reason"
          htmlFor="rollback-reason"
          optional
          hint="Recorded in the activity log."
        >
          <Textarea
            id="rollback-reason"
            rows={2}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="e.g. Latency regression after promotion."
          />
        </Field>
      </DialogBody>
      <DialogFooter>
        <Button variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button variant="danger" size="sm" onClick={submit} loading={rollback.isPending}>
          <RotateCcw /> Roll back
        </Button>
      </DialogFooter>
    </>
  );
}
