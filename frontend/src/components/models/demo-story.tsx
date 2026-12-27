import { CheckCircle2, Circle, FlaskConical, Loader2, MinusCircle, X, XCircle } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { toast } from "sonner";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button, type ButtonProps } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  AlertDialog,
  AlertDialogBody,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/dialog";
import { Segmented } from "@/components/ui/segmented";
import { usePolicy, useDemoStory, useStartDemoStory } from "@/lib/api/hooks";
import type { DemoStory, DemoStoryStep, DemoStoryStepState } from "@/lib/api/types";
import { toastError } from "@/lib/notify";
import { cn } from "@/lib/utils";

/** How long a finished story stays on the model page and the map. */
const SHOW_FINISHED_MS = 30 * 60_000;
const N = 600;

const STRENGTHS = {
  mild: { label: "Mild", drift: 0.4 },
  strong: { label: "Strong", drift: 0.7 },
  extreme: { label: "Extreme", drift: 1 },
} as const;
type Strength = keyof typeof STRENGTHS;

/**
 * "Simulate drift": for editors, behind the `simulate_drift` switch. Opens a confirmation that says
 * plainly that the traffic is made up, then starts the demo story.
 */
export function SimulateDriftButton({
  modelName,
  displayName,
  variant = "secondary",
  size = "sm",
}: {
  modelName: string;
  displayName: string;
  variant?: ButtonProps["variant"];
  size?: ButtonProps["size"];
}) {
  const [open, setOpen] = useState(false);
  return (
    <IfFeature feature="simulate_drift">
      <PermissionGate capability="simulate">
        <Button variant={variant} size={size} onClick={() => setOpen(true)}>
          <FlaskConical className="max-sm:hidden" /> Simulate drift
        </Button>
      </PermissionGate>
      <DemoStoryDialog
        modelName={modelName}
        displayName={displayName}
        open={open}
        onOpenChange={setOpen}
      />
    </IfFeature>
  );
}

/** The confirmation of a demo story; starts it when the editor agrees. */
export function DemoStoryDialog({
  modelName,
  displayName,
  open,
  onOpenChange,
}: {
  modelName: string;
  displayName: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        {/* Mounts with the dialog, so its choices reset on every open. */}
        {open && (
          <DemoStoryForm
            modelName={modelName}
            displayName={displayName}
            onDone={() => onOpenChange(false)}
          />
        )}
      </AlertDialogContent>
    </AlertDialog>
  );
}

function DemoStoryForm({
  modelName,
  displayName,
  onDone,
}: {
  modelName: string;
  displayName: string;
  onDone: () => void;
}) {
  const start = useStartDemoStory(modelName);
  const policy = usePolicy(modelName);
  const [strength, setStrength] = useState<Strength>("strong");
  const [retrain, setRetrain] = useState(true);
  const autoRetrain = policy.data?.auto_retrain;

  const submit = async () => {
    try {
      await start.mutateAsync({ drift: STRENGTHS[strength].drift, retrain });
      toast.success(`Simulated drift started for ${displayName}`, {
        description: "Follow the steps on the model page or the system map.",
      });
      onDone();
    } catch (err) {
      toastError(err, { title: "Couldn't start the simulation" });
    }
  };

  return (
    <>
      <AlertDialogHeader>
        <AlertDialogTitle className="flex flex-wrap items-center gap-2">
          Simulate drift on {displayName}?<Badge variant="warning">Simulated</Badge>
        </AlertDialogTitle>
        <AlertDialogDescription>
          Driftwise sends {N} made-up requests whose inputs have moved, gives the right answer for
          most of them, and checks them for drift. The normal loop does the rest: retraining and the
          approval gate.
        </AlertDialogDescription>
      </AlertDialogHeader>
      <AlertDialogBody className="space-y-4">
        <ul className="list-disc space-y-1 pl-5 text-[13px] text-muted-foreground">
          <li>
            This is a simulation for demonstrations. Nothing comes from real users, and the
            predictions, the drift report and its events are marked as simulated.
          </li>
          <li>
            The retrain is real: a new version that passes the approval gate{" "}
            {autoRetrain === false ? "can" : "will"} replace the champion.
          </li>
        </ul>
        <div className="grid gap-1.5">
          <span className="text-[13px] font-medium" id="story-strength">
            How far the inputs move
          </span>
          <Segmented
            label="How far the inputs move"
            value={strength}
            onChange={setStrength}
            options={(Object.keys(STRENGTHS) as Strength[]).map((k) => ({
              value: k,
              label: STRENGTHS[k].label,
            }))}
          />
        </div>
        <div className="flex items-start gap-2 text-[13px]">
          <Checkbox
            id="story-retrain"
            checked={retrain}
            onCheckedChange={(v) => setRetrain(v === true)}
            className="mt-0.5"
          />
          <label htmlFor="story-retrain" className="leading-snug">
            Retrain even when the policy would not
            <span className="block text-xs text-muted-foreground">
              {autoRetrain === false
                ? "Automatic retraining is off for this model."
                : "For example when a drift retrain ran in the last hours."}
            </span>
          </label>
        </div>
      </AlertDialogBody>
      <AlertDialogFooter>
        <AlertDialogCancel>Cancel</AlertDialogCancel>
        <Button size="sm" onClick={submit} loading={start.isPending}>
          <FlaskConical /> Start simulation
        </Button>
      </AlertDialogFooter>
    </>
  );
}

const STATE_ICON: Record<DemoStoryStepState, React.ReactNode> = {
  waiting: <Circle className="size-4 text-muted-foreground/60" aria-hidden />,
  running: (
    <Loader2 className="size-4 animate-spin text-brand motion-reduce:animate-none" aria-hidden />
  ),
  done: <CheckCircle2 className="size-4 text-success" aria-hidden />,
  skipped: <MinusCircle className="size-4 text-muted-foreground" aria-hidden />,
  failed: <XCircle className="size-4 text-danger" aria-hidden />,
};

const STATE_LABEL: Record<DemoStoryStepState, string> = {
  waiting: "Waiting",
  running: "Running",
  done: "Done",
  skipped: "Skipped",
  failed: "Failed",
};

function StepItem({ step, index }: { step: DemoStoryStep; index: number }) {
  return (
    <li className="flex gap-3">
      <span className="mt-0.5 shrink-0">{STATE_ICON[step.state]}</span>
      <div className="min-w-0">
        <p
          className={cn(
            "text-[13px] font-medium",
            step.state === "waiting" && "text-muted-foreground",
          )}
        >
          <span className="sr-only">
            Step {index} of 4, {STATE_LABEL[step.state]}:{" "}
          </span>
          {step.label}
          {step.job_id != null && step.state !== "waiting" && (
            <Link
              to={`/jobs/${step.job_id}`}
              className="ml-2 text-xs font-normal text-muted-foreground underline-offset-2 hover:text-brand hover:underline"
            >
              job #{step.job_id}
            </Link>
          )}
        </p>
        {step.detail && <p className="text-xs text-muted-foreground">{step.detail}</p>}
      </div>
    </li>
  );
}

/** Whether a story is worth showing: running, or finished in the last half hour. */
export function isRecentStory(story: DemoStory | null | undefined, now = Date.now()): boolean {
  if (!story) return false;
  if (story.status === "running") return true;
  return now - new Date(story.created_at).getTime() < SHOW_FINISHED_MS;
}

/**
 * The latest demo story of a model, as four steps, while it runs and for half an hour after. Shown on
 * the model page and the system map. Polls every 2 s while it runs.
 */
export function DemoStoryPanel({
  modelName,
  className,
  showModel = false,
}: {
  modelName: string;
  className?: string;
  showModel?: boolean;
}) {
  const story = useDemoStory(modelName);
  const [hidden, setHidden] = useState<number | null>(null);
  const s = story.data;
  if (!s || !isRecentStory(s) || hidden === s.job_id) return null;
  const title =
    s.status === "running"
      ? "Simulated drift in progress"
      : s.status === "finished"
        ? "Simulated drift: the story is complete"
        : `Simulated drift ${s.status}`;
  return (
    <Card
      className={cn("border-warning/30 bg-warning-soft/30 p-4", className)}
      aria-live="polite"
      aria-busy={s.status === "running"}
    >
      <div className="mb-3 flex items-start gap-2">
        <FlaskConical className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
        <div className="min-w-0 flex-1">
          <h2 className="flex flex-wrap items-center gap-2 text-[13px] font-semibold">
            {title}
            <Badge variant="warning">Simulated</Badge>
            {showModel && (
              <Link
                to={`/models/${encodeURIComponent(s.model_name)}`}
                className="font-mono text-xs font-normal text-muted-foreground hover:text-brand"
              >
                {s.model_name}
              </Link>
            )}
          </h2>
          <p className="text-xs text-muted-foreground">
            {s.params.n} made-up requests with drift {Math.round(s.params.drift * 100)} %
            {s.created_by ? `, started by ${s.created_by}` : ""} <TimeAgo value={s.created_at} />.
            The traffic is not real; the retrain is.
          </p>
        </div>
        {s.status !== "running" && (
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Hide the simulated drift steps"
            onClick={() => setHidden(s.job_id)}
          >
            <X />
          </Button>
        )}
      </div>
      <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {s.steps.map((step, i) => (
          <StepItem key={step.key} step={step} index={i + 1} />
        ))}
      </ol>
      {s.report_id != null && (
        <p className="mt-3 text-xs">
          <Link
            to={`/monitoring/reports/${s.report_id}`}
            className="text-muted-foreground underline-offset-2 hover:text-brand hover:underline"
          >
            Open the drift report
          </Link>
        </p>
      )}
    </Card>
  );
}
