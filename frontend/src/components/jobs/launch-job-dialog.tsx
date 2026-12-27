import { Brain, Radar, RefreshCcw, Waves, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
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
import { Field, Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { toastError } from "@/lib/notify";
import { useCreateJob, useModel, useModels } from "@/lib/api/hooks";
import type { Algorithm, JobParams, LaunchableJobType } from "@/lib/api/types";
import { cn } from "@/lib/utils";

/** Accuracy checks start from the model's monitoring tab: they take no settings. */
export type LaunchableJob = Exclude<LaunchableJobType, "seed_demo" | "accuracy_check">;

const TYPES: { value: LaunchableJob; label: string; description: string; icon: LucideIcon }[] = [
  {
    value: "train",
    label: "Train",
    description: "Fit a new version and run the promotion gate",
    icon: Brain,
  },
  {
    value: "drift_check",
    label: "Drift check",
    description: "Compare recent traffic with the reference data",
    icon: Radar,
  },
  {
    value: "retrain_pipeline",
    label: "Retrain pipeline",
    description: "Drift check, then retrain and promote if needed",
    icon: RefreshCcw,
  },
  {
    value: "simulate_traffic",
    label: "Simulate traffic",
    description: "Send synthetic requests, optionally drifted",
    icon: Waves,
  },
];

interface HyperSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  format?: (v: number) => string;
}

const HYPERPARAMS: Record<Algorithm, HyperSpec[]> = {
  random_forest: [
    { key: "n_estimators", label: "Trees", min: 10, max: 500, step: 10, default: 200 },
    {
      key: "max_depth",
      label: "Max depth",
      min: 0,
      max: 20,
      step: 1,
      default: 6,
      format: (v) => (v === 0 ? "None" : String(v)),
    },
    {
      key: "min_samples_leaf",
      label: "Min samples per leaf",
      min: 1,
      max: 20,
      step: 1,
      default: 2,
    },
  ],
  gradient_boosting: [
    { key: "n_estimators", label: "Boosting stages", min: 25, max: 600, step: 25, default: 200 },
    {
      key: "learning_rate",
      label: "Learning rate",
      min: 0.01,
      max: 0.5,
      step: 0.01,
      default: 0.05,
      format: (v) => v.toFixed(2),
    },
    { key: "max_depth", label: "Max depth", min: 1, max: 8, step: 1, default: 3 },
  ],
  logistic_regression: [
    {
      key: "C",
      label: "Inverse regularisation (C)",
      min: 0.01,
      max: 10,
      step: 0.01,
      default: 1,
      format: (v) => v.toFixed(2),
    },
    { key: "max_iter", label: "Max iterations", min: 50, max: 2000, step: 50, default: 500 },
  ],
};

function SliderField({
  id,
  label,
  value,
  onChange,
  min,
  max,
  step,
  format,
  hint,
}: {
  id: string;
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  format?: (v: number) => string;
  hint?: string;
}) {
  return (
    <div className="grid gap-2">
      <div className="flex items-center justify-between">
        <Label htmlFor={id}>{label}</Label>
        <span className="tabular rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
          {format ? format(value) : value}
        </span>
      </div>
      <Slider
        id={id}
        thumbLabel={label}
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={([v]) => onChange(v ?? min)}
      />
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  );
}

function SwitchRow({
  id,
  label,
  description,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  description: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="flex items-start justify-between gap-4 rounded-lg border border-border bg-subtle px-3.5 py-3">
      <div>
        <label htmlFor={id} className="text-[13px] font-medium">
          {label}
        </label>
        <p className="text-xs text-muted-foreground">{description}</p>
      </div>
      <Switch id={id} checked={checked} onCheckedChange={onChange} />
    </div>
  );
}

export function LaunchJobDialog({
  open,
  onOpenChange,
  defaultType = "train",
  defaultModel,
  lockModel,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  defaultType?: LaunchableJob;
  defaultModel?: string;
  lockModel?: boolean;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="lg">
        {/* Mounted per open, so every launch starts from fresh defaults. */}
        <LaunchJobForm
          defaultType={defaultType}
          defaultModel={defaultModel}
          lockModel={lockModel}
          onDone={() => onOpenChange(false)}
        />
      </DialogContent>
    </Dialog>
  );
}

function LaunchJobForm({
  defaultType,
  defaultModel,
  lockModel,
  onDone,
}: {
  defaultType: LaunchableJob;
  defaultModel?: string;
  lockModel?: boolean;
  onDone: () => void;
}) {
  const models = useModels();
  const createJob = useCreateJob();
  const navigate = useNavigate();
  const [type, setType] = useState<LaunchableJob>(defaultType);
  const [chosenModel, setChosenModel] = useState<string | undefined>(defaultModel);
  const modelName = chosenModel ?? models.data?.[0]?.name;
  const model = useModel(modelName);
  const policy = model.data?.policy;
  const featureNames = model.data?.schema.features.map((f) => f.name) ?? [];

  // `null` = "use the default derived from the model's policy/schema" (no effects needed).
  const [algorithm, setAlgorithm] = useState<Algorithm>("random_forest");
  const [hyper, setHyper] = useState<Partial<Record<Algorithm, Record<string, number>>>>({});
  const [includeFeedbackState, setIncludeFeedback] = useState<boolean | null>(null);
  const [autoPromote, setAutoPromote] = useState<"policy" | "on" | "off">("policy");
  const [windowState, setWindowHours] = useState<number | null>(null);
  const [minSamplesState, setMinSamples] = useState<number | null>(null);
  const [force, setForce] = useState(false);
  const [n, setN] = useState(300);
  const [drift, setDrift] = useState(0.4);
  const [driftFeaturesState, setDriftFeatures] = useState<string[] | null>(null);
  const [labelFraction, setLabelFraction] = useState(0.5);

  const includeFeedback = includeFeedbackState ?? policy?.include_feedback ?? true;
  const windowHours = windowState ?? policy?.window_hours ?? 24;
  const minSamples = minSamplesState ?? policy?.min_samples ?? 100;
  const driftFeatures =
    driftFeaturesState ?? featureNames.slice(0, Math.min(2, featureNames.length));
  const hyperValue = (h: HyperSpec) => hyper[algorithm]?.[h.key] ?? h.default;

  const selectModel = (name: string) => {
    setChosenModel(name);
    setDriftFeatures(null);
    setWindowHours(null);
    setMinSamples(null);
    setIncludeFeedback(null);
  };

  const buildParams = (): JobParams => {
    const hyperparams = Object.fromEntries(
      HYPERPARAMS[algorithm].map((h) => [
        h.key,
        h.key === "max_depth" && hyperValue(h) === 0 ? null : hyperValue(h),
      ]),
    );
    switch (type) {
      case "train":
        return {
          algorithm,
          hyperparams,
          include_feedback: includeFeedback,
          ...(autoPromote !== "policy" && { auto_promote: autoPromote === "on" }),
        };
      case "drift_check":
        return { window_hours: windowHours, min_samples: minSamples };
      case "retrain_pipeline":
        return {
          window_hours: windowHours,
          min_samples: minSamples,
          include_feedback: includeFeedback,
          force,
          algorithm,
          hyperparams,
        };
      case "simulate_traffic":
        return {
          n,
          drift,
          drift_features: drift > 0 ? driftFeatures : [],
          label_fraction: labelFraction,
        };
    }
  };

  const submit = async () => {
    if (!modelName) return;
    try {
      const job = await createJob.mutateAsync({
        type,
        model_name: modelName,
        params: buildParams(),
      });
      toast.success(`Job #${job.id} queued`, {
        description: `${TYPES.find((t) => t.value === type)?.label} for ${modelName}`,
        action: { label: "View", onClick: () => navigate(`/jobs/${job.id}`) },
      });
      onDone();
    } catch (err) {
      toastError(err, { title: "Couldn't launch the job" });
    }
  };

  const showTraining = type === "train" || type === "retrain_pipeline";
  const features = model.data?.schema.features ?? [];

  return (
    <>
      <DialogHeader>
        <DialogTitle>Launch job</DialogTitle>
        <DialogDescription>
          Jobs run on the Driftwise worker. Logs stream live on the job page.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-5">
        <fieldset>
          <legend className="mb-2 text-[13px] font-medium">Job type</legend>
          <div
            role="radiogroup"
            aria-label="Job type"
            className="grid grid-cols-2 gap-2 md:grid-cols-4"
          >
            {TYPES.map((t) => (
              <button
                key={t.value}
                type="button"
                role="radio"
                aria-checked={type === t.value}
                onClick={() => setType(t.value)}
                className={cn(
                  "flex flex-col gap-1.5 rounded-lg border p-3 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  type === t.value
                    ? "border-primary bg-brand-soft"
                    : "border-border hover:border-border-strong hover:bg-accent/50",
                )}
              >
                <t.icon
                  className={cn(
                    "size-4",
                    type === t.value ? "text-brand" : "text-muted-foreground",
                  )}
                  aria-hidden
                />
                <span className="text-[13px] font-medium">{t.label}</span>
                <span className="text-[11px] leading-snug text-muted-foreground">
                  {t.description}
                </span>
              </button>
            ))}
          </div>
        </fieldset>

        <Field label="Model" htmlFor="job-model">
          <Select value={modelName} onValueChange={selectModel} disabled={lockModel}>
            <SelectTrigger id="job-model">
              <SelectValue placeholder="Choose a model" />
            </SelectTrigger>
            <SelectContent>
              {(models.data ?? []).map((m) => (
                <SelectItem key={m.name} value={m.name}>
                  {m.display_name} · {m.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>

        {showTraining && (
          <div className="space-y-4">
            <Field label="Algorithm" htmlFor="job-algorithm">
              <Select value={algorithm} onValueChange={(v) => setAlgorithm(v as Algorithm)}>
                <SelectTrigger id="job-algorithm">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="random_forest">Random forest</SelectItem>
                  <SelectItem value="gradient_boosting">Gradient boosting</SelectItem>
                  <SelectItem value="logistic_regression">Logistic regression</SelectItem>
                </SelectContent>
              </Select>
            </Field>
            <div className="grid gap-4 rounded-lg border border-border p-4 sm:grid-cols-2">
              {HYPERPARAMS[algorithm].map((h) => (
                <SliderField
                  key={`${algorithm}-${h.key}`}
                  id={`hp-${h.key}`}
                  label={h.label}
                  min={h.min}
                  max={h.max}
                  step={h.step}
                  format={h.format}
                  value={hyperValue(h)}
                  onChange={(v) =>
                    setHyper((s) => ({ ...s, [algorithm]: { ...s[algorithm], [h.key]: v } }))
                  }
                />
              ))}
            </div>
            <SwitchRow
              id="include-feedback"
              label="Include labelled production data"
              description="Train on the reference dataset plus predictions that received ground-truth labels."
              checked={includeFeedback}
              onChange={setIncludeFeedback}
            />
            {type === "train" && (
              <Field
                label="Auto-promote"
                htmlFor="auto-promote"
                hint={`Policy default: ${policy?.auto_promote ? "on" : "off"}. When on, a candidate that passes the gate becomes champion.`}
              >
                <Select
                  value={autoPromote}
                  onValueChange={(v) => setAutoPromote(v as typeof autoPromote)}
                >
                  <SelectTrigger id="auto-promote">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="policy">Use model policy</SelectItem>
                    <SelectItem value="on">Always auto-promote</SelectItem>
                    <SelectItem value="off">Never — keep as challenger</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
            )}
          </div>
        )}

        {(type === "drift_check" || type === "retrain_pipeline") && (
          <div className="grid gap-4 sm:grid-cols-2">
            <SliderField
              id="window-hours"
              label="Window"
              min={1}
              max={168}
              step={1}
              value={windowHours}
              onChange={setWindowHours}
              format={(v) => `${v}h`}
              hint="Production traffic compared with the reference data."
            />
            <Field
              label="Minimum samples"
              htmlFor="min-samples"
              hint="Skip the check when the window has fewer rows."
            >
              <Input
                id="min-samples"
                type="number"
                min={2}
                value={minSamples}
                onChange={(e) => setMinSamples(Math.max(2, Number(e.target.value)))}
              />
            </Field>
          </div>
        )}

        {type === "retrain_pipeline" && (
          <SwitchRow
            id="force"
            label="Force retrain"
            description="Retrain even if the drift check finds no drift."
            checked={force}
            onChange={setForce}
          />
        )}

        {type === "simulate_traffic" && (
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <SliderField
                id="sim-n"
                label="Requests"
                min={50}
                max={2000}
                step={50}
                value={n}
                onChange={setN}
              />
              <SliderField
                id="sim-label"
                label="Label fraction"
                min={0}
                max={1}
                step={0.05}
                value={labelFraction}
                onChange={setLabelFraction}
                format={(v) => `${Math.round(v * 100)}%`}
                hint="Share of requests that receive synthetic ground truth."
              />
            </div>
            <SliderField
              id="sim-drift"
              label="Drift"
              min={0}
              max={1}
              step={0.05}
              value={drift}
              onChange={setDrift}
              format={(v) => v.toFixed(2)}
              hint="Shifts the chosen features' means by drift × 2 SD and widens their spread."
            />
            {drift > 0 && features.length > 0 && (
              <fieldset>
                <legend className="mb-2 text-[13px] font-medium">Drifted features</legend>
                <div className="grid max-h-40 grid-cols-2 gap-x-4 gap-y-2 overflow-y-auto rounded-lg border border-border p-3 sm:grid-cols-3">
                  {features.map((f) => (
                    <div key={f.name} className="flex min-w-0 items-center gap-2 text-[13px]">
                      <Checkbox
                        id={`drift-${f.name}`}
                        checked={driftFeatures.includes(f.name)}
                        onCheckedChange={(c) =>
                          setDriftFeatures(
                            c
                              ? [...driftFeatures, f.name]
                              : driftFeatures.filter((x) => x !== f.name),
                          )
                        }
                      />
                      <label htmlFor={`drift-${f.name}`} className="truncate font-mono text-xs">
                        {f.name}
                      </label>
                    </div>
                  ))}
                </div>
              </fieldset>
            )}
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
          loading={createJob.isPending}
          disabled={!modelName}
        >
          Launch {TYPES.find((t) => t.value === type)?.label.toLowerCase()}
        </Button>
      </DialogFooter>
    </>
  );
}
