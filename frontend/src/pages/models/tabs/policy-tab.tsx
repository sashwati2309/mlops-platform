import { zodResolver } from "@hookform/resolvers/zod";
import { Bot, Gauge, Info, Lock, Radar, Save, ShieldCheck, Undo2 } from "lucide-react";
import { useEffect } from "react";
import {
  Controller,
  useForm,
  useWatch,
  type Control,
  type FieldErrors,
  type FieldPath,
  type UseFormRegister,
} from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";
import { formatActor } from "@/components/common/event-item";
import { IfFeature } from "@/components/common/feature-gate";
import { TimeAgo } from "@/components/common/time-ago";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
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
import { Tooltip } from "@/components/ui/tooltip";
import { toastError } from "@/lib/notify";
import { useFeature, useUpdatePolicy } from "@/lib/api/hooks";
import { cn } from "@/lib/utils";
import type { AccuracyAction, ModelDetail, PolicyUpdate } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { metricLabel } from "@/lib/format";

const policySchema = z
  .object({
    enabled: z.boolean(),
    drift_check_interval_minutes: z
      .number()
      .int()
      .min(5, "At least 5 minutes")
      .max(10080, "At most 7 days"),
    window_hours: z.number().int().min(1, "At least 1 hour").max(720, "At most 30 days"),
    min_samples: z.number().int().min(2, "At least 2 samples").max(1_000_000),
    drift_share_threshold: z.number().gt(0).max(1),
    ks_pvalue_threshold: z.number().gt(0).max(0.5),
    psi_threshold: z.number().gt(0).max(2),
    auto_retrain: z.boolean(),
    auto_promote: z.boolean(),
    promotion_metric: z.string().min(1),
    promotion_min_delta: z.number().min(0).max(0.2),
    // Optional: only present when the API exposes guardrails (W4 contract §7).
    guardrail_metrics: z.array(z.string()).optional(),
    guardrail_tolerance: z.number().min(0).max(1).optional(),
    include_feedback: z.boolean(),
    // Optional: absent from APIs without accuracy alerts (part `accuracy_alerts`).
    accuracy_enabled: z.boolean().optional(),
    accuracy_floor: z.number().min(0, "At least 0 %").max(1, "At most 100 %").nullable().optional(),
    accuracy_drop: z.number().min(0).max(0.5, "At most 50 points").nullable().optional(),
    accuracy_window_hours: z
      .number({ message: "Enter a number of hours" })
      .int("Whole hours only")
      .min(1, "At least 1 hour")
      .max(2160, "At most 90 days")
      .optional(),
    accuracy_min_labels: z
      .number({ message: "Enter a number of labels" })
      .int("Whole labels only")
      .min(1, "At least 1 label")
      .max(1_000_000, "At most 1,000,000")
      .optional(),
    accuracy_action: z.enum(["alert", "retrain", "both"]).optional(),
    // Optional: only present when the API has data checks (X-08).
    data_check_policy: z.enum(["warn", "block"]).optional(),
    // Optional: only present when the API has shadow tests (X-09).
    require_shadow: z.boolean().optional(),
    shadow_min_samples: z
      .number()
      .int("A whole number")
      .min(10, "At least 10 rows")
      .max(1_000_000)
      .optional(),
    shadow_min_agreement: z.number().min(0).max(1).optional(),
    shadow_min_labeled: z.number().int("A whole number").min(0).max(1_000_000).optional(),
    shadow_min_accuracy_delta: z.number().min(-1).max(1).optional(),
  })
  .superRefine((v, ctx) => {
    if (v.accuracy_floor === null && v.accuracy_drop === null)
      ctx.addIssue({
        code: "custom",
        path: ["accuracy_floor"],
        message: "Choose a floor, an allowed drop, or both.",
      });
  });

/** Policy fields of the part `accuracy_alerts`; left out of a save while it is off. */
const ACCURACY_FIELDS = [
  "accuracy_enabled",
  "accuracy_floor",
  "accuracy_drop",
  "accuracy_window_hours",
  "accuracy_min_labels",
  "accuracy_action",
] as const;

const ACCURACY_ACTIONS: { value: AccuracyAction; label: string }[] = [
  { value: "alert", label: "Alert" },
  { value: "retrain", label: "Retrain" },
  { value: "both", label: "Alert and retrain" },
];

const GATE_METRICS = [
  "accuracy",
  "f1_macro",
  "precision_macro",
  "recall_macro",
  "roc_auc_ovr",
  "log_loss",
] as const;

/** Checkboxes for the secondary metrics a candidate must not regress on. */
function GuardrailFields({
  control,
  primary,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  primary: string;
  disabled?: boolean;
}) {
  return (
    <div className="space-y-5 border-t border-border pt-5">
      <Controller
        control={control}
        name="guardrail_metrics"
        render={({ field }) => {
          const selected = new Set(field.value ?? []);
          return (
            <fieldset>
              <legend className="text-[13px] font-medium">Guardrail metrics</legend>
              <p className="mt-0.5 text-[13px] text-muted-foreground">
                Even when it beats the champion, a candidate is rejected if it gets worse on any of
                these by more than the allowed regression.
              </p>
              <div className="mt-3 grid grid-cols-2 gap-2.5">
                {GATE_METRICS.filter((m) => m !== primary).map((m) => (
                  <label
                    key={m}
                    htmlFor={`guardrail-${m}`}
                    className="flex items-center gap-2 text-[13px]"
                  >
                    <Checkbox
                      id={`guardrail-${m}`}
                      checked={selected.has(m)}
                      disabled={disabled}
                      onCheckedChange={(on) => {
                        const next = new Set(selected);
                        if (on) next.add(m);
                        else next.delete(m);
                        field.onChange(GATE_METRICS.filter((x) => next.has(x)));
                      }}
                    />
                    {metricLabel(m)}
                  </label>
                ))}
              </div>
            </fieldset>
          );
        }}
      />
      <SliderControl
        control={control}
        name="guardrail_tolerance"
        label="Allowed regression"
        min={0}
        max={0.2}
        step={0.005}
        format={(v) => v.toFixed(3)}
        tooltip="Largest allowed worsening of each guardrail metric, in its own units: a rise in log loss, or a drop in a ratio such as ROC AUC (0.01 = 1 pp)."
        disabled={disabled}
      />
    </div>
  );
}

/** The shadow-test requirement of the promotion gate (X-09). */
function ShadowFields({
  control,
  register,
  errors,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  register: UseFormRegister<PolicyUpdate>;
  errors: FieldErrors<PolicyUpdate>;
  disabled?: boolean;
}) {
  const required = useWatch({ control, name: "require_shadow" });
  const shadowOn = useFeature("shadow");
  // Off until the requirement is on: disabled, not dimmed, so keyboards skip them and their
  // hints stay readable (a dimmed hint fails the contrast check).
  const off = disabled || !required;
  return (
    <div className="space-y-5 border-t border-border pt-5">
      <SwitchField
        control={control}
        name="require_shadow"
        label="Require a passed shadow test"
        description="A candidate that beats the champion first answers live requests in the background. It is promoted only when its shadow test meets the checks below."
        disabled={disabled}
      />
      {required && shadowOn === false && (
        <p className="rounded-md bg-warning-soft/60 px-3 py-2 text-xs text-warning">
          Shadow testing is switched off under Settings → Features, so candidates that need one wait
          as challengers until it is switched on again.
        </p>
      )}
      <div className="space-y-5">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field
            label="Rows to score"
            htmlFor="policy-shadow-samples"
            error={errors.shadow_min_samples?.message}
            hint="Scored by both versions."
          >
            <Input
              id="policy-shadow-samples"
              type="number"
              min={10}
              {...register("shadow_min_samples", { valueAsNumber: true })}
              disabled={off}
              aria-invalid={!!errors.shadow_min_samples}
            />
          </Field>
          <Field
            label="Labelled rows"
            htmlFor="policy-shadow-labeled"
            error={errors.shadow_min_labeled?.message}
            hint="0 does not compare accuracy."
          >
            <Input
              id="policy-shadow-labeled"
              type="number"
              min={0}
              {...register("shadow_min_labeled", { valueAsNumber: true })}
              disabled={off}
              aria-invalid={!!errors.shadow_min_labeled}
            />
          </Field>
        </div>
        <SliderControl
          control={control}
          name="shadow_min_agreement"
          label="Minimum agreement"
          min={0}
          max={1}
          step={0.01}
          format={(v) => (v === 0 ? "not checked" : `${Math.round(v * 100)}%`)}
          tooltip="Share of rows where the shadow predicts the same class as the champion. Needs no labels, so it is known from the first request. 0 does not check it."
          disabled={off}
        />
        <SliderControl
          control={control}
          name="shadow_min_accuracy_delta"
          label="Accuracy vs champion"
          min={-0.05}
          max={0.05}
          step={0.005}
          format={(v) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v * 100).toFixed(1)} pp`}
          tooltip="On labelled rows, shadow accuracy minus champion accuracy must be at least this. −1.0 pp allows the shadow to be one point less accurate. Only checked with labelled rows above 0."
          disabled={off}
        />
      </div>
    </div>
  );
}

const INTERVALS = [
  { value: 15, label: "Every 15 minutes" },
  { value: 60, label: "Every hour" },
  { value: 180, label: "Every 3 hours" },
  { value: 360, label: "Every 6 hours" },
  { value: 720, label: "Every 12 hours" },
  { value: 1440, label: "Daily" },
];

function SwitchField({
  control,
  name,
  label,
  description,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  name: FieldPath<PolicyUpdate>;
  label: string;
  description: string;
  disabled?: boolean;
}) {
  return (
    <div className="flex items-start justify-between gap-6 py-3">
      <div>
        <label htmlFor={`policy-${name}`} className="text-[13px] font-medium">
          {label}
        </label>
        <p className="mt-0.5 text-[13px] text-muted-foreground">{description}</p>
      </div>
      <Controller
        control={control}
        name={name}
        render={({ field }) => (
          <Switch
            id={`policy-${name}`}
            checked={!!field.value}
            onCheckedChange={field.onChange}
            disabled={disabled}
          />
        )}
      />
    </div>
  );
}

function SliderControl({
  control,
  name,
  label,
  min,
  max,
  step,
  format,
  tooltip,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  name: FieldPath<PolicyUpdate>;
  label: string;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  tooltip: string;
  disabled?: boolean;
}) {
  return (
    <Controller
      control={control}
      name={name}
      render={({ field }) => (
        <div className="grid gap-2.5">
          <div className="flex items-center justify-between">
            <Label htmlFor={`policy-${name}`} className="gap-1.5">
              {label}
              <Tooltip content={tooltip}>
                <Info className="size-3.5 text-muted-foreground" aria-label={`About ${label}`} />
              </Tooltip>
            </Label>
            <span className="tabular rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
              {format(Number(field.value))}
            </span>
          </div>
          <Slider
            id={`policy-${name}`}
            thumbLabel={label}
            min={min}
            max={max}
            step={step}
            value={[Number(field.value)]}
            onValueChange={([v]) => field.onChange(v)}
            disabled={disabled}
          />
        </div>
      )}
    />
  );
}

/** A rule that can be switched off (stored as null): a checkbox and a slider. */
function OptionalSliderControl({
  control,
  name,
  label,
  description,
  fallback,
  min,
  max,
  step,
  format,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  name: "accuracy_floor" | "accuracy_drop";
  label: string;
  description: string;
  fallback: number;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  disabled?: boolean;
}) {
  return (
    <Controller
      control={control}
      name={name}
      render={({ field }) => {
        const on = field.value !== null && field.value !== undefined;
        return (
          <div className="grid gap-2.5">
            <div className="flex items-center justify-between gap-3">
              <label htmlFor={`policy-${name}-on`} className="flex items-center gap-2 text-[13px]">
                <Checkbox
                  id={`policy-${name}-on`}
                  checked={on}
                  disabled={disabled}
                  onCheckedChange={(checked) => field.onChange(checked ? fallback : null)}
                />
                <span className="font-medium">{label}</span>
              </label>
              <span className="tabular rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                {on ? format(Number(field.value)) : "off"}
              </span>
            </div>
            <p className="-mt-1.5 text-[13px] text-muted-foreground">{description}</p>
            {on && (
              <Slider
                id={`policy-${name}`}
                thumbLabel={label}
                min={min}
                max={max}
                step={step}
                value={[Number(field.value)]}
                onValueChange={([v]) => field.onChange(v)}
                disabled={disabled}
              />
            )}
          </div>
        );
      }}
    />
  );
}

/** "When live accuracy falls": the rule and what happens (part `accuracy_alerts`). */
function AccuracyPolicyCard({
  control,
  register,
  errors,
  enabled,
  disabled,
}: {
  control: Control<PolicyUpdate>;
  register: ReturnType<typeof useForm<PolicyUpdate>>["register"];
  errors: ReturnType<typeof useForm<PolicyUpdate>>["formState"]["errors"];
  enabled: boolean;
  disabled?: boolean;
}) {
  // Off while scheduled checks are off: disabled, not dimmed (see ShadowFields).
  const off = disabled || !enabled;
  return (
    <Card className="xl:col-span-2">
      <CardHeader>
        <div className="flex gap-3">
          <span className="flex size-8 items-center justify-center rounded-lg bg-danger-soft text-danger">
            <Gauge className="size-4" aria-hidden />
          </span>
          <div>
            <CardTitle>Live accuracy</CardTitle>
            <CardDescription>
              What happens when the champion's labelled predictions are right less often
            </CardDescription>
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-5">
        <SwitchField
          control={control}
          name="accuracy_enabled"
          label="Scheduled accuracy checks"
          description="Checked on the same schedule as drift. Only the champion's own predictions count."
          disabled={disabled}
        />
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-5">
            <OptionalSliderControl
              control={control}
              name="accuracy_floor"
              label="Absolute floor"
              description="Live accuracy may never fall below this."
              fallback={0.8}
              min={0.5}
              max={0.99}
              step={0.01}
              format={(v) => `${Math.round(v * 100)}%`}
              disabled={off}
            />
            <OptionalSliderControl
              control={control}
              name="accuracy_drop"
              label="Allowed drop"
              description="How far live accuracy may fall below the champion's hold-out accuracy."
              fallback={0.05}
              min={0.005}
              max={0.2}
              step={0.005}
              format={(v) => `−${(v * 100).toFixed(1)} pp`}
              disabled={off}
            />
            {errors.accuracy_floor?.message && (
              <p role="alert" className="text-[13px] text-danger">
                {errors.accuracy_floor.message}
              </p>
            )}
            <p className="text-xs text-muted-foreground">With both, the higher threshold counts.</p>
          </div>
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field
                label="Accuracy window (hours)"
                htmlFor="policy-accuracy-window"
                error={errors.accuracy_window_hours?.message}
                hint="Predictions made in this time."
              >
                <Input
                  id="policy-accuracy-window"
                  type="number"
                  min={1}
                  max={2160}
                  {...register("accuracy_window_hours", { valueAsNumber: true })}
                  disabled={off}
                  aria-invalid={!!errors.accuracy_window_hours}
                />
              </Field>
              <Field
                label="Minimum labels"
                htmlFor="policy-accuracy-labels"
                error={errors.accuracy_min_labels?.message}
                hint="Fewer decide nothing."
              >
                <Input
                  id="policy-accuracy-labels"
                  type="number"
                  min={1}
                  {...register("accuracy_min_labels", { valueAsNumber: true })}
                  disabled={off}
                  aria-invalid={!!errors.accuracy_min_labels}
                />
              </Field>
            </div>
            <Field label="When it falls" htmlFor="policy-accuracy-action">
              <Controller
                control={control}
                name="accuracy_action"
                render={({ field }) => (
                  <Select
                    value={field.value ?? "alert"}
                    onValueChange={field.onChange}
                    disabled={off}
                  >
                    <SelectTrigger id="policy-accuracy-action">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {ACCURACY_ACTIONS.map((a) => (
                        <SelectItem key={a.value} value={a.value}>
                          {a.label}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
            </Field>
            <p className="text-xs text-muted-foreground">
              An alert goes to the alert channels under Settings → Alerts. A retrain waits while
              another runs, and for one window after a retrain.
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

export function PolicyTab({ model }: { model: ModelDetail }) {
  const { can } = useAuth();
  const update = useUpdatePolicy(model.name);
  const editable = can("policy");
  const { model_name: _m, updated_at: _u, updated_by: _b, ...defaults } = model.policy;
  const form = useForm<PolicyUpdate>({
    resolver: zodResolver(policySchema),
    defaultValues: defaults,
  });
  const { errors, isDirty } = form.formState;

  useEffect(() => {
    const { model_name: _a, updated_at: _c, updated_by: _d, ...values } = model.policy;
    form.reset(values);
  }, [model.policy, form]);

  const accuracyOn = useFeature("accuracy_alerts") === true;
  // Older APIs have no accuracy fields; then the card is hidden and they are never sent.
  const hasAccuracy = model.policy.accuracy_enabled !== undefined;

  const onSubmit = form.handleSubmit(async (values) => {
    const body = { ...values };
    if (!accuracyOn) for (const key of ACCURACY_FIELDS) delete body[key];
    try {
      const saved = await update.mutateAsync(body);
      const { model_name: _a, updated_at: _c, updated_by: _d, ...next } = saved;
      form.reset(next);
      toast.success("Policy saved", {
        description: "The scheduler picks up the new settings on its next tick.",
      });
    } catch (err) {
      toastError(err, { title: "Couldn't save the policy" });
    }
  });

  const [enabled, autoRetrain, autoPromote, primaryMetric, accuracyEnabled] = useWatch({
    control: form.control,
    name: ["enabled", "auto_retrain", "auto_promote", "promotion_metric", "accuracy_enabled"],
  });
  // Older APIs have no guardrail fields; then the settings are hidden and never sent.
  const hasGuardrails = model.policy.guardrail_metrics !== undefined;
  const hasShadow = model.policy.require_shadow !== undefined;

  return (
    <form onSubmit={onSubmit} noValidate className="space-y-4">
      {!editable && (
        <div className="flex items-center gap-2.5 rounded-lg border border-border bg-subtle px-4 py-3 text-[13px] text-muted-foreground">
          <Lock className="size-4" aria-hidden /> You have read-only access. Editors and admins can
          change automation policies.
        </div>
      )}
      <fieldset disabled={!editable} className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex gap-3">
              <span className="flex size-8 items-center justify-center rounded-lg bg-brand-soft text-brand">
                <Radar className="size-4" aria-hidden />
              </span>
              <div>
                <CardTitle>Monitoring schedule</CardTitle>
                <CardDescription>
                  How often production data is compared with the reference dataset
                </CardDescription>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            <SwitchField
              control={form.control}
              name="enabled"
              label="Scheduled drift checks"
              description="When off, checks only run when someone launches one."
              disabled={!editable}
            />
            <div className={enabled ? "space-y-5" : "pointer-events-none space-y-5 opacity-50"}>
              <Field
                label="Check interval"
                htmlFor="policy-interval"
                error={errors.drift_check_interval_minutes?.message}
              >
                <Controller
                  control={form.control}
                  name="drift_check_interval_minutes"
                  render={({ field }) => (
                    <Select
                      value={String(field.value)}
                      onValueChange={(v) => field.onChange(Number(v))}
                      disabled={!editable}
                    >
                      <SelectTrigger id="policy-interval">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {INTERVALS.concat(
                          INTERVALS.some((i) => i.value === field.value)
                            ? []
                            : [{ value: field.value, label: `Every ${field.value} minutes` }],
                        ).map((i) => (
                          <SelectItem key={i.value} value={String(i.value)}>
                            {i.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  )}
                />
              </Field>
              <div className="grid gap-4 sm:grid-cols-2">
                <Field
                  label="Window (hours)"
                  htmlFor="policy-window"
                  error={errors.window_hours?.message}
                  hint="Recent traffic compared per check."
                >
                  <Input
                    id="policy-window"
                    type="number"
                    min={1}
                    max={720}
                    {...form.register("window_hours", { valueAsNumber: true })}
                    aria-invalid={!!errors.window_hours}
                  />
                </Field>
                <Field
                  label="Minimum samples"
                  htmlFor="policy-min"
                  error={errors.min_samples?.message}
                  hint="Checks are skipped below this."
                >
                  <Input
                    id="policy-min"
                    type="number"
                    min={2}
                    {...form.register("min_samples", { valueAsNumber: true })}
                    aria-invalid={!!errors.min_samples}
                  />
                </Field>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex gap-3">
              <span className="flex size-8 items-center justify-center rounded-lg bg-warning-soft text-warning">
                <Info className="size-4" aria-hidden />
              </span>
              <div>
                <CardTitle>Drift thresholds</CardTitle>
                <CardDescription>
                  When a feature — and the dataset as a whole — counts as drifted
                </CardDescription>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-6">
            <SliderControl
              control={form.control}
              name="psi_threshold"
              label="PSI threshold"
              min={0.05}
              max={1}
              step={0.05}
              format={(v) => v.toFixed(2)}
              tooltip="Population Stability Index. 0.1 = moderate shift, 0.2+ = significant. A feature drifts when its PSI reaches this value."
              disabled={!editable}
            />
            <SliderControl
              control={form.control}
              name="ks_pvalue_threshold"
              label="KS p-value"
              min={0.001}
              max={0.1}
              step={0.001}
              format={(v) => v.toFixed(3)}
              tooltip="Kolmogorov–Smirnov test. A feature also drifts when p < this value and PSI ≥ 0.1 (guards against KS over-sensitivity on large samples)."
              disabled={!editable}
            />
            <SliderControl
              control={form.control}
              name="drift_share_threshold"
              label="Dataset drift share"
              min={0.05}
              max={1}
              step={0.05}
              format={(v) => `${Math.round(v * 100)}%`}
              tooltip="The dataset is flagged as drifting when at least this share of features drift."
              disabled={!editable}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex gap-3">
              <span className="flex size-8 items-center justify-center rounded-lg bg-info-soft text-info">
                <Bot className="size-4" aria-hidden />
              </span>
              <div>
                <CardTitle>Autopilot</CardTitle>
                <CardDescription>
                  What Driftwise does on its own when drift is detected
                </CardDescription>
              </div>
            </div>
          </CardHeader>
          <CardContent className="divide-y divide-border">
            <SwitchField
              control={form.control}
              name="auto_retrain"
              label="Retrain on drift"
              description="Queue a retrain pipeline automatically when a check finds dataset drift."
              disabled={!editable}
            />
            <SwitchField
              control={form.control}
              name="include_feedback"
              label="Learn from production"
              description="Include labelled production predictions in the training data."
              disabled={!editable}
            />
            {model.policy.data_check_policy !== undefined && (
              <IfFeature feature="data_checks">
                <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2 py-3">
                  <div>
                    <label htmlFor="policy-data_check_policy" className="text-[13px] font-medium">
                      Data checks before training
                    </label>
                    <p className="mt-0.5 text-[13px] text-muted-foreground">
                      Missing values, types, ranges and new classes, compared with the reference.
                    </p>
                  </div>
                  <Controller
                    control={form.control}
                    name="data_check_policy"
                    render={({ field }) => (
                      <Select
                        value={field.value ?? "warn"}
                        onValueChange={field.onChange}
                        disabled={!editable}
                      >
                        <SelectTrigger id="policy-data_check_policy" className="w-44">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="warn">Warn and train</SelectItem>
                          <SelectItem value="block">Block the training</SelectItem>
                        </SelectContent>
                      </Select>
                    )}
                  />
                </div>
              </IfFeature>
            )}
            <SwitchField
              control={form.control}
              name="auto_promote"
              label="Auto-promote"
              description="Promote candidates that pass the gate. Turn off to require human review."
              disabled={!editable}
            />
            {autoRetrain && !autoPromote && (
              <p className="pt-3 text-xs text-muted-foreground">
                Retrained candidates will wait as challengers until someone promotes them.
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex gap-3">
              <span className="flex size-8 items-center justify-center rounded-lg bg-success-soft text-success">
                <ShieldCheck className="size-4" aria-hidden />
              </span>
              <div>
                <CardTitle>Promotion gate</CardTitle>
                <CardDescription>
                  A candidate must beat the champion by this margin
                  {hasGuardrails ? " without regressing on its guardrails" : ""}
                </CardDescription>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-6">
            <Field label="Metric" htmlFor="policy-metric">
              <Controller
                control={form.control}
                name="promotion_metric"
                render={({ field }) => (
                  <Select value={field.value} onValueChange={field.onChange} disabled={!editable}>
                    <SelectTrigger id="policy-metric">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {[
                        "accuracy",
                        "f1_macro",
                        "precision_macro",
                        "recall_macro",
                        "roc_auc_ovr",
                      ].map((m) => (
                        <SelectItem key={m} value={m}>
                          {metricLabel(m)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
            </Field>
            <SliderControl
              control={form.control}
              name="promotion_min_delta"
              label="Minimum improvement"
              min={0}
              max={0.05}
              step={0.001}
              format={(v) => `+${(v * 100).toFixed(1)} pp`}
              tooltip="The candidate's metric minus the champion's (both measured on the same held-out data) must be at least this."
              disabled={!editable}
            />
            {hasGuardrails && (
              <GuardrailFields
                control={form.control}
                primary={primaryMetric}
                disabled={!editable}
              />
            )}
            {hasShadow && (
              <ShadowFields
                control={form.control}
                register={form.register}
                errors={errors}
                disabled={!editable}
              />
            )}
          </CardContent>
        </Card>

        {accuracyOn && hasAccuracy && (
          <AccuracyPolicyCard
            control={form.control}
            register={form.register}
            errors={errors}
            enabled={!!accuracyEnabled}
            disabled={!editable}
          />
        )}
      </fieldset>

      <div
        className={cn(
          "flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card/90 px-4 py-3",
          isDirty && "sticky bottom-4 z-10 shadow-lg backdrop-blur",
        )}
      >
        <p className="text-[13px] text-muted-foreground">
          {isDirty ? (
            <span className="font-medium text-warning">Unsaved changes</span>
          ) : model.policy.updated_at ? (
            <>
              Last updated <TimeAgo value={model.policy.updated_at} /> by{" "}
              {formatActor(model.policy.updated_by)}
            </>
          ) : (
            "Default policy"
          )}
        </p>
        <div className="ml-auto flex gap-2">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={!isDirty}
            onClick={() => form.reset()}
          >
            <Undo2 /> Discard
          </Button>
          <Button
            type="submit"
            variant="primary"
            size="sm"
            disabled={!editable || !isDirty}
            loading={update.isPending}
          >
            <Save /> Save policy
          </Button>
        </div>
      </div>
    </form>
  );
}
