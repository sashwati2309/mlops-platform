import {
  Check,
  CircleQuestionMark,
  Dices,
  FileSpreadsheet,
  Loader2,
  RotateCcw,
  Sparkles,
  Waves,
  X,
  Zap,
} from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { toast } from "sonner";
import { SERIES } from "@/components/charts/chart-kit";
import { Explanation } from "@/components/common/explanation";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CodeBlock } from "@/components/ui/code-block";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { toastError } from "@/lib/notify";
import {
  useDataset,
  useDatasets,
  useFeedback,
  useModel,
  useModels,
  usePredict,
  usePredictions,
} from "@/lib/api/hooks";
import { useAuth } from "@/lib/auth";
import type { DatasetProfile, FeatureSchema, ModelDetail, PredictResponse } from "@/lib/api/types";
import { formatMs, formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";

type Values = Record<string, number>;

interface Range {
  min: number;
  max: number;
  step: number;
  median: number;
  std: number;
}

function rangeFor(profile: DatasetProfile | undefined, f: FeatureSchema): Range {
  const p = profile?.features[f.name];
  if (!p) return { min: 0, max: 10, step: 0.1, median: 1, std: 1 };
  const span = p.max - p.min || 1;
  const min = Math.max(0, p.min - span * 0.15);
  const max = p.max + span * 0.15;
  const magnitude = 10 ** Math.floor(Math.log10(span));
  return { min, max, step: magnitude / 100, median: p.p50, std: p.std };
}

/** Event-time helper (kept outside components: random choice is not render logic). */
function pickRandom<T>(items: T[]): T | undefined {
  return items.length ? items[Math.floor(Math.random() * items.length)] : undefined;
}

function roundTo(v: number, step: number) {
  const digits = Math.max(0, -Math.floor(Math.log10(step)));
  return Number(v.toFixed(digits));
}

function snippets(model: string, values: Values) {
  const body = JSON.stringify({ instances: [values], return_probabilities: true }, null, 2);
  const origin = typeof window === "undefined" ? "http://localhost:8000" : window.location.origin;
  return {
    curl: `curl -X POST ${origin}/api/v1/models/${model}/predict \\\n  -H "X-API-Key: $DRIFTWISE_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify({ instances: [values] })}'`,
    python: `import os, requests\n\nresp = requests.post(\n    "${origin}/api/v1/models/${model}/predict",\n    headers={"X-API-Key": os.environ["DRIFTWISE_API_KEY"]},\n    json=${body.replace(/true/g, "True").replace(/\n/g, "\n    ")},\n    timeout=10,\n)\nresp.raise_for_status()\nprint(resp.json()["predictions"][0])`,
    javascript: `const res = await fetch("${origin}/api/v1/models/${model}/predict", {\n  method: "POST",\n  headers: {\n    "X-API-Key": process.env.DRIFTWISE_API_KEY,\n    "Content-Type": "application/json",\n  },\n  body: JSON.stringify(${body.replace(/\n/g, "\n  ")}),\n});\nconst { predictions } = await res.json();\nconsole.log(predictions[0]);`,
  };
}

function ProbabilityBars({ result, classes }: { result: PredictResponse; classes: string[] }) {
  const reduce = useReducedMotion();
  const p = result.predictions[0]!;
  const probs = p.probabilities ?? {};
  return (
    <ul className="space-y-3" aria-label="Class probabilities">
      {classes.map((c, i) => {
        const v = probs[c] ?? 0;
        const top = c === p.prediction;
        return (
          <li key={c}>
            <div className="mb-1 flex items-center justify-between text-[13px]">
              <span className={cn("font-mono text-xs", top && "font-semibold text-foreground")}>
                {c}
              </span>
              <span className={cn("tabular", top ? "font-semibold" : "text-muted-foreground")}>
                {formatPercent(v)}
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-muted">
              <motion.div
                key={`${p.id}-${c}`}
                className="h-full rounded-full"
                style={{ background: SERIES[i % SERIES.length], opacity: top ? 1 : 0.55 }}
                initial={reduce ? { width: `${v * 100}%` } : { width: 0 }}
                animate={{ width: `${v * 100}%` }}
                transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1], delay: i * 0.05 }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function FeedbackControls({ model, result }: { model: ModelDetail; result: PredictResponse }) {
  const feedback = useFeedback(model.name);
  const [state, setState] = useState<"idle" | "pick" | "done">("idle");
  const p = result.predictions[0]!;
  const send = async (label: string) => {
    try {
      await feedback.mutateAsync({ id: p.id, label });
      setState("done");
      toast.success("Feedback recorded", {
        description: `Ground truth "${label}" will count toward live accuracy and the next retrain.`,
      });
    } catch (err) {
      toastError(err, { title: "Couldn't record feedback" });
    }
  };
  if (state === "done")
    return (
      <p className="flex items-center gap-1.5 text-[13px] text-success">
        <Check className="size-4" /> Thanks — feedback recorded.
      </p>
    );
  return (
    <div className="space-y-2">
      <p className="text-xs text-muted-foreground">Was this prediction right?</p>
      <div className="flex flex-wrap gap-2">
        <PermissionGate capability="feedback">
          <Button
            size="xs"
            variant="secondary"
            onClick={() => send(p.prediction)}
            loading={feedback.isPending && state === "idle"}
          >
            <Check className="text-success" /> Correct
          </Button>
        </PermissionGate>
        <PermissionGate capability="feedback">
          <Button size="xs" variant="secondary" onClick={() => setState("pick")}>
            <X className="text-danger" /> Incorrect
          </Button>
        </PermissionGate>
      </div>
      {state === "pick" && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          <span className="text-xs text-muted-foreground">Actual class:</span>
          {model.class_names
            .filter((c) => c !== p.prediction)
            .map((c) => (
              <Button
                key={c}
                size="xs"
                variant="outline"
                className="font-mono"
                onClick={() => send(c)}
              >
                {c}
              </Button>
            ))}
        </div>
      )}
    </div>
  );
}

function PlaygroundForm({ model }: { model: ModelDetail }) {
  const datasets = useDatasets(model.name);
  const reference = datasets.data?.find((d) => d.kind === "reference") ?? datasets.data?.[0];
  const dataset = useDataset(reference?.id);
  const profile = dataset.data?.profile;
  const features = model.schema.features;
  const ranges = useMemo(
    () => Object.fromEntries(features.map((f) => [f.name, rangeFor(profile, f)])),
    [features, profile],
  );
  const medians = useMemo(
    () =>
      Object.fromEntries(
        features.map((f) => [f.name, roundTo(ranges[f.name]!.median, ranges[f.name]!.step)]),
      ),
    [features, ranges],
  );
  const [edited, setEdited] = useState<Values>({});
  const values: Values = { ...medians, ...edited };
  const predict = usePredict(model.name);
  const { can } = useAuth();
  const recent = usePredictions(model.name, { limit: 8 }, { refetchInterval: 5000 });
  const [result, setResult] = useState<PredictResponse | null>(null);
  /** The inputs behind `result`; the form may have changed since. */
  const [scored, setScored] = useState<Values>({});
  const [explaining, setExplaining] = useState(false);
  const [lang, setLang] = useState("curl");

  const run = async (v: Values = values) => {
    try {
      setResult(await predict.mutateAsync({ instances: [v], return_probabilities: true }));
      setScored(v);
    } catch (err) {
      toastError(err, { title: "Prediction failed" });
    }
  };

  const randomRow = () => {
    const rows = dataset.data?.preview ?? [];
    if (!rows.length) return;
    const row = pickRandom(rows)!;
    const next = Object.fromEntries(
      features.map((f) => [f.name, Number(row[f.name] ?? medians[f.name])]),
    );
    setEdited(next);
    void run(next);
  };

  const driftedSample = () => {
    // Shift the two most variable features by ~2 SD — what the simulator does with drift = 1.
    const rows = dataset.data?.preview ?? [];
    const base = pickRandom(rows) ?? medians;
    const top = [...features]
      .sort(
        (a, b) =>
          ranges[b.name]!.std / (ranges[b.name]!.median || 1) -
          ranges[a.name]!.std / (ranges[a.name]!.median || 1),
      )
      .slice(0, 2);
    const next = Object.fromEntries(
      features.map((f) => {
        const r = ranges[f.name]!;
        const v = Number(base[f.name] ?? medians[f.name]);
        return [
          f.name,
          roundTo(top.some((t) => t.name === f.name) ? Math.min(r.max, v + 2 * r.std) : v, r.step),
        ];
      }),
    );
    setEdited(next);
    void run(next);
    toast.info("Drifted sample", {
      description: `Shifted ${top.map((t) => t.name).join(" and ")} by about two standard deviations.`,
    });
  };

  const code = snippets(model.name, values);
  const p = result?.predictions[0];

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
      <div className="space-y-4">
        <Card>
          <CardHeader className="flex-col sm:flex-row">
            <div>
              <CardTitle>Input features</CardTitle>
              <CardDescription>
                Ranges come from the reference dataset profile
                {reference ? ` (${reference.name})` : ""}. Values start at the median.
              </CardDescription>
            </div>
            <div className="flex shrink-0 flex-wrap gap-1.5 sm:flex-nowrap">
              <Button size="xs" variant="secondary" onClick={randomRow} disabled={!dataset.data}>
                <Dices /> Random reference row
              </Button>
              <Button
                size="xs"
                variant="secondary"
                onClick={driftedSample}
                disabled={!dataset.data}
              >
                <Waves /> Drifted sample
              </Button>
              <Button
                size="xs"
                variant="ghost"
                onClick={() => setEdited({})}
                aria-label="Reset to medians"
              >
                <RotateCcw />
              </Button>
            </div>
          </CardHeader>
          <CardContent>
            {/* Wait for the reference profile: the inputs' ranges and defaults come from it, and
                showing placeholder values first let early edits be lost when it arrived. */}
            {datasets.isPending || (dataset.isPending && reference) ? (
              <div className="grid gap-5 md:grid-cols-2">
                {features.slice(0, 6).map((f) => (
                  <Skeleton key={f.name} className="h-12" />
                ))}
              </div>
            ) : (
              <div
                className={cn(
                  "grid gap-x-8 gap-y-5",
                  features.length > 4 ? "md:grid-cols-2" : "md:grid-cols-2",
                  features.length > 14 && "max-h-[560px] overflow-y-auto pr-2",
                )}
              >
                {features.map((f) => {
                  const r = ranges[f.name]!;
                  const v = values[f.name]!;
                  return (
                    <div key={f.name} className="grid gap-2">
                      <div className="flex items-center justify-between gap-3">
                        <label
                          htmlFor={`feat-${f.name}`}
                          className="min-w-0 truncate font-mono text-xs"
                          title={f.description}
                        >
                          {f.name}
                          {f.unit && (
                            <span className="ml-1 font-sans text-muted-foreground">({f.unit})</span>
                          )}
                        </label>
                        <Input
                          id={`feat-${f.name}`}
                          type="number"
                          step={r.step}
                          value={Number.isFinite(v) ? v : ""}
                          onChange={(e) =>
                            setEdited((s) => ({ ...s, [f.name]: Number(e.target.value) }))
                          }
                          className="tabular h-7 w-24 text-right font-mono text-xs"
                        />
                      </div>
                      <Slider
                        thumbLabel={f.name}
                        min={roundTo(r.min, r.step)}
                        max={roundTo(r.max, r.step)}
                        step={r.step}
                        value={[v]}
                        onValueChange={([nv]) =>
                          setEdited((s) => ({ ...s, [f.name]: roundTo(nv ?? r.median, r.step) }))
                        }
                      />
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
          <div className="flex items-center gap-3 border-t border-border px-5 py-3">
            <p className="text-xs text-muted-foreground" id="predict-note">
              {!can("predict")
                ? "Viewers can explore inputs and code; sending predictions needs the Editor role."
                : model.champion
                  ? `Served by the current champion (v${model.champion.version}).`
                  : "No champion yet — train and promote a version to serve predictions."}
            </p>
            <PermissionGate capability="predict">
              <Button
                variant="primary"
                size="sm"
                className="ml-auto"
                onClick={() => run()}
                loading={predict.isPending}
                disabled={!model.champion}
                aria-describedby="predict-note"
              >
                <Zap /> Predict
              </Button>
            </PermissionGate>
          </div>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Call it from code</CardTitle>
              <CardDescription>
                Same request, with the inputs above. Create a key in{" "}
                <Link
                  to="/settings/api-keys"
                  className="text-brand underline decoration-brand/40 underline-offset-2 hover:decoration-brand"
                >
                  Settings → API keys
                </Link>
                .
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <Tabs value={lang} onValueChange={setLang}>
              <TabsList variant="pill" className="mb-3">
                <TabsTrigger value="curl">curl</TabsTrigger>
                <TabsTrigger value="python">Python</TabsTrigger>
                <TabsTrigger value="javascript">JavaScript</TabsTrigger>
              </TabsList>
              <TabsContent value="curl">
                <CodeBlock code={code.curl} language="bash" />
              </TabsContent>
              <TabsContent value="python">
                <CodeBlock code={code.python} language="python" />
              </TabsContent>
              <TabsContent value="javascript">
                <CodeBlock code={code.javascript} language="javascript" />
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>
      </div>

      <div className="space-y-4">
        <Card className="overflow-hidden xl:sticky xl:top-20">
          <div className="relative border-b border-border bg-gradient-to-br from-brand-soft/80 via-transparent to-transparent p-5">
            <p className="text-xs font-medium text-muted-foreground">Prediction</p>
            {predict.isPending ? (
              <div className="mt-3 flex items-center gap-2 text-muted-foreground">
                <Loader2 className="size-4 animate-spin" /> Scoring…
              </div>
            ) : p ? (
              <motion.div
                key={p.id}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25 }}
                aria-live="polite"
              >
                <p className="mt-1 font-mono text-2xl font-semibold tracking-tight">
                  {p.prediction}
                </p>
                <p className="mt-1 text-[13px] text-muted-foreground">
                  {formatPercent(Math.max(...Object.values(p.probabilities ?? { x: 0 })))}{" "}
                  confidence · v{result!.model_version} · {formatMs(result!.latency_ms)}
                </p>
              </motion.div>
            ) : (
              <p className="mt-2 text-[13px] text-muted-foreground">
                Adjust the inputs or pick a preset, then press Predict.
              </p>
            )}
          </div>
          <CardContent className="space-y-5 pt-5">
            {result ? (
              <>
                <ProbabilityBars result={result} classes={model.class_names} />
                <IfFeature feature="explanations">
                  <div className="space-y-3">
                    <Button
                      size="xs"
                      variant="secondary"
                      aria-expanded={explaining}
                      onClick={() => setExplaining(!explaining)}
                    >
                      <CircleQuestionMark /> Why this prediction?
                    </Button>
                    {explaining && (
                      <Explanation
                        model={model.name}
                        version={result.model_version}
                        instance={scored}
                      />
                    )}
                  </div>
                </IfFeature>
                <FeedbackControls key={result.predictions[0]!.id} model={model} result={result} />
                <p className="font-mono text-[11px] text-muted-foreground">
                  id {result.predictions[0]!.id}
                </p>
              </>
            ) : (
              <EmptyState
                compact
                icon={Sparkles}
                title="No prediction yet"
                description="Results show class probabilities and let you record ground truth."
              />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Recent predictions</CardTitle>
              <CardDescription>Live stream for {model.name}</CardDescription>
            </div>
            <Badge variant="success" dot pulse>
              Live
            </Badge>
          </CardHeader>
          <CardContent>
            {recent.isPending ? (
              <Skeleton className="h-48" />
            ) : (
              <ul className="divide-y divide-border">
                {recent.data?.items.map((r) => (
                  <li key={r.id} className="flex items-center gap-3 py-2 text-[13px]">
                    <span className="font-mono text-xs font-medium">{r.prediction}</span>
                    <span className="tabular text-xs text-muted-foreground">
                      {formatPercent(Math.max(...Object.values(r.probabilities ?? { x: 0 })), 0)}
                    </span>
                    <Badge
                      variant={r.source === "ui" ? "brand" : "outline"}
                      className="ml-auto w-[72px] justify-center"
                    >
                      {r.source}
                    </Badge>
                    <span className="w-24 shrink-0 text-right text-xs whitespace-nowrap text-muted-foreground">
                      <TimeAgo value={r.created_at} />
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

export default function PlaygroundPage() {
  const [params, setParams] = useSearchParams();
  const models = useModels();
  // "" (not undefined) until the models load, so the Select is controlled from the first render.
  const name = params.get("model") ?? models.data?.[0]?.name ?? "";
  const model = useModel(name);

  return (
    <>
      <PageHeader
        title="Playground"
        description="Send a request to any champion model, see class probabilities, and label the result — exactly what your services do through the API."
        actions={
          <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
            <IfFeature feature="batch_scoring">
              {name && (
                <Button variant="secondary" asChild>
                  <Link to={`/models/${name}/batch`}>
                    <FileSpreadsheet /> Score a file
                  </Link>
                </Button>
              )}
            </IfFeature>
            <Select value={name} onValueChange={(v) => setParams({ model: v }, { replace: true })}>
              <SelectTrigger className="w-full sm:w-72" aria-label="Model">
                <SelectValue placeholder="Choose a model" />
              </SelectTrigger>
              <SelectContent>
                {(models.data ?? []).map((m) => (
                  <SelectItem key={m.name} value={m.name}>
                    {m.display_name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        }
      />
      {model.isError ? (
        <ErrorState error={model.error} onRetry={() => model.refetch()} />
      ) : !model.data ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
          <Skeleton className="h-[420px] rounded-xl" />
          <Skeleton className="h-[420px] rounded-xl" />
        </div>
      ) : (
        <PlaygroundForm key={model.data.name} model={model.data} />
      )}
    </>
  );
}
