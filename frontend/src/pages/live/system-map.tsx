import { useQueryClient } from "@tanstack/react-query";
import {
  Boxes,
  ChevronDown,
  Cog,
  Database,
  ExternalLink,
  FlaskConical,
  HardDrive,
  Server,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ErrorState } from "@/components/common/states";
import { LineageView } from "@/components/lineage/lineage-view";
import { LiveControls, useModelParam } from "@/components/live/live-controls";
import { SystemMap } from "@/components/live/system-map";
import { IfFeature } from "@/components/common/feature-gate";
import { PermissionGate } from "@/components/common/permission-gate";
import {
  DemoStoryDialog,
  DemoStoryPanel,
  SimulateDriftButton,
} from "@/components/models/demo-story";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import {
  qk,
  useDatasets,
  useFeature,
  useEvents,
  useLive,
  useOverview,
  usePolicies,
  useSystemHealth,
  useSystemInfo,
} from "@/lib/api/hooks";
import type { Live } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { IS_MOCK } from "@/lib/env";
import { formatDuration, formatMs } from "@/lib/format";
import { buildStages, headline } from "@/lib/system-map";

/** New events or finished jobs change what the slower queries say: fetch those again at once. */
function useRefreshOnChange(live: Live | undefined) {
  const qc = useQueryClient();
  const seen = useRef<string | null>(null);
  const mark = live && `${live.events[0]?.id}:${live.jobs.map((j) => j.id).join()}`;
  useEffect(() => {
    if (!mark) return;
    if (seen.current !== null && seen.current !== mark) {
      void qc.invalidateQueries({ queryKey: qk.overview });
      void qc.invalidateQueries({ queryKey: ["events"] });
      void qc.invalidateQueries({ queryKey: ["datasets"] });
    }
    seen.current = mark;
  }, [mark, qc]);
}

function PlatformRow() {
  const health = useSystemHealth();
  const info = useSystemInfo();
  const c = health.data?.components;
  const storage = !IS_MOCK && info.data?.object_store_console_url;
  const parts = [
    {
      label: "API",
      icon: Server,
      status: health.isError ? "down" : c && "up",
      detail: health.data && `Up ${formatDuration(health.data.uptime_s)}`,
      to: "/settings/system",
    },
    {
      label: "Database",
      icon: Database,
      status: c?.database.status,
      detail: c?.database.latency_ms != null && `Answers in ${formatMs(c.database.latency_ms)}`,
      to: "/settings/system",
    },
    {
      label: "MLflow",
      icon: FlaskConical,
      status: c?.mlflow.status,
      detail: c?.mlflow.latency_ms != null && `Answers in ${formatMs(c.mlflow.latency_ms)}`,
      to: "/settings/system",
    },
    {
      label: "Worker",
      icon: Cog,
      status: c?.worker.status,
      detail: c && (c.worker.status === "up" ? "Runs the jobs" : "Jobs are waiting"),
      to: "/jobs",
    },
  ];
  return (
    <section aria-labelledby="platform" className="mt-10">
      <h2 id="platform" className="mb-3 text-center text-xs font-medium text-muted-foreground">
        Everything above runs on
      </h2>
      <Card>
        <ul className="grid divide-y divide-border sm:auto-cols-fr sm:grid-flow-col sm:divide-x sm:divide-y-0">
          {parts.map((p) => (
            <li key={p.label} className="relative flex items-center gap-3 px-4 py-3">
              <p.icon className="size-4 shrink-0 text-muted-foreground" aria-hidden />
              <div className="min-w-0 flex-1">
                <Link
                  to={p.to}
                  className="text-[13px] font-medium outline-none after:absolute after:inset-0 after:rounded-xl hover:text-brand focus-visible:after:ring-2 focus-visible:after:ring-ring"
                >
                  {p.label}
                </Link>
                <p className="text-xs text-muted-foreground">{p.detail || "—"}</p>
              </div>
              {p.status && (
                <Badge variant={p.status === "up" ? "success" : "danger"} dot>
                  {p.status === "up" ? "Up" : "Down"}
                </Badge>
              )}
            </li>
          ))}
          {storage && (
            <li className="relative flex items-center gap-3 px-4 py-3">
              <HardDrive className="size-4 shrink-0 text-muted-foreground" aria-hidden />
              <div className="min-w-0 flex-1">
                <a
                  href={storage}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[13px] font-medium outline-none after:absolute after:inset-0 after:rounded-xl hover:text-brand focus-visible:after:ring-2 focus-visible:after:ring-ring"
                >
                  Storage <ExternalLink className="size-3" aria-hidden />
                  <span className="sr-only">(opens in a new tab)</span>
                </a>
                <p className="truncate text-xs text-muted-foreground">Not checked here</p>
              </div>
            </li>
          )}
        </ul>
      </Card>
    </section>
  );
}

const COMPONENTS = { database: "database", mlflow: "MLflow", worker: "worker" } as const;

/** The lineage layer: every version of the chosen model, from its data to its drift reports. */
function LineageLayer({ model, label }: { model: string | undefined; label: string | undefined }) {
  return (
    <section aria-labelledby="lineage-layer" className="mt-10">
      <h2 id="lineage-layer" className="mb-3 text-center text-xs font-medium text-muted-foreground">
        {model ? `Lineage of ${label ?? model}` : "Lineage"}
      </h2>
      <Card>
        <CardContent className="pt-5">
          {model ? (
            <LineageView model={model} />
          ) : (
            <p className="text-[13px] text-muted-foreground">
              Choose a model above to trace each of its versions from the data it learned from to
              the drift reports about its predictions.
            </p>
          )}
        </CardContent>
      </Card>
    </section>
  );
}

type MapModel = { name: string; display_name: string; champion: unknown };

/**
 * "Simulate drift" on the map: for the chosen model, or, on the whole fleet, a menu of the models
 * with a champion. Choosing one there also narrows the map to it, so the viewer follows that loop.
 */
function MapSimulateDrift({
  model,
  models,
  onModelChange,
}: {
  model: string | undefined;
  models: MapModel[];
  onModelChange: (model: string) => void;
}) {
  const [target, setTarget] = useState<MapModel | null>(null);
  const { can } = useAuth();
  const ready = models.filter((m) => m.champion);
  if (!ready.length) return null;
  const chosen = model ? ready.find((r) => r.name === model) : undefined;
  return (
    <IfFeature feature="simulate_drift">
      {chosen ? (
        <SimulateDriftButton modelName={chosen.name} displayName={chosen.display_name} />
      ) : (
        !model && (
          <DropdownMenu>
            <PermissionGate capability="simulate">
              <DropdownMenuTrigger asChild disabled={!can("simulate")}>
                <Button variant="secondary" size="sm">
                  <FlaskConical className="max-sm:hidden" /> Simulate drift <ChevronDown />
                </Button>
              </DropdownMenuTrigger>
            </PermissionGate>
            <DropdownMenuContent align="end" className="w-56">
              <DropdownMenuLabel>Simulated traffic for</DropdownMenuLabel>
              {ready.map((m) => (
                <DropdownMenuItem
                  key={m.name}
                  onSelect={() => {
                    onModelChange(m.name);
                    setTarget(m);
                  }}
                >
                  {m.display_name}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )
      )}
      {/* Outside the branches: choosing a model narrows the map, and the dialog must stay. */}
      {target && (
        <DemoStoryDialog
          modelName={target.name}
          displayName={target.display_name}
          open
          onOpenChange={(open) => !open && setTarget(null)}
        />
      )}
    </IfFeature>
  );
}

/** Models whose demo story the map has seen running: their steps stay until they are old. */
function useStoryModels(live: Live | undefined, model: string | undefined): string[] {
  const [seen, setSeen] = useState<string[]>([]);
  const running = (live?.jobs ?? [])
    .filter((j) => j.type === "demo_story" && j.model_name)
    .map((j) => j.model_name);
  const fresh = [...new Set(running.filter((name) => !seen.includes(name)))];
  // Adjusting state while rendering, not in an effect: React renders again at once.
  if (fresh.length) setSeen([...seen, ...fresh]);
  if (model) return [model];
  return [...seen, ...fresh];
}

export default function SystemMapPage() {
  const [model, setModel] = useModelParam();
  const [params, setParams] = useSearchParams();
  const lineageOn = useFeature("lineage") === true;
  const showLineage = lineageOn && params.get("layer") === "lineage";
  const setLineage = (on: boolean) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        if (on) next.set("layer", "lineage");
        else next.delete("layer");
        return next;
      },
      { replace: true },
    );
  const [paused, setPaused] = useState(false);
  const live = useLive(model, paused);
  const overview = useOverview();
  const health = useSystemHealth();
  const events = useEvents({ model, limit: 200 });
  const datasets = useDatasets(model);
  const all = overview.data?.models ?? [];
  const models = model ? all.filter((m) => m.name === model) : all;
  const policies = usePolicies(models.map((m) => m.name));
  const storyModels = useStoryModels(live.data, model);
  useRefreshOnChange(live.data);

  const input = live.data && {
    live: live.data,
    models,
    model,
    datasets: datasets.data,
    policies: policies.data,
    events: events.data?.items,
  };
  const down = (Object.keys(COMPONENTS) as (keyof typeof COMPONENTS)[])
    .filter((k) => health.data?.components[k].status === "down")
    .map((k) => COMPONENTS[k]);
  const failed = !live.data && live.isError ? live : !overview.data && overview.isError && overview;

  return (
    <>
      <PageHeader
        title="System map"
        description="Where your models are, and what is happening now. Select a box to open its page."
        actions={
          <>
            <MapSimulateDrift model={model} models={all} onModelChange={setModel} />
            <LiveControls
              live={live}
              paused={paused}
              onPausedChange={setPaused}
              model={model}
              onModelChange={setModel}
            />
          </>
        }
      />
      <IfFeature feature="simulate_drift">
        {storyModels.map((name) => (
          <DemoStoryPanel key={name} modelName={name} className="mb-6" showModel={!model} />
        ))}
      </IfFeature>
      {failed ? (
        <ErrorState
          error={failed.error}
          onRetry={() => failed.refetch()}
          back={model ? { to: "/map", label: "Show all models" } : null}
        />
      ) : !input || !overview.data ? (
        <div className="grid gap-7 lg:grid-cols-3 lg:gap-x-14 lg:gap-y-20">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-36 rounded-xl" />
          ))}
        </div>
      ) : models.length === 0 ? (
        <EmptyState
          icon={Boxes}
          title={model ? "This model is archived" : "No models yet"}
          description={
            model
              ? "The map shows models that are in use."
              : "Create a model, and the map fills itself."
          }
          action={
            <Button variant="secondary" size="sm" asChild>
              <Link to={model ? "/map" : "/models"}>
                {model ? "Show all models" : "Open models"}
              </Link>
            </Button>
          }
        />
      ) : (
        <>
          {lineageOn && (
            <div className="mb-4 flex items-center justify-end gap-2">
              <label htmlFor="lineage-layer-switch" className="text-xs text-muted-foreground">
                Lineage layer
              </label>
              <Switch
                id="lineage-layer-switch"
                checked={showLineage}
                onCheckedChange={setLineage}
              />
            </div>
          )}
          <SystemMap
            stages={buildStages(input)}
            headline={headline(input, down)}
            moving={!paused}
          />
          {showLineage && <LineageLayer model={model} label={models[0]?.display_name} />}
        </>
      )}
      <PlatformRow />
    </>
  );
}
