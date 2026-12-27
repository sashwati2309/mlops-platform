import {
  Archive,
  ArchiveRestore,
  BookOpenCheck,
  ChevronDown,
  FileSpreadsheet,
  Ghost,
  GitCompareArrows,
  Play,
  Radar,
  RotateCcw,
  SquareTerminal,
  Crown,
} from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { toast } from "sonner";
import { LaunchJobDialog } from "@/components/jobs/launch-job-dialog";
import { ArchiveDialog } from "@/components/models/archive-dialog";
import { DemoStoryPanel, SimulateDriftButton } from "@/components/models/demo-story";
import { PromoteDialog, RollbackDialog } from "@/components/models/promote-dialogs";
import { StartShadowDialog } from "@/components/models/shadow-panel";
import { IfFeature } from "@/components/common/feature-gate";
import { ModelAccuracyBadge } from "@/components/models/accuracy-card";
import { modelSnippet, NotebookDialog } from "@/components/common/notebook-link";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { toastError } from "@/lib/notify";
import {
  useDatasets,
  useFeature,
  useModel,
  useNotebookLink,
  useRunDriftCheck,
  useSetArchived,
  useShadowTests,
  useVersions,
} from "@/lib/api/hooks";
import { useAuth } from "@/lib/auth";
import { MODEL_TABS } from "@/lib/constants";
import { displayReason, formatInterval } from "@/lib/domain";
import { MonitoringTab } from "./tabs/monitoring-tab";
import { OverviewTab } from "./tabs/overview-tab";
import { PolicyTab } from "./tabs/policy-tab";
import { PredictionsTab } from "./tabs/predictions-tab";
import { VersionsTab } from "./tabs/versions-tab";

type Tab = (typeof MODEL_TABS)[number];
const TAB_LABELS: Record<Tab, string> = {
  overview: "Overview",
  versions: "Versions",
  monitoring: "Monitoring",
  predictions: "Predictions",
  policy: "Policy",
};

export default function ModelDetailPage() {
  const { name = "", tab: tabParam } = useParams();
  const navigate = useNavigate();
  const { can } = useAuth();
  const model = useModel(name);
  const versions = useVersions(name);
  const datasets = useDatasets(name);
  const driftCheck = useRunDriftCheck(name);
  const setArchived = useSetArchived(name);
  const [archiveOpen, setArchiveOpen] = useState(false);
  const [launchOpen, setLaunchOpen] = useState(false);
  const [promoteOpen, setPromoteOpen] = useState(false);
  const [rollbackOpen, setRollbackOpen] = useState(false);
  const [notebookOpen, setNotebookOpen] = useState(false);
  const notebookUrl = useNotebookLink();
  const [shadowOpen, setShadowOpen] = useState(false);
  const shadowOn = useFeature("shadow") === true;
  const shadowTests = useShadowTests(name, { limit: 5 }, { enabled: shadowOn });
  const runningShadow = shadowTests.data?.items.find((t) => t.status === "running");
  const tab: Tab = (MODEL_TABS as readonly string[]).includes(tabParam ?? "")
    ? (tabParam as Tab)
    : "overview";

  if (tabParam && !(MODEL_TABS as readonly string[]).includes(tabParam)) {
    return (
      <ErrorState
        error={new Error(`There is no "${tabParam}" tab on a model page.`)}
        title="Page not found"
        back={{ to: `/models/${encodeURIComponent(name)}`, label: "Back to model" }}
      />
    );
  }
  if (model.isError) return <ErrorState error={model.error} onRetry={() => model.refetch()} />;

  const m = model.data;
  const list = versions.data ?? [];
  const referenceName = datasets.data?.find((d) => d.id === m?.reference_dataset_id)?.name;
  const champion = list.find((v) => v.aliases.includes("champion")) ?? null;
  const challenger = list.find((v) => v.aliases.includes("challenger")) ?? null;
  const previous = list.find((v) => v.aliases.includes("previous")) ?? null;

  const runCheck = async () => {
    try {
      const job = await driftCheck.mutateAsync({});
      toast.success(`Drift check #${job.id} queued`, {
        action: { label: "View job", onClick: () => navigate(`/jobs/${job.id}`) },
      });
    } catch (err) {
      toastError(err, { title: "Couldn't start the drift check" });
    }
  };

  const archived = !!m?.archived_at;
  const restore = async () => {
    try {
      const restored = await setArchived.mutateAsync(false);
      toast.success(`${restored.display_name} is back in use`);
    } catch (err) {
      toastError(err, { title: "Couldn't restore the model" });
    }
  };

  return (
    <>
      <header className="mb-6">
        {m ? (
          <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
            <div className="min-w-0 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-xl font-semibold tracking-tight md:text-2xl">
                  {m.display_name}
                </h1>
                {archived ? (
                  <Badge variant="neutral">Archived</Badge>
                ) : (
                  <>
                    <StatusBadge status={m.drift_status} />
                    <ModelAccuracyBadge name={m.name} />
                  </>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[13px] text-muted-foreground">
                <code className="font-mono text-xs text-foreground/80">{m.name}</code>
                <span aria-hidden className="max-sm:hidden">
                  ·
                </span>
                {m.reference_dataset_id != null ? (
                  <span title={`Created from ${m.dataset}`}>
                    reference{" "}
                    <Link
                      to={`/datasets/${m.reference_dataset_id}`}
                      className="text-foreground/80 underline-offset-2 hover:text-brand hover:underline"
                    >
                      {referenceName ?? `dataset #${m.reference_dataset_id}`}
                    </Link>
                  </span>
                ) : (
                  <span>dataset {m.dataset}</span>
                )}
                <span aria-hidden className="max-sm:hidden">
                  ·
                </span>
                <span>
                  {m.n_features} features → {m.class_names.length} classes
                </span>
                <span aria-hidden className="max-sm:hidden">
                  ·
                </span>
                <span>
                  {m.policy.enabled && !archived
                    ? `drift checks every ${formatInterval(m.policy.drift_check_interval_minutes)}`
                    : "scheduled drift checks paused"}
                </span>
                {m.champion && (
                  <StatusBadge status="champion" label={`Champion v${m.champion.version}`} />
                )}
                {m.challenger && (
                  <StatusBadge status="challenger" label={`Challenger v${m.challenger.version}`} />
                )}
              </div>
              {m.description && (
                <p className="max-w-3xl text-[13px] leading-relaxed text-muted-foreground">
                  {m.description}
                </p>
              )}
            </div>
            <div className="flex shrink-0 flex-wrap items-center gap-2">
              {!archived && (
                <>
                  <IfFeature feature="playground">
                    <Button variant="secondary" size="sm" asChild>
                      <Link to={`/playground?model=${m.name}`}>
                        <SquareTerminal className="max-sm:hidden" /> Try it
                      </Link>
                    </Button>
                  </IfFeature>
                  {m.champion && (
                    <SimulateDriftButton modelName={m.name} displayName={m.display_name} />
                  )}
                  <PermissionGate capability="train">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={runCheck}
                      loading={driftCheck.isPending}
                    >
                      <Radar className="max-sm:hidden" /> Run drift check
                    </Button>
                  </PermissionGate>
                  <PermissionGate capability="train">
                    <Button variant="primary" size="sm" onClick={() => setLaunchOpen(true)}>
                      <Play /> Train
                    </Button>
                  </PermissionGate>
                </>
              )}
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="secondary" size="icon-sm" aria-label="More actions">
                    <ChevronDown />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent className="w-56">
                  <DropdownMenuItem
                    disabled={archived || !challenger || !can("promote")}
                    onSelect={() => setPromoteOpen(true)}
                  >
                    <Crown /> Promote challenger{challenger ? ` v${challenger.version}` : ""}
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    disabled={archived || !previous || !can("promote")}
                    onSelect={() => setRollbackOpen(true)}
                  >
                    <RotateCcw /> Roll back{previous ? ` to v${previous.version}` : ""}
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    disabled={list.length < 2}
                    onSelect={() =>
                      navigate(
                        `/models/${m.name}/compare?versions=${list
                          .slice(0, 2)
                          .map((v) => v.version)
                          .reverse()
                          .join(",")}`,
                      )
                    }
                  >
                    <GitCompareArrows /> Compare latest versions
                  </DropdownMenuItem>
                  {notebookUrl && (
                    <DropdownMenuItem onSelect={() => setNotebookOpen(true)}>
                      <BookOpenCheck /> Open in notebook
                    </DropdownMenuItem>
                  )}
                  {!archived && (
                    <IfFeature feature="shadow">
                      <DropdownMenuItem
                        disabled={
                          !can("shadow") ||
                          !champion ||
                          !!runningShadow ||
                          list.every((v) => v.aliases.includes("champion"))
                        }
                        onSelect={() => setShadowOpen(true)}
                      >
                        <Ghost /> Start shadow test…
                      </DropdownMenuItem>
                    </IfFeature>
                  )}
                  {!archived && (
                    <IfFeature feature="batch_scoring">
                      <DropdownMenuItem onSelect={() => navigate(`/models/${m.name}/batch`)}>
                        <FileSpreadsheet /> Batch predictions
                      </DropdownMenuItem>
                    </IfFeature>
                  )}
                  {!archived && (
                    <>
                      <DropdownMenuSeparator />
                      <DropdownMenuItem
                        disabled={!can("train")}
                        onSelect={() => setArchiveOpen(true)}
                      >
                        <Archive /> Archive model…
                      </DropdownMenuItem>
                    </>
                  )}
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <Skeleton className="h-7 w-72" />
            <Skeleton className="h-4 w-96" />
          </div>
        )}
      </header>

      {m?.archived_at && (
        <Card className="mb-6 flex flex-col gap-3 bg-muted/40 p-4 sm:flex-row sm:items-center">
          <div className="flex-1">
            <p className="text-[13px] font-medium">
              Archived <TimeAgo value={m.archived_at} />
            </p>
            <p className="text-[13px] text-muted-foreground">
              It serves no predictions and runs no jobs or scheduled checks. Versions, reports and
              predictions are kept.
            </p>
          </div>
          <PermissionGate capability="train">
            <Button size="sm" onClick={restore} loading={setArchived.isPending}>
              <ArchiveRestore /> Restore model
            </Button>
          </PermissionGate>
        </Card>
      )}

      {m && (
        <IfFeature feature="simulate_drift">
          <DemoStoryPanel modelName={m.name} className="mb-6" />
        </IfFeature>
      )}

      {m && !archived && challenger && challenger.status === "candidate" && (
        <Card className="mb-6 flex flex-col gap-3 border-info/30 bg-info-soft/40 p-4 sm:flex-row sm:items-center">
          <div className="flex-1">
            <p className="text-[13px] font-medium">
              Challenger v{challenger.version} is waiting for review
            </p>
            <p className="text-[13px] text-muted-foreground">
              {runningShadow?.version === challenger.version
                ? runningShadow.origin === "gate"
                  ? `It beat the champion and now answers live requests in a shadow test (#${runningShadow.id}) before the gate lets it through.`
                  : `It answers live requests in a shadow test (#${runningShadow.id}); see the numbers below.`
                : (displayReason(challenger.reason) ??
                  "It passed the promotion gate but auto-promote is off for this model.")}
            </p>
          </div>
          <div className="flex gap-2">
            <Button variant="secondary" size="sm" asChild>
              <Link
                to={`/models/${m.name}/compare?versions=${champion?.version ?? ""},${challenger.version}`}
              >
                <GitCompareArrows /> Compare
              </Link>
            </Button>
            <PermissionGate capability="promote">
              <Button variant="primary" size="sm" onClick={() => setPromoteOpen(true)}>
                <Crown /> Review &amp; promote
              </Button>
            </PermissionGate>
          </div>
        </Card>
      )}

      <Tabs
        value={tab}
        onValueChange={(t) =>
          navigate(t === "overview" ? `/models/${name}` : `/models/${name}/${t}`)
        }
      >
        <TabsList className="mb-6">
          {MODEL_TABS.map((t) => (
            <TabsTrigger key={t} value={t}>
              {TAB_LABELS[t]}
              {t === "versions" && list.length > 0 && (
                <Badge variant="neutral" className="h-4 px-1.5 text-[10px]">
                  {list.length}
                </Badge>
              )}
            </TabsTrigger>
          ))}
        </TabsList>
        {m && (
          <TabsContent value={tab}>
            {tab === "overview" && <OverviewTab model={m} />}
            {tab === "versions" && <VersionsTab model={m} versions={versions} />}
            {tab === "monitoring" && (
              <MonitoringTab model={m} onRunCheck={runCheck} running={driftCheck.isPending} />
            )}
            {tab === "predictions" && <PredictionsTab model={m} />}
            {tab === "policy" && <PolicyTab model={m} />}
          </TabsContent>
        )}
      </Tabs>

      {m && (
        <LaunchJobDialog
          open={launchOpen}
          onOpenChange={setLaunchOpen}
          defaultType="train"
          defaultModel={m.name}
          lockModel
        />
      )}
      {m && (
        <PromoteDialog
          modelName={m.name}
          version={challenger}
          champion={champion}
          open={promoteOpen}
          onOpenChange={setPromoteOpen}
        />
      )}
      {m && shadowOpen && (
        <StartShadowDialog
          model={m}
          versions={list}
          open={shadowOpen}
          onOpenChange={setShadowOpen}
        />
      )}
      {m && (
        <ArchiveDialog
          model={m}
          open={archiveOpen}
          onOpenChange={setArchiveOpen}
          onConfirm={() => setArchived.mutateAsync(true)}
        />
      )}
      {m && notebookUrl && (
        <NotebookDialog
          title={m.display_name}
          code={modelSnippet(m.name)}
          file="01-explore-a-drift-report.ipynb"
          url={notebookUrl}
          open={notebookOpen}
          onOpenChange={setNotebookOpen}
        />
      )}
      {m && (
        <RollbackDialog
          modelName={m.name}
          current={champion}
          target={previous}
          open={rollbackOpen}
          onOpenChange={setRollbackOpen}
        />
      )}
    </>
  );
}
