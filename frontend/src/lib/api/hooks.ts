/**
 * TanStack Query hooks — one per resource/endpoint.
 * Conventions:
 *  - Query keys come from `qk` so invalidation stays consistent.
 *  - Lists that change often poll (jobs while running, health) — everything else relies on
 *    staleTime + invalidation after mutations.
 */
import {
  keepPreviousData,
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import { ApiError } from "./client";
import { api } from "./endpoints";
import type * as T from "./types";

export const qk = {
  me: ["auth", "me"] as const,
  systemInfo: ["system", "info"] as const,
  features: ["system", "features"] as const,
  systemHealth: ["system", "health"] as const,
  overview: ["overview"] as const,
  live: (model?: string) => ["live", model ?? null] as const,
  models: ["models"] as const,
  // Not under "models": a model could be called "archived".
  archivedModels: ["archived-models"] as const,
  model: (name: string) => ["models", name] as const,
  versions: (name: string) => ["models", name, "versions"] as const,
  version: (name: string, v: number) => ["models", name, "versions", v] as const,
  card: (name: string, v: number) => ["models", name, "versions", v, "card"] as const,
  lineage: (name: string, v?: number) => ["models", name, "lineage", v ?? "all"] as const,
  shadowTests: (name: string, params: object) => ["models", name, "shadow", params] as const,
  shadowRows: (name: string, id: number, params: object) =>
    ["models", name, "shadow", "rows", id, params] as const,
  compare: (name: string, vs: number[]) => ["models", name, "compare", vs.join(",")] as const,
  traffic: (name: string, hours: number, bucket: number) =>
    ["models", name, "traffic", hours, bucket] as const,
  performance: (name: string, days: number) => ["models", name, "performance", days] as const,
  predictions: (name: string, params: object) => ["models", name, "predictions", params] as const,
  driftReports: (name: string) => ["models", name, "drift", "reports"] as const,
  driftTimeline: (name: string, days: number) =>
    ["models", name, "drift", "timeline", days] as const,
  driftReport: (id: number) => ["drift", "reports", id] as const,
  accuracy: (name: string, days: number) => ["models", name, "accuracy", days] as const,
  monitoring: ["monitoring", "summary"] as const,
  policy: (name: string) => ["models", name, "policy"] as const,
  experiments: ["experiments"] as const,
  runs: (params: object) => ["runs", params] as const,
  run: (id: string) => ["runs", "detail", id] as const,
  jobs: (filters: object) => ["jobs", filters] as const,
  job: (id: number) => ["jobs", "detail", id] as const,
  datasets: (model?: string) => ["datasets", model ?? "all"] as const,
  dataset: (id: number) => ["datasets", "detail", id] as const,
  events: (filters: object) => ["events", filters] as const,
  users: ["users"] as const,
  apiKeys: ["api-keys"] as const,
  alertChannels: ["alert-channels"] as const,
  aiStatus: ["ai", "status"] as const,
  aiSettings: ["ai", "settings"] as const,
  aiUsage: ["ai", "usage"] as const,
  insights: (target: T.InsightTarget) => ["ai", "insights", target] as const,
  conversations: ["ai", "conversations"] as const,
  conversation: (id: number) => ["ai", "conversations", id] as const,
  notebookLink: ["system", "notebooks"] as const,
  demoStory: (name: string) => ["models", name, "demo-story"] as const,
};

const MINUTE = 60_000;

// --- system / auth ---------------------------------------------------------

export function useSystemInfo() {
  return useQuery({ queryKey: qk.systemInfo, queryFn: api.systemInfo, staleTime: 10 * MINUTE });
}

export function useFeatures() {
  return useQuery({ queryKey: qk.features, queryFn: api.listFeatures, staleTime: MINUTE });
}

/**
 * Whether an optional part is switched on. `undefined` while loading, and also when the list
 * can't be read: callers then show the part and let the API decide.
 */
export function useFeature(key: T.FeatureKey): boolean | undefined {
  const { data } = useFeatures();
  return data && (data.find((f) => f.key === key)?.enabled ?? false);
}

export function useUpdateFeature() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ key, enabled }: { key: T.FeatureKey; enabled: boolean }) =>
      api.updateFeature(key, enabled),
    onSuccess: (feature) =>
      qc.setQueryData<T.Feature[]>(qk.features, (list) =>
        list?.map((f) => (f.key === feature.key ? feature : f)),
      ),
    onSettled: () => void qc.invalidateQueries({ queryKey: qk.features }),
  });
}

/** The JupyterLab address, asked for only while the part is switched on. */
export function useNotebookLink() {
  const on = useFeature("notebooks") === true;
  const query = useQuery({
    queryKey: qk.notebookLink,
    queryFn: api.notebookLink,
    enabled: on,
    staleTime: 10 * MINUTE,
  });
  return on ? (query.data?.url ?? null) : null;
}

export function useSystemHealth(enabled = true) {
  return useQuery({
    queryKey: qk.systemHealth,
    queryFn: api.systemHealth,
    staleTime: 15_000,
    refetchInterval: 30_000,
    enabled,
  });
}

// --- overview --------------------------------------------------------------

export function useOverview() {
  return useQuery({
    queryKey: qk.overview,
    queryFn: api.overview,
    staleTime: 20_000,
    refetchInterval: 60_000,
  });
}

/** How often the Live page and the system map ask for a new snapshot (ADR 0007). */
export const LIVE_INTERVAL_MS = 2_000;

/** The live snapshot. Polling rests while the tab is hidden (TanStack Query's default). */
export function useLive(model: string | undefined, paused = false) {
  return useQuery({
    queryKey: qk.live(model),
    queryFn: () => api.live(model),
    staleTime: 0,
    refetchInterval: (query) => {
      const { error } = query.state;
      const refused = error instanceof ApiError && error.status >= 400 && error.status < 500;
      return paused || refused ? false : LIVE_INTERVAL_MS;
    },
    refetchOnWindowFocus: !paused,
    refetchOnReconnect: !paused,
  });
}

// --- models ----------------------------------------------------------------

export function useModels() {
  return useQuery({ queryKey: qk.models, queryFn: api.listModels, staleTime: 30_000 });
}

export function useArchivedModels(enabled: boolean) {
  return useQuery({
    queryKey: qk.archivedModels,
    queryFn: api.listArchivedModels,
    enabled,
    staleTime: 30_000,
  });
}

export function useModel(name: string | undefined) {
  return useQuery({
    queryKey: qk.model(name ?? ""),
    queryFn: () => api.getModel(name!),
    enabled: !!name,
    staleTime: 30_000,
  });
}

export function useVersions(name: string | undefined) {
  return useQuery({
    queryKey: qk.versions(name ?? ""),
    queryFn: () => api.listVersions(name!),
    enabled: !!name,
    staleTime: 30_000,
  });
}

export function useVersion(name: string | undefined, version: number | undefined) {
  return useQuery({
    queryKey: qk.version(name ?? "", version ?? 0),
    queryFn: () => api.getVersion(name!, version!),
    enabled: !!name && !!version,
    staleTime: 5 * MINUTE,
  });
}

export function useCompare(name: string | undefined, versions: number[]) {
  return useQuery({
    queryKey: qk.compare(name ?? "", versions),
    queryFn: () => api.compare(name!, versions),
    enabled: !!name && versions.length >= 2,
    staleTime: 5 * MINUTE,
    placeholderData: keepPreviousData,
  });
}

export function useModelCard(name: string, version: number) {
  return useQuery({
    queryKey: qk.card(name, version),
    queryFn: () => api.getCard(name, version),
    staleTime: MINUTE,
  });
}

/** The lineage graph of a model, or of one version; off when `enabled` is false. */
export function useLineage(name: string | undefined, version?: number, enabled = true) {
  return useQuery({
    queryKey: qk.lineage(name ?? "", version),
    queryFn: () => api.getLineage(name!, version),
    enabled: !!name && enabled,
    staleTime: MINUTE,
  });
}

export function useUpdateCardText(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Partial<T.ModelCardTexts>) => api.updateCardText(name, body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.versions(name) }); // the texts are on every card
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

// --- shadow tests (X-09) -----------------------------------------------------

/** Live numbers: polls every 5 s while a listed test runs. */
export function useShadowTests(
  name: string | undefined,
  params: { version?: number; limit?: number } = {},
  options: { enabled?: boolean } = {},
) {
  return useQuery({
    queryKey: qk.shadowTests(name ?? "", params),
    queryFn: () => api.listShadowTests(name!, params),
    enabled: !!name && options.enabled !== false,
    staleTime: 5_000,
    refetchInterval: (query) =>
      query.state.data?.items.some((t) => t.status === "running") ? 5_000 : false,
    refetchIntervalInBackground: false,
  });
}

export function useShadowRows(
  name: string,
  id: number | undefined,
  params: { disagreements?: boolean; limit?: number } = {},
  options: { live?: boolean } = {},
) {
  return useQuery({
    queryKey: qk.shadowRows(name, id ?? 0, params),
    queryFn: () => api.listShadowRows(name, id!, params),
    enabled: !!id,
    staleTime: 5_000,
    placeholderData: keepPreviousData,
    refetchInterval: options.live ? 5_000 : false,
  });
}

function invalidateShadow(qc: QueryClient, name: string) {
  void qc.invalidateQueries({ queryKey: ["models", name, "shadow"] });
  void qc.invalidateQueries({ queryKey: ["events"] });
}

export function useStartShadowTest(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.ShadowTestCreate) => api.startShadowTest(name, body),
    onSuccess: () => invalidateShadow(qc, name),
  });
}

export function useStopShadowTest(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => api.stopShadowTest(name, id),
    onSuccess: () => invalidateShadow(qc, name),
  });
}

export function useTraffic(name: string | undefined, hours = 24, bucketMinutes = 60) {
  return useQuery({
    queryKey: qk.traffic(name ?? "", hours, bucketMinutes),
    queryFn: () => api.traffic(name!, hours, bucketMinutes),
    enabled: !!name,
    staleTime: MINUTE,
  });
}

export function usePerformance(name: string | undefined, days = 14) {
  return useQuery({
    queryKey: qk.performance(name ?? "", days),
    queryFn: () => api.performance(name!, days),
    enabled: !!name,
    staleTime: MINUTE,
  });
}

export function usePredictions(
  name: string | undefined,
  params: { limit?: number; offset?: number; labeled?: boolean } = {},
  options: { refetchInterval?: number } = {},
) {
  return useQuery({
    queryKey: qk.predictions(name ?? "", params),
    queryFn: () => api.listPredictions(name!, params),
    enabled: !!name,
    staleTime: 10_000,
    placeholderData: keepPreviousData,
    refetchInterval: options.refetchInterval,
  });
}

function invalidateModel(qc: QueryClient, name: string) {
  void qc.invalidateQueries({ queryKey: qk.models });
  void qc.invalidateQueries({ queryKey: qk.archivedModels });
  void qc.invalidateQueries({ queryKey: qk.model(name) });
  void qc.invalidateQueries({ queryKey: qk.overview });
  void qc.invalidateQueries({ queryKey: ["events"] });
}

export function useCreateModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createModel,
    onSuccess: (model) => {
      invalidateModel(qc, model.name);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
}

export function usePromote(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ version, reason }: { version: number; reason?: string }) =>
      api.promote(name, version, { reason }),
    onSuccess: () => invalidateModel(qc, name),
  });
}

export function useSetArchived(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (archived: boolean) => (archived ? api.archiveModel(name) : api.restoreModel(name)),
    onSuccess: () => {
      invalidateModel(qc, name);
      void qc.invalidateQueries({ queryKey: ["monitoring"] });
    },
  });
}

export function useRollback(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.RollbackRequest) => api.rollback(name, body),
    onSuccess: () => invalidateModel(qc, name),
  });
}

// --- predictions / feedback ------------------------------------------------

export function usePredict(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.PredictRequest) => api.predict(name, body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["models", name, "predictions"] });
    },
  });
}

/** A query, not a mutation: it changes nothing, and the same row always has the same answer. */
export function useExplanation(name: string, body: T.ExplainRequest) {
  return useQuery({
    queryKey: ["models", name, "explain", body],
    queryFn: () => api.explain(name, body),
    staleTime: Infinity,
  });
}

export function useFeedback(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, label }: { id: string; label: string }) => api.sendFeedback(id, label),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["models", name, "predictions"] });
      void qc.invalidateQueries({ queryKey: ["models", name, "performance"] });
    },
  });
}

// --- monitoring ------------------------------------------------------------

export function useDriftReports(name: string | undefined, limit = 50) {
  return useQuery({
    queryKey: qk.driftReports(name ?? ""),
    queryFn: () => api.listDriftReports(name!, limit),
    enabled: !!name,
    staleTime: MINUTE,
  });
}

export function useDriftReport(id: number | undefined) {
  return useQuery({
    queryKey: qk.driftReport(id ?? 0),
    queryFn: () => api.getDriftReport(id!),
    enabled: !!id,
    staleTime: 10 * MINUTE,
  });
}

export function useDriftTimeline(name: string | undefined, days = 30) {
  return useQuery({
    queryKey: qk.driftTimeline(name ?? "", days),
    queryFn: () => api.driftTimeline(name!, days),
    enabled: !!name,
    staleTime: MINUTE,
  });
}

export function useMonitoringSummary() {
  return useQuery({ queryKey: qk.monitoring, queryFn: api.monitoringSummary, staleTime: 30_000 });
}

export function useRunDriftCheck(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.DriftCheckJobParams = {}) => api.runDriftCheck(name, body),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

/**
 * Live accuracy state and checks (part `accuracy_alerts`). Pass `enabled: false` while the part
 * is off, so a switched-off workspace makes no request that is bound to fail.
 */
export function useAccuracy(name: string | undefined, days = 14, enabled = true) {
  return useQuery({
    queryKey: qk.accuracy(name ?? "", days),
    queryFn: () => api.accuracy(name!, days),
    enabled: !!name && enabled,
    staleTime: MINUTE,
  });
}

/** Queue an accuracy check of the champion now. */
export function useRunAccuracyCheck(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.createJob({ type: "accuracy_check", model_name: name, params: {} }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

/** The latest demo story of a model (null when none ran), polled while it runs. */
export function useDemoStory(name: string, enabled = true) {
  return useQuery({
    queryKey: qk.demoStory(name),
    queryFn: () => api.demoStory(name),
    enabled: enabled && !!name,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 2_000 : false),
  });
}

export function useStartDemoStory(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.DemoStoryRequest = {}) => api.startDemoStory(name, body),
    onSuccess: (story) => {
      qc.setQueryData(qk.demoStory(name), story);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

// --- policy ----------------------------------------------------------------

export function usePolicy(name: string | undefined) {
  return useQuery({
    queryKey: qk.policy(name ?? ""),
    queryFn: () => api.getPolicy(name!),
    enabled: !!name,
    staleTime: MINUTE,
  });
}

/**
 * Policies of several models (fleet views derive the drift-check schedule and autopilot state
 * from them). `data` is undefined until every policy has loaded.
 */
export function usePolicies(names: string[]) {
  return useQueries({
    queries: names.map((name) => ({
      queryKey: qk.policy(name),
      queryFn: () => api.getPolicy(name),
      staleTime: MINUTE,
    })),
    combine: (results) => ({
      data: results.every((r) => r.isSuccess) ? results.map((r) => r.data!) : undefined,
      isError: results.some((r) => r.isError),
    }),
  });
}

export function useUpdatePolicy(name: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.PolicyUpdate) => api.updatePolicy(name, body),
    onSuccess: (policy) => {
      qc.setQueryData(qk.policy(name), policy);
      void qc.invalidateQueries({ queryKey: qk.model(name) });
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

// --- experiments -----------------------------------------------------------

export function useExperiments() {
  return useQuery({ queryKey: qk.experiments, queryFn: api.listExperiments, staleTime: MINUTE });
}

export function useRuns(params: { model?: string; experiment_id?: string; limit?: number } = {}) {
  return useQuery({
    queryKey: qk.runs(params),
    queryFn: () => api.listRuns(params),
    staleTime: MINUTE,
    placeholderData: keepPreviousData,
  });
}

export function useRun(runId: string | undefined) {
  return useQuery({
    queryKey: qk.run(runId ?? ""),
    queryFn: () => api.getRun(runId!),
    enabled: !!runId,
    staleTime: 5 * MINUTE,
  });
}

// --- jobs ------------------------------------------------------------------

const ACTIVE: T.JobStatus[] = ["queued", "running"];
export const isJobActive = (job: Pick<T.Job, "status">) => ACTIVE.includes(job.status);

export function useJobs(filters: T.JobFilters = {}) {
  return useQuery({
    queryKey: qk.jobs(filters),
    queryFn: () => api.listJobs(filters),
    staleTime: 5_000,
    placeholderData: keepPreviousData,
    // Poll quickly while anything is in flight, slowly otherwise.
    refetchInterval: (query) => (query.state.data?.items.some(isJobActive) ? 2_000 : 30_000),
  });
}

export function useJob(id: number | undefined) {
  return useQuery({
    queryKey: qk.job(id ?? 0),
    queryFn: () => api.getJob(id!),
    enabled: !!id,
    refetchInterval: (query) => (query.state.data && isJobActive(query.state.data) ? 1_500 : false),
  });
}

export function useCreateJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createJob,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      void qc.invalidateQueries({ queryKey: qk.overview });
    },
  });
}

export function useCreateBatch() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createBatch,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.cancelJob,
    onSuccess: (job) => {
      qc.setQueryData(qk.job(job.id), job);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
}

/** When a job finishes, refresh everything it may have changed (versions, reports, traffic). */
export function invalidateAfterJob(qc: QueryClient, job: T.Job) {
  void qc.invalidateQueries({ queryKey: ["models", job.model_name] });
  void qc.invalidateQueries({ queryKey: qk.models });
  void qc.invalidateQueries({ queryKey: qk.overview });
  void qc.invalidateQueries({ queryKey: qk.monitoring });
  void qc.invalidateQueries({ queryKey: ["events"] });
  void qc.invalidateQueries({ queryKey: ["runs"] });
  void qc.invalidateQueries({ queryKey: qk.experiments });
}

// --- datasets --------------------------------------------------------------

export function useDatasets(model?: string) {
  return useQuery({
    queryKey: qk.datasets(model),
    queryFn: () => api.listDatasets(model),
    staleTime: MINUTE,
  });
}

export function useDataset(id: number | undefined) {
  return useQuery({
    queryKey: qk.dataset(id ?? 0),
    queryFn: () => api.getDataset(id!),
    enabled: !!id,
    staleTime: 5 * MINUTE,
  });
}

export function useCheckDataset(id: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.checkDataset(id),
    onSuccess: (checks) => {
      qc.setQueryData<T.DatasetDetail>(qk.dataset(id), (d) => (d ? { ...d, checks } : d));
    },
  });
}

export function useUploadDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.uploadDataset,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["datasets"] });
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

export function useDeleteDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => api.deleteDataset(id),
    onSuccess: (_void, id) => {
      qc.removeQueries({ queryKey: qk.dataset(id) });
      void qc.invalidateQueries({ queryKey: ["datasets"] });
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

export function useSetReference() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ model, datasetId }: { model: string; datasetId: number }) =>
      api.setReference(model, datasetId),
    onSuccess: (model) => {
      invalidateModel(qc, model.name);
      void qc.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
}

// --- activity --------------------------------------------------------------

export function useEvents(filters: T.EventFilters = {}) {
  return useQuery({
    queryKey: qk.events(filters),
    queryFn: () => api.listEvents(filters),
    staleTime: 15_000,
    placeholderData: keepPreviousData,
  });
}

// --- users & api keys ------------------------------------------------------

export function useUsers(enabled = true) {
  return useQuery({ queryKey: qk.users, queryFn: api.listUsers, enabled, staleTime: MINUTE });
}

export function useCreateUser() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createUser,
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.users }),
  });
}

export function useUpdateUser() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, ...body }: T.UpdateUserRequest & { id: number }) => api.updateUser(id, body),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.users }),
  });
}

/** `enabled: false` for viewers, who can't list keys (the API would answer 403). */
export function useApiKeys(enabled = true) {
  return useQuery({ queryKey: qk.apiKeys, queryFn: api.listApiKeys, staleTime: MINUTE, enabled });
}

export function useCreateApiKey() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.createApiKey,
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.apiKeys }),
  });
}

export function useRevokeApiKey() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.revokeApiKey,
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.apiKeys }),
  });
}

// --- alert channels ----------------------------------------------------------

export function useAlertChannels(enabled = true) {
  return useQuery({
    queryKey: qk.alertChannels,
    queryFn: api.listAlertChannels,
    staleTime: MINUTE,
    enabled,
  });
}

/** Every change to a channel, tests included (they update its last result), refreshes the list. */
function useAlertChannelMutation<V, R>(mutationFn: (variables: V) => Promise<R>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn,
    onSettled: () => void qc.invalidateQueries({ queryKey: qk.alertChannels }),
  });
}

export function useCreateAlertChannel() {
  return useAlertChannelMutation(api.createAlertChannel);
}

export function useUpdateAlertChannel() {
  return useAlertChannelMutation(
    ({ id, body }: { id: number; body: T.UpdateAlertChannelRequest }) =>
      api.updateAlertChannel(id, body),
  );
}

export function useDeleteAlertChannel() {
  return useAlertChannelMutation(api.deleteAlertChannel);
}

export function useTestAlertChannel() {
  return useAlertChannelMutation(api.testAlertChannel);
}

// --- AI connection, insights and assistant ---------------------------------

/** Whether an AI service is connected; every signed-in user may ask. */
export function useAIStatus(enabled = true) {
  return useQuery({ queryKey: qk.aiStatus, queryFn: api.aiStatus, staleTime: MINUTE, enabled });
}

export function useAISettings() {
  return useQuery({ queryKey: qk.aiSettings, queryFn: api.getAISettings, staleTime: MINUTE });
}

function invalidateAI(qc: QueryClient) {
  void qc.invalidateQueries({ queryKey: ["ai"] });
  void qc.invalidateQueries({ queryKey: ["events"] });
}

export function useUpdateAISettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.updateAISettings,
    onSuccess: (settings) => {
      qc.setQueryData(qk.aiSettings, settings);
      invalidateAI(qc);
    },
  });
}

export function useDeleteAISettings() {
  const qc = useQueryClient();
  return useMutation({ mutationFn: api.deleteAISettings, onSuccess: () => invalidateAI(qc) });
}

export function useTestAISettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: T.AISettingsUpdate) => api.testAISettings(body),
    onSettled: () => void qc.invalidateQueries({ queryKey: qk.aiUsage }),
  });
}

export function useAIUsage() {
  return useQuery({ queryKey: qk.aiUsage, queryFn: api.aiUsage, staleTime: 30_000 });
}

/** Notes next to a chart; only asked for while the `ai_insights` switch is on. */
export function useInsights(target: T.InsightTarget, enabled = true) {
  return useQuery({
    queryKey: qk.insights(target),
    queryFn: () => api.insights(target),
    staleTime: 5 * MINUTE,
    enabled,
    retry: false,
  });
}

export function useConversations(enabled = true) {
  return useQuery({
    queryKey: qk.conversations,
    queryFn: api.listConversations,
    staleTime: 30_000,
    enabled,
  });
}

export function useConversation(id: number | null) {
  return useQuery({
    queryKey: qk.conversation(id ?? 0),
    queryFn: () => api.getConversation(id!),
    enabled: id !== null,
    staleTime: Infinity,
  });
}

export function useCreateConversation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (title?: string) => api.createConversation(title),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.conversations }),
  });
}

export function useRenameConversation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, title }: { id: number; title: string }) => api.renameConversation(id, title),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.conversations }),
  });
}

export function useDeleteConversation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteConversation,
    onSuccess: (_, id) => {
      qc.removeQueries({ queryKey: qk.conversation(id) });
      void qc.invalidateQueries({ queryKey: qk.conversations });
    },
  });
}
