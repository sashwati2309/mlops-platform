/**
 * One function per endpoint in SPEC §7. Pages never call fetch directly —
 * they use the TanStack Query hooks in ./hooks.ts which wrap these.
 */
import { downloadFile, http, type QueryParams } from "./client";
import type * as T from "./types";

const enc = encodeURIComponent;

export const api = {
  // 7.1 auth & users
  login: (body: T.LoginRequest) =>
    http.post<T.LoginResponse>("/auth/login", body, { skipAuthRedirect: true }),
  me: () => http.get<T.User>("/auth/me"),
  /** Returns a fresh token; tokens issued before the change are revoked. */
  changePassword: (body: T.ChangePasswordRequest) =>
    http.post<T.LoginResponse>("/auth/password", body),
  listUsers: () => http.get<T.User[]>("/users"),
  createUser: (body: T.CreateUserRequest) => http.post<T.User>("/users", body),
  updateUser: (id: number, body: T.UpdateUserRequest) => http.patch<T.User>(`/users/${id}`, body),
  deleteUser: (id: number) => http.delete(`/users/${id}`),
  listApiKeys: () => http.get<T.ApiKey[]>("/api-keys"),
  createApiKey: (body: T.CreateApiKeyRequest) => http.post<T.ApiKeyCreated>("/api-keys", body),
  revokeApiKey: (id: number) => http.delete(`/api-keys/${id}`),
  listAlertChannels: () => http.get<T.AlertChannel[]>("/alert-channels"),
  createAlertChannel: (body: T.CreateAlertChannelRequest) =>
    http.post<T.AlertChannel>("/alert-channels", body),
  updateAlertChannel: (id: number, body: T.UpdateAlertChannelRequest) =>
    http.patch<T.AlertChannel>(`/alert-channels/${id}`, body),
  deleteAlertChannel: (id: number) => http.delete(`/alert-channels/${id}`),
  testAlertChannel: (id: number) => http.post<T.AlertTestResult>(`/alert-channels/${id}/test`),

  // 7.2 system
  systemInfo: () => http.get<T.SystemInfo>("/system/info"),
  listFeatures: () => http.get<T.Feature[]>("/system/features"),
  updateFeature: (key: T.FeatureKey, enabled: boolean) =>
    http.patch<T.Feature>(`/system/features/${key}`, { enabled }),
  systemHealth: () => http.get<T.SystemHealth>("/system/health"),
  notebookLink: () => http.get<T.NotebookLink>("/system/notebooks"),

  // 7.3 overview
  overview: () => http.get<T.Overview>("/overview"),
  live: (model?: string) => http.get<T.Live>("/live", { model }),

  // 7.4 models & versions
  listModels: () => http.get<T.ModelSummary[]>("/models"),
  listArchivedModels: () => http.get<T.ModelSummary[]>("/models", { archived: true }),
  archiveModel: (name: string) => http.post<T.ModelDetail>(`/models/${enc(name)}/archive`),
  restoreModel: (name: string) => http.post<T.ModelDetail>(`/models/${enc(name)}/restore`),
  createModel: (body: T.CreateModelRequest) => http.post<T.ModelDetail>("/models", body),
  getModel: (name: string) => http.get<T.ModelDetail>(`/models/${enc(name)}`),
  updateModel: (name: string, body: T.UpdateModelRequest) =>
    http.patch<T.ModelDetail>(`/models/${enc(name)}`, body),
  listVersions: (name: string) => http.get<T.ModelVersion[]>(`/models/${enc(name)}/versions`),
  getVersion: (name: string, version: number) =>
    http.get<T.ModelVersionDetail>(`/models/${enc(name)}/versions/${version}`),
  promote: (name: string, version: number, body: T.PromoteRequest) =>
    http.post<T.ModelVersion>(`/models/${enc(name)}/versions/${version}/promote`, body),
  rollback: (name: string, body: T.RollbackRequest) =>
    http.post<T.ModelVersion>(`/models/${enc(name)}/rollback`, body),
  compare: (name: string, versions: number[]) =>
    http.get<T.CompareResponse>(`/models/${enc(name)}/compare`, { versions: versions.join(",") }),

  getCard: (name: string, version: number) =>
    http.get<T.ModelCard>(`/models/${enc(name)}/versions/${version}/card`),
  downloadCard: (name: string, version: number) =>
    downloadFile(`/models/${enc(name)}/versions/${version}/card`, `${name}-v${version}-card.md`, {
      format: "md",
    }),
  updateCardText: (name: string, body: Partial<T.ModelCardTexts>) =>
    http.put<T.ModelCardText>(`/models/${enc(name)}/card`, body),
  /** Without a version: the model's newest 20 versions. */
  getLineage: (name: string, version?: number) =>
    http.get<T.LineageGraph>(`/models/${enc(name)}/lineage`, { version }),

  // shadow tests (X-09)
  listShadowTests: (
    name: string,
    params: { version?: number; status?: T.ShadowStatus; limit?: number; offset?: number } = {},
  ) => http.get<T.Paginated<T.ShadowTest>>(`/models/${enc(name)}/shadow-tests`, params),
  getShadowTest: (name: string, id: number) =>
    http.get<T.ShadowTest>(`/models/${enc(name)}/shadow-tests/${id}`),
  startShadowTest: (name: string, body: T.ShadowTestCreate) =>
    http.post<T.ShadowTest>(`/models/${enc(name)}/shadow-tests`, body),
  stopShadowTest: (name: string, id: number) =>
    http.post<T.ShadowTest>(`/models/${enc(name)}/shadow-tests/${id}/stop`),
  listShadowRows: (
    name: string,
    id: number,
    params: { disagreements?: boolean; limit?: number; offset?: number } = {},
  ) => http.get<T.Paginated<T.ShadowRow>>(`/models/${enc(name)}/shadow-tests/${id}/rows`, params),

  // 7.5 experiments & runs
  listExperiments: () => http.get<T.Experiment[]>("/experiments"),
  listRuns: (params: { model?: string; experiment_id?: string; limit?: number } = {}) =>
    http.get<T.Run[]>("/runs", params),
  getRun: (runId: string) => http.get<T.RunDetail>(`/runs/${enc(runId)}`),

  // 7.6 jobs
  listJobs: (filters: T.JobFilters = {}) =>
    http.get<T.Paginated<T.Job>>("/jobs", filters as QueryParams),
  createJob: (body: T.CreateJobRequest) => http.post<T.Job>("/jobs", body),
  getJob: (id: number) => http.get<T.Job>(`/jobs/${id}`),
  cancelJob: (id: number) => http.post<T.Job>(`/jobs/${id}/cancel`),

  createBatch: (input: { file: File; model_name: string; version?: number }) => {
    const form = new FormData();
    form.set("file", input.file);
    form.set("model_name", input.model_name);
    if (input.version) form.set("version", String(input.version));
    return http.post<T.Job>("/batch-predictions", form);
  },
  downloadBatch: (job: T.Job) => {
    const stem = (job.params as T.BatchPredictJobParams).filename.replace(/\.[^.]*$/, "");
    return downloadFile(`/batch-predictions/${job.id}/download`, `${stem}-predictions.csv`);
  },

  // 7.7 serving, predictions & feedback
  predict: (name: string, body: T.PredictRequest) =>
    http.post<T.PredictResponse>(`/models/${enc(name)}/predict`, body),
  explain: (name: string, body: T.ExplainRequest) =>
    http.post<T.Explanation>(`/models/${enc(name)}/explain`, body),
  listPredictions: (
    name: string,
    params: { limit?: number; offset?: number; labeled?: boolean } = {},
  ) => http.get<T.Paginated<T.Prediction>>(`/models/${enc(name)}/predictions`, params),
  sendFeedback: (predictionId: string, label: string) =>
    http.post<T.Prediction>(`/predictions/${enc(predictionId)}/feedback`, { label }),
  sendBatchFeedback: (name: string, body: T.BatchFeedbackRequest) =>
    http.post<{ updated: number }>(`/models/${enc(name)}/feedback`, body),
  traffic: (name: string, hours = 24, bucketMinutes = 60) =>
    http.get<T.ModelTrafficPoint[]>(`/models/${enc(name)}/traffic`, {
      hours,
      bucket_minutes: bucketMinutes,
    }),
  performance: (name: string, days = 14) =>
    http.get<T.PerformancePoint[]>(`/models/${enc(name)}/performance`, { days }),

  // 7.8 monitoring
  listDriftReports: (name: string, limit = 50) =>
    http.get<T.DriftReportSummary[]>(`/models/${enc(name)}/drift/reports`, { limit }),
  getDriftReport: (id: number) => http.get<T.DriftReport>(`/drift/reports/${id}`),
  runDriftCheck: (name: string, body: T.DriftCheckJobParams = {}) =>
    http.post<T.Job>(`/models/${enc(name)}/drift/check`, body),
  startDemoStory: (name: string, body: T.DemoStoryRequest = {}) =>
    http.post<T.DemoStory>(`/models/${enc(name)}/demo-story`, body),
  /** The latest demo story of a model, or null when none has run. */
  demoStory: (name: string) => http.get<T.DemoStory | null>(`/models/${enc(name)}/demo-story`),
  driftTimeline: (name: string, days = 30) =>
    http.get<T.DriftTimelinePoint[]>(`/models/${enc(name)}/drift/timeline`, { days }),
  accuracy: (name: string, days = 14) =>
    http.get<T.AccuracyStatus>(`/models/${enc(name)}/accuracy`, { days }),
  monitoringSummary: () => http.get<T.MonitoringSummaryRow[]>("/monitoring/summary"),

  // 7.9 datasets
  listDatasets: (model?: string) => http.get<T.Dataset[]>("/datasets", { model }),
  uploadDataset: (input: {
    file: File;
    name: string;
    model_name?: string;
    kind?: T.DatasetKind;
  }) => {
    const form = new FormData();
    form.set("file", input.file);
    form.set("name", input.name);
    if (input.model_name) form.set("model_name", input.model_name);
    if (input.kind) form.set("kind", input.kind);
    return http.post<T.Dataset>("/datasets", form);
  },
  getDataset: (id: number) => http.get<T.DatasetDetail>(`/datasets/${id}`),
  checkDataset: (id: number) => http.post<T.DataCheckReport>(`/datasets/${id}/checks`),
  /** Admin only; 409 `dataset_in_use` while it is a model's reference. */
  deleteDataset: (id: number) => http.delete(`/datasets/${id}`),
  setReference: (name: string, datasetId: number) =>
    http.post<T.ModelDetail>(`/models/${enc(name)}/reference`, { dataset_id: datasetId }),

  // 7.10 automation & activity
  getPolicy: (name: string) => http.get<T.Policy>(`/models/${enc(name)}/policy`),
  updatePolicy: (name: string, body: T.PolicyUpdate) =>
    http.put<T.Policy>(`/models/${enc(name)}/policy`, body),
  listEvents: (filters: T.EventFilters = {}) =>
    http.get<T.Paginated<T.Event>>("/events", filters as QueryParams),

  // AI connection, insights and assistant (X-07)
  aiStatus: () => http.get<T.AIStatus>("/ai/status"),
  getAISettings: () => http.get<T.AISettings>("/ai/settings"),
  updateAISettings: (body: T.AISettingsUpdate) => http.put<T.AISettings>("/ai/settings", body),
  deleteAISettings: () => http.delete("/ai/settings"),
  testAISettings: (body: T.AISettingsUpdate = {}) =>
    http.post<T.AITestResult>("/ai/settings/test", body),
  aiUsage: () => http.get<T.AIUsage>("/ai/usage"),
  insights: (target: T.InsightTarget) =>
    http.get<T.Insights>(
      target.kind === "overview"
        ? "/insights/overview"
        : target.kind === "model"
          ? `/insights/models/${enc(target.name)}`
          : `/insights/drift-reports/${target.id}`,
    ),
  listConversations: () => http.get<T.Conversation[]>("/assistant/conversations"),
  createConversation: (title?: string) =>
    http.post<T.Conversation>("/assistant/conversations", title ? { title } : {}),
  getConversation: (id: number) => http.get<T.ConversationDetail>(`/assistant/conversations/${id}`),
  renameConversation: (id: number, title: string) =>
    http.patch<T.Conversation>(`/assistant/conversations/${id}`, { title }),
  deleteConversation: (id: number) => http.delete(`/assistant/conversations/${id}`),
};
