/**
 * Contract tests: drive every SPEC §7 endpoint through the typed client against the MSW handlers.
 * This keeps the mock layer, the client and the types in lock-step.
 */
import { describe, expect, it } from "vitest";
import { ApiError, request, tokenStore } from "@/lib/api/client";
import { api } from "@/lib/api/endpoints";
import { getDb } from "./db";
import { MOCK_ERRORS, mockErrorResponse } from "./errors";

const asAdmin = () => tokenStore.set("mock.1.test");
const asEditor = () => tokenStore.set("mock.2.test");
const asViewer = () => tokenStore.set("mock.3.test");

describe("auth & users (§7.1)", () => {
  it("logs in, returns the current user and enforces roles", async () => {
    const res = await api.login({ email: "ADMIN@driftwise.dev", password: "driftwise" });
    expect(res.token_type).toBe("bearer");
    tokenStore.set(res.access_token);
    expect((await api.me()).role).toBe("admin");
    expect(await api.listUsers()).toHaveLength(4);
    asViewer();
    await expect(api.listUsers()).rejects.toMatchObject({ status: 403, code: "forbidden" });
  });

  it("rejects inactive users", async () => {
    await expect(
      api.login({ email: "riley.kim@driftwise.dev", password: "driftwise" }),
    ).rejects.toMatchObject({ status: 403 });
  });

  it("creates, updates and deletes users with guards", async () => {
    asAdmin();
    const u = await api.createUser({
      email: "new@driftwise.dev",
      name: "New Person",
      password: "longpassword",
      role: "viewer",
    });
    expect(u.role).toBe("viewer");
    await expect(
      api.createUser({
        email: "new@driftwise.dev",
        name: "Dup",
        password: "longpassword",
        role: "viewer",
      }),
    ).rejects.toMatchObject({ status: 409 });
    await expect(
      api.createUser({ email: "x@y.z", name: "Short", password: "short", role: "viewer" }),
    ).rejects.toMatchObject({ status: 422 });
    expect((await api.updateUser(u.id, { role: "editor" })).role).toBe("editor");
    await expect(api.updateUser(1, { role: "viewer" })).rejects.toMatchObject({ status: 409 });
    await expect(api.deleteUser(1)).rejects.toMatchObject({ status: 409 });
    await api.deleteUser(u.id);
    await expect(api.updateUser(u.id, { name: "gone" })).rejects.toMatchObject({ status: 404 });
  });

  it("creates API keys once and revokes them", async () => {
    asEditor();
    const before = await api.listApiKeys();
    expect(before.every((k) => k.user_email === "editor@driftwise.dev")).toBe(true);
    const created = await api.createApiKey({ name: "ci" });
    expect(created.key).toMatch(/^dw_/);
    expect(created.prefix).toBe(created.key.slice(0, 8));
    const listed = await api.listApiKeys();
    expect(listed.find((k) => k.id === created.id)).not.toHaveProperty("key");
    await api.revokeApiKey(created.id);
    expect((await api.listApiKeys()).find((k) => k.id === created.id)!.revoked_at).not.toBeNull();
    await expect(api.createApiKey({ name: "  " })).rejects.toMatchObject({ status: 422 });
  });

  it("limits a key to its access level and expiry, like the API", async () => {
    asEditor();
    const call = async (key: string, method: string, path: string) => {
      const res = await fetch(`/api/v1${path}`, { method, headers: { "X-API-Key": key } });
      return res.ok ? "ok" : ((await res.json()) as { error: { code: string } }).error.code;
    };
    const read = await api.createApiKey({ name: "r", access: "read", expires_in_days: 7 });
    expect(read).toMatchObject({ access: "read" });
    expect(await call(read.key, "GET", "/models")).toBe("ok");
    expect(await call(read.key, "POST", "/models/iris-classifier/predict")).toBe(
      "insufficient_scope",
    );
    const predict = await api.createApiKey({ name: "p", access: "predict" });
    expect(predict.expires_at).toBeNull();
    expect(await call(predict.key, "POST", "/models/iris-classifier/predict")).not.toBe(
      "insufficient_scope",
    );
    expect(await call(predict.key, "POST", "/models/iris-classifier/rollback")).toBe(
      "insufficient_scope",
    );
    getDb().apiKeys.find((k) => k.id === read.id)!.expires_at = new Date(0).toISOString();
    expect(await call(read.key, "GET", "/models")).toBe("api_key_expired");
  });

  it("accepts X-API-Key for machine access", async () => {
    tokenStore.clear();
    const key = getDb().apiKeys[0]!.key;
    const res = await fetch("/api/v1/models/iris-classifier/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": key },
      body: JSON.stringify({
        instances: [{ sepal_length: 5.1, sepal_width: 3.5, petal_length: 1.4, petal_width: 0.2 }],
      }),
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { predictions: { prediction: string }[] };
    expect(body.predictions[0]!.prediction).toBe("setosa");
  });
});

describe("passwords and session-only routes (W4 contract §1–2)", () => {
  it("changes the own password, returns a fresh token and revokes older ones", async () => {
    asEditor();
    await expect(
      api.changePassword({ current_password: "wrong", new_password: "new-password-1" }),
    ).rejects.toMatchObject({ status: 400, code: "invalid_password" });
    await expect(
      api.changePassword({ current_password: "driftwise", new_password: "short" }),
    ).rejects.toMatchObject({ status: 422 });
    await expect(
      api.changePassword({ current_password: "driftwise", new_password: "driftwise" }),
    ).rejects.toMatchObject({ status: 422 });
    const res = await api.changePassword({
      current_password: "driftwise",
      new_password: "new-password-1",
    });
    expect(res.user.email).toBe("editor@driftwise.dev");
    // The old token is revoked; the fresh one works.
    await expect(api.me()).rejects.toMatchObject({ status: 401, code: "token_revoked" });
    tokenStore.set(res.access_token);
    expect((await api.me()).email).toBe("editor@driftwise.dev");
    await expect(
      api.login({ email: "editor@driftwise.dev", password: "driftwise" }),
    ).rejects.toMatchObject({ code: "invalid_credentials" });
    const login = await api.login({ email: "editor@driftwise.dev", password: "new-password-1" });
    tokenStore.set(login.access_token);
    expect((await api.me()).role).toBe("editor");
  });

  it("revokes a user's sessions when an admin resets their password", async () => {
    const viewer = await api.login({ email: "viewer@driftwise.dev", password: "driftwise" });
    asAdmin();
    await api.updateUser(3, { password: "reset-by-admin" });
    tokenStore.set(viewer.access_token);
    await expect(api.me()).rejects.toMatchObject({ code: "token_revoked" });
    const again = await api.login({ email: "viewer@driftwise.dev", password: "reset-by-admin" });
    tokenStore.set(again.access_token);
    expect((await api.me()).role).toBe("viewer");
  });

  it("refuses API keys on key, user and password routes with session_required", async () => {
    tokenStore.clear();
    const key = getDb().apiKeys.find((k) => !k.revoked_at && k.userId === 1)!.key;
    for (const [method, path] of [
      ["GET", "/api/v1/api-keys"],
      ["POST", "/api/v1/api-keys"],
      ["GET", "/api/v1/users"],
      ["POST", "/api/v1/auth/password"],
    ] as const) {
      const res = await fetch(path, { method, headers: { "X-API-Key": key } });
      expect(res.status, `${method} ${path}`).toBe(403);
      expect(((await res.json()) as { error: { code: string } }).error.code).toBe(
        "session_required",
      );
    }
    const ok = await fetch("/api/v1/models", { headers: { "X-API-Key": key } });
    expect(ok.status).toBe(200);
  });
});

describe("system & overview (§7.2–7.3)", () => {
  it("serves public info, health, liveness and metrics", async () => {
    expect((await api.systemInfo()).max_upload_mb).toBe(50);
    expect((await api.systemInfo()).demo_mode).toBe(true);
    asViewer();
    const health = await api.systemHealth();
    expect(health.components.database.status).toBe("up");
    expect(await request("/healthz", { prefix: "" })).toEqual({ status: "ok" });
    expect(await request<string>("/metrics", { prefix: "" })).toContain(
      "driftwise_predictions_total",
    );
  });

  it("aggregates the overview", async () => {
    asViewer();
    const o = await api.overview();
    expect(o.kpis.models).toBe(3);
    expect(o.traffic).toHaveLength(48);
    expect(o.recent_events.length).toBeGreaterThan(0);
  });

  it("answers what happens right now, for the fleet and for one model", async () => {
    asViewer();
    const fleet = await api.live();
    expect(fleet.traffic.series).toHaveLength(60);
    expect(fleet.traffic.per_second).toBeGreaterThan(0);
    expect(fleet.predictions).toHaveLength(12);
    expect(fleet.predictions[0]).not.toHaveProperty("features");
    expect(fleet.labels.share).toBeGreaterThan(0.5);
    expect(fleet.jobs[0]).toMatchObject({ type: "train", status: "running" });
    const one = await api.live("iris-classifier");
    expect(one.traffic.count).toBeLessThan(fleet.traffic.count);
    expect(new Set(one.predictions.map((p) => p.model_name))).toEqual(new Set(["iris-classifier"]));
    await expect(api.live("nope")).rejects.toMatchObject({ status: 404 });
  });
});

describe("models & versions (§7.4)", () => {
  it("lists, details, versions, compare", async () => {
    asViewer();
    const models = await api.listModels();
    expect(models.map((m) => m.name)).toContain("iris-classifier");
    const detail = await api.getModel("iris-classifier");
    expect(detail.schema.features).toHaveLength(4);
    expect(detail.policy.model_name).toBe("iris-classifier");
    const versions = await api.listVersions("iris-classifier");
    expect(versions[0]!.version).toBeGreaterThan(versions.at(-1)!.version);
    const v = await api.getVersion("iris-classifier", 4);
    expect(v.confusion_matrix).toHaveLength(3);
    const cmp = await api.compare("iris-classifier", [3, 4]);
    expect(cmp.versions.map((x) => x.version)).toEqual([3, 4]);
    await expect(api.compare("iris-classifier", [3])).rejects.toMatchObject({ status: 422 });
    await expect(api.getVersion("iris-classifier", 99)).rejects.toMatchObject({ status: 404 });
  });

  it("creates and patches models", async () => {
    asEditor();
    const m = await api.createModel({
      name: "churn-model",
      display_name: "Churn",
      dataset: "wine",
      train_now: true,
    });
    expect(m.initial_job_id).toBeTypeOf("number");
    await expect(
      api.createModel({ name: "churn-model", display_name: "Churn", dataset: "wine" }),
    ).rejects.toMatchObject({ status: 409 });
    await expect(
      api.createModel({ name: "Bad Name", display_name: "x", dataset: "wine" }),
    ).rejects.toMatchObject({ status: 422 });
    await expect(
      api.createModel({ name: "ok-name", display_name: "x", dataset: "mnist" }),
    ).rejects.toMatchObject({ status: 422 });
    expect(
      (await api.updateModel("churn-model", { display_name: "Churn v2", description: "d" }))
        .display_name,
    ).toBe("Churn v2");
    await expect(api.predict("churn-model", { instances: [{}] })).rejects.toMatchObject({
      status: 409,
      code: "no_champion",
    });
  });

  it("promotes and rolls back", async () => {
    asEditor();
    await expect(api.promote("iris-classifier", 5, {})).rejects.toMatchObject({
      code: "reason_required",
    });
    const p = await api.promote("iris-classifier", 5, { reason: "override" });
    expect(p.aliases).toContain("champion");
    const r = await api.rollback("iris-classifier", {});
    expect(r.version).toBe(4);
    asViewer();
    await expect(api.promote("iris-classifier", 5, { reason: "x" })).rejects.toBeInstanceOf(
      ApiError,
    );
  });
});

describe("experiments & runs (§7.5)", () => {
  it("lists experiments and runs with history", async () => {
    asViewer();
    const exps = await api.listExperiments();
    expect(exps).toHaveLength(3);
    const runs = await api.listRuns({ model: "iris-classifier", limit: 50 });
    expect(runs.length).toBeGreaterThan(5);
    const detail = await api.getRun(runs[0]!.run_id);
    expect(detail.artifacts).toContain("model/MLmodel");
    expect(Object.keys(detail.metric_history).length).toBeGreaterThan(0);
    await expect(api.getRun("nope")).rejects.toMatchObject({ status: 404 });
  });
});

describe("jobs (§7.6)", () => {
  it("filters, creates and cancels jobs", async () => {
    asViewer();
    const page = await api.listJobs({ type: "drift_check", limit: 5 });
    expect(page.items).toHaveLength(5);
    expect(page.total).toBeGreaterThan(5);
    const running = await api.listJobs({ status: "running" });
    expect(running.items[0]!.type).toBe("train");
    asEditor();
    const job = await api.createJob({
      type: "simulate_traffic",
      model_name: "wine-cultivar-classifier",
      params: { n: 50, drift: 0.5, label_fraction: 0.5 },
    });
    expect(job.status).toBe("queued");
    const cancelled = await api.cancelJob(job.id);
    expect(cancelled.status).toBe("cancelled");
    await expect(api.cancelJob(job.id)).rejects.toMatchObject({ status: 409 });
    await expect(
      api.createJob({
        type: "simulate_traffic",
        model_name: "wine-cultivar-classifier",
        params: { n: 5, drift: 3, label_fraction: 0 },
      }),
    ).rejects.toMatchObject({ status: 422 });
    expect((await api.getJob(1)).logs).toBeTruthy();
    await expect(api.getJob(999999)).rejects.toMatchObject({ status: 404 });
  });

  it("runs jobs to completion in wall-clock time with side effects", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    const before = m.versions.length;
    const job = db.enqueue({
      type: "train",
      model: m,
      params: { algorithm: "gradient_boosting" },
      createdBy: "t",
      trigger: "manual",
    });
    // Finish the running seeded job and ours by advancing the clock.
    const t0 = Date.now();
    db.tick(t0 + 10 * 60_000);
    db.tick(t0 + 10 * 60_000 + 2_000);
    db.tick(t0 + 30 * 60_000);
    expect(job.status).toBe("succeeded");
    expect(m.versions.length).toBe(before + 1);
    expect(job.result?.decision).toBeDefined();
    const drift = db.enqueue({
      type: "retrain_pipeline",
      model: m,
      params: { force: true },
      createdBy: "t",
      trigger: "manual",
    });
    db.tick(t0 + 40 * 60_000);
    db.tick(t0 + 60 * 60_000);
    expect(drift.status).toBe("succeeded");
    expect(drift.result?.report_id).toBeDefined();
    const sim = db.enqueue({
      type: "simulate_traffic",
      model: m,
      params: { n: 40, drift: 0.6, drift_features: ["petal_length"], label_fraction: 1 },
      createdBy: "t",
      trigger: "manual",
    });
    db.tick(t0 + 70 * 60_000);
    db.tick(t0 + 90 * 60_000);
    expect(sim.status).toBe("succeeded");
    expect(m.live.length).toBe(40);
  });
});

describe("lineage, data checks and tuning (X-08)", () => {
  const finishAll = (db: ReturnType<typeof getDb>) => {
    const t0 = Date.now();
    for (let i = 1; i <= 12; i++) db.tick(t0 + i * 10 * 60_000);
  };

  it("traces a version from its data to its drift reports", async () => {
    asViewer();
    const m = getDb().model("iris-classifier")!;
    const champion = m.versions.find((v) => v.aliases.includes("champion"))!;
    const graph = await api.getLineage("iris-classifier", champion.version);
    expect(graph.version).toBe(champion.version);
    const kinds = new Set(graph.nodes.map((n) => n.kind));
    for (const kind of ["dataset", "run", "version", "predictions"]) expect(kinds).toContain(kind);
    const ids = new Set(graph.nodes.map((n) => n.id));
    for (const e of graph.edges) {
      expect(ids).toContain(e.source);
      expect(ids).toContain(e.target);
    }
    expect(graph.nodes.find((n) => n.kind === "version")!.link).toBe(
      `/models/iris-classifier/versions/${champion.version}`,
    );
    const whole = await api.getLineage("iris-classifier");
    expect(whole.version).toBeNull();
    expect(whole.nodes.filter((n) => n.kind === "version")).toHaveLength(m.versions.length);
    // The drift retrain of the story is joined to the report that started it.
    expect(whole.edges.some((e) => e.kind === "triggered")).toBe(true);
    await expect(api.getLineage("iris-classifier", 999)).rejects.toMatchObject({ status: 404 });
  });

  it("checks training data, warns by default and blocks when the policy says so", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    const historic = db.jobs.find((j) => j.model_name === m.name && j.type === "retrain_pipeline");
    expect(historic?.data_checks?.status).toBe("warning"); // drifted production rows
    expect(historic?.data_checks?.checks.find((c) => c.key === "ranges")?.passed).toBe(false);

    asEditor();
    await api.updatePolicy(m.name, { ...m.policy, data_check_policy: "block" });
    m.injected = { features: { petal_length: 1, petal_width: 1 }, at: Date.now() };
    const job = await api.createJob({ type: "train", model_name: m.name, params: {} });
    finishAll(db);
    const done = await api.getJob(job.id);
    expect(done.status).toBe("failed");
    expect(done.error).toMatch(/^Data checks failed and the policy blocks training/);
    expect(done.data_checks?.status).toBe("failed");
    await expect(
      api.updatePolicy(m.name, { ...m.policy, data_check_policy: "maybe" as "warn" }),
    ).rejects.toMatchObject({ status: 422 });
  });

  it("checks a dataset from its page", async () => {
    asEditor();
    const datasets = await api.listDatasets("iris-classifier");
    const upload = datasets.find((d) => d.kind !== "reference")!;
    const report = await api.checkDataset(upload.id);
    expect(report.source).toBe("dataset");
    expect(report.checks.map((c) => c.key)).toEqual([
      "missing_values",
      "types",
      "ranges",
      "new_categories",
    ]);
    expect((await api.getDataset(upload.id)).checks).toEqual(report);
    asViewer();
    await expect(api.checkDataset(upload.id)).rejects.toMatchObject({ status: 403 });
  });

  it("tunes: a leaderboard while it runs, the winner trained and gated", async () => {
    const db = getDb();
    asEditor();
    await expect(
      api.createJob({
        type: "tune",
        model_name: "wine-cultivar-classifier",
        params: { max_trials: 0 },
      }),
    ).rejects.toMatchObject({ status: 422, code: "invalid_params" });
    const job = await api.createJob({
      type: "tune",
      model_name: "wine-cultivar-classifier",
      params: { algorithms: ["random_forest", "logistic_regression"], max_trials: 3 },
    });
    finishAll(db);
    const done = await api.getJob(job.id);
    expect(done.status).toBe("succeeded");
    const tuning = done.result!.tuning!;
    expect(tuning.trials).toHaveLength(6);
    expect(tuning.trials.slice(0, 2).map((t) => t.hyperparams)).toEqual([{}, {}]);
    const best = tuning.trials.find((t) => t.index === tuning.best_index)!;
    expect(best.rank).toBe(1);
    expect(done.result!.version).toBeDefined();
    expect(done.result!.decision).toBeDefined();

    asAdmin();
    await api.updateFeature("tuning", false);
    asEditor();
    await expect(
      api.createJob({ type: "tune", model_name: "wine-cultivar-classifier", params: {} }),
    ).rejects.toMatchObject({ status: 403, code: "feature_disabled" });
    asAdmin();
    await api.updateFeature("tuning", true);
  });
});

describe("serving & feedback (§7.7)", () => {
  it("predicts deterministically and validates the schema", async () => {
    asEditor();
    const res = await api.predict("iris-classifier", {
      instances: [{ sepal_length: 7.2, sepal_width: 3.0, petal_length: 6.1, petal_width: 2.2 }],
    });
    expect(res.predictions[0]!.prediction).toBe("virginica");
    expect(
      Object.values(res.predictions[0]!.probabilities!).reduce((a, b) => a + b, 0),
    ).toBeCloseTo(1, 2);
    await expect(
      api.predict("iris-classifier", { instances: [{ sepal_length: 1 }] }),
    ).rejects.toMatchObject({ status: 422, code: "schema_error" });
    await expect(api.predict("iris-classifier", { instances: [] })).rejects.toMatchObject({
      status: 422,
    });
    const list = await api.listPredictions("iris-classifier", { limit: 5 });
    expect(list.items[0]!.id).toBe(res.predictions[0]!.id);
    const fb = await api.sendFeedback(res.predictions[0]!.id, "virginica");
    expect(fb.correct).toBe(true);
    await expect(api.sendFeedback(res.predictions[0]!.id, "rose")).rejects.toMatchObject({
      status: 422,
    });
    const gen = list.items[1]!;
    expect((await api.sendFeedback(gen.id, "0")).label).toBe("setosa");
    expect(
      (
        await api.sendBatchFeedback("iris-classifier", {
          items: [
            { prediction_id: gen.id, label: "versicolor" },
            { prediction_id: "bad", label: "x" },
          ],
        })
      ).updated,
    ).toBe(1);
    await expect(api.sendFeedback("not-a-real-id", "setosa")).rejects.toMatchObject({
      status: 404,
    });
  });

  it("serves traffic and performance series", async () => {
    asViewer();
    const t = await api.traffic("breast-cancer-screening", 24, 120);
    expect(t.length).toBeGreaterThanOrEqual(12);
    expect(Object.keys(t[0]!.class_counts)).toEqual(["malignant", "benign"]);
    const p = await api.performance("breast-cancer-screening", 7);
    expect(p).toHaveLength(7);
    const labeled = await api.listPredictions("wine-cultivar-classifier", {
      labeled: true,
      limit: 3,
      offset: 2,
    });
    expect(labeled.items.every((x) => x.label)).toBe(true);
  });

  it("reports null latency for buckets without traffic (W4 contract §3)", async () => {
    asEditor();
    await api.createModel({ name: "quiet-model", display_name: "Quiet", dataset: "iris" });
    const t = await api.traffic("quiet-model", 6, 60);
    expect(t.length).toBeGreaterThan(0);
    expect(t.every((p) => p.count === 0)).toBe(true);
    expect(t.every((p) => p.avg_latency_ms === null && p.p95_latency_ms === null)).toBe(true);
    const busy = await api.traffic("iris-classifier", 6, 60);
    expect(busy.filter((p) => p.count > 0).every((p) => p.p95_latency_ms !== null)).toBe(true);
  });
});

describe("monitoring (§7.8)", () => {
  it("lists reports, details, timeline and summary", async () => {
    asViewer();
    const reports = await api.listDriftReports("iris-classifier", 10);
    expect(reports).toHaveLength(10);
    const report = await api.getDriftReport(reports[0]!.id);
    expect(report.features).toHaveLength(4);
    expect(report.thresholds.psi).toBe(0.2);
    const timeline = await api.driftTimeline("iris-classifier", 14);
    expect(timeline.some((p) => p.dataset_drift)).toBe(true);
    const summary = await api.monitoringSummary();
    expect(summary.find((s) => s.model_name === "wine-cultivar-classifier")!.drift_status).toBe(
      "warning",
    );
    asEditor();
    expect((await api.runDriftCheck("iris-classifier", { window_hours: 12 })).type).toBe(
      "drift_check",
    );
  });
});

describe("datasets, policy & events (§7.9–7.10)", () => {
  it("lists, uploads (with schema validation), profiles and sets reference datasets", async () => {
    asEditor();
    const all = await api.listDatasets();
    expect(all.length).toBeGreaterThanOrEqual(5);
    const detail = await api.getDataset(all.find((d) => d.kind === "reference")!.id);
    expect(detail.preview.length).toBeGreaterThan(0);
    expect(Object.keys(detail.profile.features).length).toBeGreaterThan(0);
    const bad = new File(["a,b\n1,2\n"], "bad.csv", { type: "text/csv" });
    await expect(
      api.uploadDataset({ file: bad, name: "bad", model_name: "iris-classifier" }),
    ).rejects.toMatchObject({ status: 422, code: "schema_error" });
    const good = new File(
      [
        "sepal_length,sepal_width,petal_length,petal_width,species\n5.1,3.5,1.4,0.2,setosa\n6.7,3.0,5.2,2.3,virginica\n",
      ],
      "good.csv",
      { type: "text/csv" },
    );
    const ds = await api.uploadDataset({
      file: good,
      name: "fresh",
      model_name: "iris-classifier",
      kind: "upload",
    });
    expect(ds.n_rows).toBe(2);
    const m = await api.setReference("iris-classifier", ds.id);
    expect(m.name).toBe("iris-classifier");
    await expect(api.setReference("wine-cultivar-classifier", ds.id)).rejects.toMatchObject({
      status: 422,
    });
  });

  it("switches references with a reference.changed event and exposes the reference id", async () => {
    asEditor();
    const before = await api.getModel("iris-classifier");
    expect(before.reference_dataset_id).toEqual(expect.any(Number));
    const file = new File(
      ["sepal_length,sepal_width,petal_length,petal_width,species\n5.1,3.5,1.4,0.2,setosa\n"],
      "ref.csv",
      { type: "text/csv" },
    );
    const ds = await api.uploadDataset({ file, name: "ref-2", model_name: "iris-classifier" });
    const after = await api.setReference("iris-classifier", ds.id);
    expect(after.reference_dataset_id).toBe(ds.id);
    const events = await api.listEvents({ model: "iris-classifier", limit: 1 });
    expect(events.items[0]).toMatchObject({ type: "reference.changed", severity: "info" });
  });

  it("creates a model from an uploaded CSV and reports ignored columns (contract §5)", async () => {
    asEditor();
    const csv = [
      "size,weight,color,label",
      ...Array.from({ length: 20 }, (_, i) =>
        [i, (i % 2 ? 2 : 1) * 10 + i / 10, i % 3 ? "red" : "blue", i % 2 ? "big" : "small"].join(
          ",",
        ),
      ),
    ].join("\n");
    const ds = await api.uploadDataset({
      file: new File([csv], "things.csv", { type: "text/csv" }),
      name: "things",
    });
    const m = await api.createModel({
      name: "things-model",
      display_name: "Things",
      dataset: `dataset:${ds.id}`,
      target: "label",
      train_now: false,
    });
    expect(m.ignored_columns).toEqual(["color"]);
    expect(m.n_features).toBe(2);
    expect(m.class_names).toEqual(["big", "small"]);
    expect(m.reference_dataset_id).toBe(ds.id);
    expect((await api.getDataset(ds.id)).ignored_columns).toEqual(["color"]);
    await expect(
      api.createModel({ name: "nope-model", display_name: "Nope", dataset: "dataset:9999" }),
    ).rejects.toMatchObject({ status: 404 });
    await expect(
      api.createModel({ name: "nope-model", display_name: "Nope", dataset: "mnist" }),
    ).rejects.toMatchObject({ status: 422, code: "invalid_dataset" });
  });

  it("lets admins delete datasets that no model uses as its reference (contract §8)", async () => {
    asAdmin();
    const ds = await api.uploadDataset({
      file: new File(["a,b\n1,2\n"], "junk.csv", { type: "text/csv" }),
      name: "junk",
    });
    const reference = (await api.getModel("iris-classifier")).reference_dataset_id!;
    await expect(api.deleteDataset(reference)).rejects.toMatchObject({
      status: 409,
      code: "dataset_in_use",
    });
    asEditor();
    await expect(api.deleteDataset(ds.id)).rejects.toMatchObject({ status: 403 });
    asAdmin();
    await api.deleteDataset(ds.id);
    await expect(api.getDataset(ds.id)).rejects.toMatchObject({ status: 404 });
    const events = await api.listEvents({ limit: 1 });
    expect(events.items[0]!.type).toBe("dataset.deleted");
  });

  it("reads and validates policies", async () => {
    asEditor();
    const p = await api.getPolicy("iris-classifier");
    const { model_name: _a, updated_at: _b, updated_by: _c, ...body } = p;
    const saved = await api.updatePolicy("iris-classifier", { ...body, window_hours: 12 });
    expect(saved.window_hours).toBe(12);
    expect(saved.updated_by).toBe("editor@driftwise.dev");
    await expect(
      api.updatePolicy("iris-classifier", { ...body, drift_check_interval_minutes: 1 }),
    ).rejects.toMatchObject({ status: 422 });
  });

  it("filters events", async () => {
    asViewer();
    const drift = await api.listEvents({ type: "drift", limit: 100 });
    expect(drift.items.every((e) => e.type.startsWith("drift."))).toBe(true);
    const warn = await api.listEvents({ severity: "warning", model: "iris-classifier" });
    expect(
      warn.items.every((e) => e.severity === "warning" && e.model_name === "iris-classifier"),
    ).toBe(true);
  });
});

describe("backend error codes", () => {
  it("throttles sign-in like the API: 429 rate_limited with Retry-After after 5 failures", async () => {
    for (let i = 0; i < 5; i++)
      await expect(
        api.login({ email: "editor@driftwise.dev", password: "nope" }),
      ).rejects.toMatchObject({ code: "invalid_credentials" });
    const err = (await api
      .login({ email: "editor@driftwise.dev", password: "driftwise" })
      .catch((e: unknown) => e)) as ApiError;
    expect(err).toMatchObject({ status: 429, code: "rate_limited" });
    expect(err.retryAfter).toBeGreaterThan(290);
    expect(err.retryAfter).toBeLessThanOrEqual(299);
    // Other accounts are unaffected, and a success resets the count.
    await expect(
      api.login({ email: "admin@driftwise.dev", password: "driftwise" }),
    ).resolves.toBeTruthy();
  });

  it("answers revoked and expired mock tokens with the API's 401 codes", async () => {
    tokenStore.set("mock.1.revoked");
    await expect(api.me()).rejects.toMatchObject({ status: 401, code: "token_revoked" });
    tokenStore.set("mock.1.expired");
    await expect(api.me()).rejects.toMatchObject({ status: 401, code: "token_expired" });
  });

  it("applies the API's upload limits", async () => {
    asEditor();
    const xlsx = new File(["a,b\n1,2\n"], "data.xlsx");
    await expect(api.uploadDataset({ file: xlsx, name: "x" })).rejects.toMatchObject({
      status: 422,
      code: "unsupported_file_type",
      message: "Only CSV files can be uploaded (got '.xlsx')",
    });
    for (const name of ["data.txt", "data.CSV", "data"]) {
      const ok = new File(["a,b\n1,2\n"], name);
      await expect(api.uploadDataset({ file: ok, name })).resolves.toMatchObject({ n_rows: 1 });
    }
  });

  it("forces any error code through localStorage['driftwise.mock.fail']", async () => {
    asEditor();
    localStorage.setItem(
      "driftwise.mock.fail",
      JSON.stringify({ "POST /predict": "untrusted_model", "GET /models": "payload_too_large" }),
    );
    await expect(
      api.predict("iris-classifier", { instances: [{}], return_probabilities: true }),
    ).rejects.toMatchObject({ status: 500, code: "untrusted_model" });
    await expect(api.listModels()).rejects.toMatchObject({
      status: 413,
      code: "payload_too_large",
    });
    // Only matching method + path suffix fail; malformed rules are ignored.
    await expect(api.listJobs()).resolves.toBeTruthy();
    localStorage.setItem("driftwise.mock.fail", "{not json");
    await expect(api.listModels()).resolves.toBeTruthy();
  });

  it("builds envelopes for every canned code", async () => {
    for (const code of Object.keys(MOCK_ERRORS)) {
      const res = mockErrorResponse(code);
      const body = (await res.json()) as { error: { code: string } };
      expect(body.error.code).toBe(code);
      expect(res.status).toBe(MOCK_ERRORS[code]!.status);
    }
    expect(mockErrorResponse("rate_limited").headers.get("Retry-After")).toBe("299");
    expect(mockErrorResponse("nope").status).toBe(500);
  });
});

describe("live accuracy (X-10b)", () => {
  it("reports the state, the rule and the checks", async () => {
    asViewer();
    const wine = await api.accuracy("wine-cultivar-classifier", 14);
    expect(wine.state).toBe("low");
    expect(wine.action).toBe("alert");
    expect(wine.window_hours).toBe(48);
    expect(wine.threshold).toBeCloseTo(wine.baseline! - 0.05, 6);
    expect(wine.checks.length).toBeGreaterThan(10);
    expect(wine.latest?.id).toBe(wine.checks.at(-1)!.id);
    const iris = await api.accuracy("iris-classifier", 14);
    expect(iris.state).toBe("ok");
    expect(iris.checks.map((c) => c.status)).toContain("low"); // the dip under drift
    const types = getDb()
      .events.filter((e) => e.model_name === "iris-classifier" && e.type.startsWith("accuracy."))
      .map((e) => e.type);
    expect(types).toEqual(["accuracy.dropped", "accuracy.recovered"]);
    await expect(api.accuracy("nope")).rejects.toMatchObject({ status: 404 });
  });

  it("runs a check job that alerts on a fall and retrains when the policy says so", async () => {
    const db = getDb();
    const m = db.model("iris-classifier")!;
    m.policy.accuracy_floor = 0.99; // the champion now falls short
    m.policy.accuracy_action = "both";
    asEditor();
    const job = await api.createJob({ type: "accuracy_check", model_name: m.name, params: {} });
    const t0 = Date.now();
    for (const t of [10, 12, 30, 32]) db.tick(t0 + t * 60_000);
    const done = db.jobs.find((j) => j.id === job.id)!;
    expect(done.status).toBe("succeeded");
    expect(done.result).toMatchObject({ status: "low", transition: "dropped" });
    const retrain = db.jobs.find((j) => j.id === done.result!.retrain_job_id)!;
    expect(retrain).toMatchObject({ type: "retrain_pipeline", trigger: "accuracy" });
    expect(db.events.filter((e) => e.type === "accuracy.dropped").at(-1)).toMatchObject({
      model_name: m.name,
      severity: "warning",
    });
  });

  it("validates the rule and refuses everything while switched off", async () => {
    asEditor();
    const policy = await api.getPolicy("iris-classifier");
    const { model_name: _m, updated_at: _u, updated_by: _b, ...body } = policy;
    await expect(
      api.updatePolicy("iris-classifier", { ...body, accuracy_floor: null, accuracy_drop: null }),
    ).rejects.toMatchObject({ status: 422 });
    await expect(
      api.updatePolicy("iris-classifier", { ...body, accuracy_min_labels: 0 }),
    ).rejects.toMatchObject({ status: 422 });
    const saved = await api.updatePolicy("iris-classifier", { ...body, accuracy_floor: 0.85 });
    expect(saved.accuracy_floor).toBe(0.85);

    getDb().features.find((f) => f.key === "accuracy_alerts")!.enabled = false;
    await expect(api.accuracy("iris-classifier")).rejects.toMatchObject({
      status: 403,
      code: "feature_disabled",
    });
    await expect(
      api.createJob({ type: "accuracy_check", model_name: "iris-classifier", params: {} }),
    ).rejects.toMatchObject({ status: 403 });
    await expect(
      api.updatePolicy("iris-classifier", { ...body, accuracy_floor: 0.7 }),
    ).rejects.toMatchObject({ status: 403 });
    // Unchanged values still save with the rest of the policy.
    const again = await api.updatePolicy("iris-classifier", {
      ...body,
      accuracy_floor: 0.85,
      window_hours: 12,
    });
    expect(again.window_hours).toBe(12);
  });
});

describe("shadow tests (X-09)", () => {
  const M = "breast-cancer-screening";

  it("lists the demo test, stops it and starts another", async () => {
    asViewer();
    const listed = await api.listShadowTests(M);
    expect(listed.total).toBe(1);
    const [demo] = listed.items;
    expect(demo).toMatchObject({ id: 1, version: 4, champion_version: 3, status: "running" });
    expect(demo!.stats.samples).toBeGreaterThan(0);
    expect(demo!.verdict.checks.map((c) => c.name)).toEqual(["samples", "agreement"]);
    expect((await api.listShadowTests(M, { version: 3 })).total).toBe(0);
    await expect(api.stopShadowTest(M, 1)).rejects.toMatchObject({ status: 403 });

    asEditor();
    await expect(api.startShadowTest(M, { version: 4, sample_rate: 0.5 })).rejects.toMatchObject({
      status: 409,
      code: "shadow_running",
    });
    const stopped = await api.stopShadowTest(M, 1);
    expect(stopped).toMatchObject({ status: "stopped", finish_reason: "manual" });
    expect(stopped.result?.verdict.reason).toBe(stopped.verdict.reason);
    await expect(api.stopShadowTest(M, 1)).rejects.toMatchObject({ code: "shadow_not_running" });
    await expect(api.startShadowTest(M, { version: 3, sample_rate: 0.5 })).rejects.toMatchObject({
      code: "shadow_is_champion",
    });
    await expect(
      api.startShadowTest(M, { version: 4, sample_rate: 0.5, ends_at: "2000-01-01T00:00:00Z" }),
    ).rejects.toMatchObject({ status: 422, code: "invalid_shadow_test" });
    const started = await api.startShadowTest(M, {
      version: 4,
      sample_rate: 1,
      max_requests: 10,
    });
    expect(started).toMatchObject({ id: 2, status: "running", max_requests: 10, origin: "manual" });
    const rows = await api.listShadowRows(M, 1, { disagreements: true });
    expect(rows.items.every((r) => !r.agrees)).toBe(true);
    expect(getDb().events.at(-1)?.type).toBe("shadow.started");
  });

  it("answers 403 feature_disabled while the part is off", async () => {
    asViewer();
    getDb().features.find((f) => f.key === "shadow")!.enabled = false;
    await expect(api.listShadowTests(M)).rejects.toMatchObject({
      status: 403,
      code: "feature_disabled",
    });
  });
});

describe("alert channels", () => {
  it("accepts event types and groups, and refuses unknown ones like the API", async () => {
    asAdmin();
    const ok = await api.createAlertChannel({
      name: "experiments",
      kind: "webhook",
      url: "https://hooks.example.com/exp",
      min_severity: "info",
      event_types: ["shadow.", "ai.disconnected", "data_checks."],
    });
    expect(ok.event_types).toEqual(["ai.disconnected", "data_checks.", "shadow."]);
    await expect(
      api.createAlertChannel({
        name: "bad",
        kind: "webhook",
        url: "https://hooks.example.com/bad",
        min_severity: "info",
        event_types: ["lineage.", "shadow"],
      }),
    ).rejects.toMatchObject({
      status: 422,
      code: "invalid_alert_channel",
      details: { fields: { event_types: "unknown: lineage., shadow" } },
    });
  });
});
