import { describe, expect, it } from "vitest";
import type { shadowRule } from "./db";
import { DEFAULT_SHADOW_POLICY, judgeShadow, MockDb, mockJobSpeed } from "./db";

const NOW = Date.UTC(2026, 11, 20, 14, 30);

describe("MockDb demo story", () => {
  const db = new MockDb(NOW);
  const [iris, bc, wine] = db.models;

  it("builds three models with the expected health", () => {
    expect(db.models.map((m) => m.name)).toEqual([
      "iris-classifier",
      "breast-cancer-screening",
      "wine-cultivar-classifier",
    ]);
    expect(db.summary(iris!).drift_status).toBe("healthy");
    expect(db.summary(bc!).drift_status).toBe("healthy");
    expect(db.summary(wine!).drift_status).toBe("warning");
  });

  it("tells the iris drift → retrain → recover story", () => {
    const types = db.events.filter((e) => e.model_name === "iris-classifier").map((e) => e.type);
    const detected = types.indexOf("drift.detected");
    expect(detected).toBeGreaterThan(-1);
    expect(types.indexOf("retrain.triggered")).toBeGreaterThan(detected);
    expect(types.lastIndexOf("drift.cleared")).toBeGreaterThan(detected);
    const v4 = iris!.versions.find((v) => v.version === 4)!;
    expect(v4.aliases).toContain("champion");
    expect(v4.trigger).toBe("drift");
    expect(iris!.versions.find((v) => v.version === 3)!.aliases).toEqual(["previous"]);
    const perf = db.performance(iris!, 14).map((p) => p.accuracy ?? 1);
    expect(Math.min(...perf)).toBeLessThan(0.88);
    expect(perf.at(-1)).toBeGreaterThan(0.9);
  });

  it("explains a logged prediction with the probability that the log shows", () => {
    const p = db.predictions(bc!, { limit: 1, offset: 0 }).items[0]!;
    const e = db.explain(bc!, p.features, p.model_version);
    expect(e.prediction).toBe(p.prediction);
    expect(e.value).toBe(p.probabilities![p.prediction]);
    const sum = e.contributions.reduce((a, c) => a + c.contribution, e.base_value);
    expect(sum).toBeCloseTo(e.value, 6);
  });

  it("keeps the clinical challenger waiting for review", () => {
    const s = db.summary(bc!);
    expect(s.champion?.version).toBe(3);
    expect(s.challenger?.version).toBe(4);
    expect(bc!.policy.auto_promote).toBe(false);
  });

  it("rejects the badly calibrated iris v5 with the log-loss guardrail", () => {
    const v5 = iris!.versions.find((v) => v.version === 5)!;
    expect(v5.status).toBe("rejected");
    const job = db.jobs.find((j) => j.model_name === iris!.name && j.result?.version === 5)!;
    const d = job.result!.decision!;
    expect(d.reason).toBe("guardrail_failed");
    expect(d.promote).toBe(false);
    expect(d.delta).toBeGreaterThan(iris!.policy.promotion_min_delta);
    const byMetric = Object.fromEntries(d.guardrails!.map((g) => [g.metric, g]));
    expect(byMetric.log_loss!.passed).toBe(false);
    expect(byMetric.log_loss!.candidate).toBe(0.4127);
    expect(byMetric.roc_auc_ovr!.passed).toBe(true);
    // The version's reason is the gate's own message, like the API's registry tag.
    expect(v5.reason).toBe(d.message);
    expect(job.logs).toMatch(/guardrail log_loss: .* → FAIL/);
  });

  it("records automatic promotions with an 'auto:' reason and manual ones verbatim", () => {
    const v4 = iris!.versions.find((v) => v.version === 4)!;
    expect(v4.reason).toMatch(/^auto: Candidate accuracy 0\.971 beats champion 0\.887/);
    expect(bc!.versions.find((v) => v.version === 2)!.reason).toBe(
      "Higher recall on malignant cases in validation review.",
    );
  });

  it("emits events with the backend's semantics", () => {
    // drift.detected only on a transition into dataset drift, always a warning; no extra
    // "awaiting review" event — a candidate is one model.trained event.
    const detected = db.events.filter((e) => e.type === "drift.detected");
    expect(detected.length).toBeGreaterThan(0);
    expect(detected.every((e) => e.severity === "warning")).toBe(true);
    expect(db.events.some((e) => /below threshold|awaiting review/i.test(e.title))).toBe(false);
    const trained = db.events.filter(
      (e) => e.type === "model.trained" && e.model_name === bc!.name,
    );
    expect(trained.at(-1)!.message).toMatch(/awaits review/);
    expect(new Set(trained.map((e) => (e.payload as { version: number }).version)).size).toBe(
      trained.length,
    );
  });

  it("numbers jobs and events chronologically", () => {
    const created = db.jobs.map((j) => j.created_at);
    expect([...created].sort()).toEqual(created);
    expect(db.events.map((e) => e.id)).toEqual(db.events.map((_, i) => i + 1));
    expect(db.jobs.every((j) => j.logs && j.logs.length > 0)).toBe(true);
  });

  it("keeps traffic and prediction totals consistent", () => {
    const page = db.predictions(iris!, { limit: 10, offset: 0 });
    expect(page.items).toHaveLength(10);
    expect(page.total).toBe(iris!.generatedTotal);
    const labeled = db.predictions(iris!, { limit: 5, offset: 0, labeled: true });
    expect(labeled.items.every((p) => p.label !== null && p.correct !== null)).toBe(true);
    const found = db.findPrediction(page.items[3]!.id);
    expect(found?.p.id).toBe(page.items[3]!.id);
  });

  it("is deterministic for the same clock", () => {
    const other = new MockDb(NOW);
    expect(other.overview().kpis).toEqual(db.overview().kpis);
    expect(
      other
        .predictions(iris!.name ? other.models[0]! : iris!, { limit: 3, offset: 100 })
        .items.map((p) => p.features),
    ).toEqual(db.predictions(iris!, { limit: 3, offset: 100 }).items.map((p) => p.features));
  });
});

describe("mock job speed", () => {
  it("defaults to real time and honours the localStorage multiplier", () => {
    expect(mockJobSpeed()).toBe(1);
    localStorage.setItem("driftwise.mock.jobSpeed", "1000");
    expect(mockJobSpeed()).toBe(100);
    localStorage.setItem("driftwise.mock.jobSpeed", "nonsense");
    expect(mockJobSpeed()).toBe(1);
    localStorage.removeItem("driftwise.mock.jobSpeed");
  });

  it("finishes jobs sooner when sped up", () => {
    const db = new MockDb(NOW);
    const m = db.models[0]!;
    const job = db.enqueue({
      type: "train",
      model: m,
      params: {},
      createdBy: "t",
      trigger: "manual",
    });
    // The seeded running job and ours both complete within seconds at 50x.
    const t0 = Math.max(Date.now(), NOW);
    db.tick(t0 + 100, 50);
    expect(job.status).toBe("running");
    db.tick(t0 + 400, 50);
    expect(job.status).toBe("succeeded");
    // At real-time speed the same job would still be queued behind the seeded one.
    const slow = new MockDb(NOW);
    const queued = slow.enqueue({
      type: "train",
      model: slow.models[0]!,
      params: {},
      createdBy: "t",
      trigger: "manual",
    });
    slow.tick(t0 + 400, 1);
    expect(queued.status).toBe("queued");
  });
});

describe("shadow verdicts match the backend (core/shadow.py)", () => {
  const stats = (samples: number, agreements: number, labeled = 0, champ = 0, shadow = 0) => ({
    samples,
    agreements,
    labeled,
    champion_correct: champ,
    shadow_correct: shadow,
    agreement_rate: samples ? agreements / samples : null,
    champion_accuracy: labeled ? champ / labeled : null,
    shadow_accuracy: labeled ? shadow / labeled : null,
    accuracy_delta: labeled ? (shadow - champ) / labeled : null,
    champion_latency: { mean_ms: null, p50_ms: null, p95_ms: null },
    shadow_latency: { mean_ms: null, p50_ms: null, p95_ms: null },
  });
  const rule = (over: Partial<ReturnType<typeof shadowRule>> = {}) => ({
    min_samples: 50,
    min_agreement: 0.9,
    min_labeled: 0,
    min_accuracy_delta: 0,
    ...over,
  });

  it("uses the same reasons and messages", () => {
    expect(judgeShadow(stats(10, 0), rule()).message).toBe(
      "the shadow test has 10 of the 50 rows it needs",
    );
    expect(judgeShadow(stats(100, 80), rule()).message).toBe(
      "the versions agree on 80.0% of 100 rows, below the required 90.0%",
    );
    const passed = judgeShadow(
      stats(50, 48, 10, 9, 10),
      rule({ min_samples: 10, min_agreement: 0.8, min_labeled: 10 }),
    );
    expect(passed.message).toBe(
      "the shadow test passed: 50 rows, agreement 96.0%, accuracy +10.0 pp on 10 labelled rows",
    );
    expect(passed.checks.map((c) => c.name)).toEqual([
      "samples",
      "labels",
      "agreement",
      "accuracy_delta",
    ]);
    expect(
      judgeShadow(
        stats(40, 30, 20, 18, 15),
        rule({ min_samples: 10, min_labeled: 10, min_agreement: 0.5 }),
      ).reason,
    ).toBe("accuracy_dropped");
  });

  it("starts the demo with a running test of the waiting challenger", () => {
    const db = new MockDb();
    expect(db.shadowTests).toHaveLength(1);
    expect(db.shadowTests[0]).toMatchObject({ modelName: "breast-cancer-screening", version: 4 });
    expect(db.model("breast-cancer-screening")!.policy).toMatchObject(DEFAULT_SHADOW_POLICY);
  });
});
