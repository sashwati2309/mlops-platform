import { describe, expect, it } from "vitest";
import { MockDb, mockJobSpeed } from "./db";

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

  it("keeps the clinical challenger waiting for review", () => {
    const s = db.summary(bc!);
    expect(s.champion?.version).toBe(3);
    expect(s.challenger?.version).toBe(4);
    expect(bc!.policy.auto_promote).toBe(false);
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
