import { beforeEach, describe, expect, it } from "vitest";
import { getDb, resetDb } from "@/mocks/db";
import { liveSnapshot } from "@/mocks/live";
import type { Event, LiveJob } from "./api/types";
import { buildStages, headline, type MapInput } from "./system-map";

let input: MapInput;
const NOW = "2026-12-20T12:00:00Z";
const stage = (key: string, over: Partial<MapInput> = {}) =>
  buildStages({ ...input, ...over }).find((s) => s.key === key)!;
const live = (over: Partial<MapInput["live"]>) => ({ live: { ...input.live, ...over } });
const job = (type: LiveJob["type"], status: LiveJob["status"] = "running"): LiveJob => ({
  id: 7,
  type,
  model_name: "iris-classifier",
  status,
  trigger: "manual",
  progress: 0.4,
  created_at: NOW,
  started_at: NOW,
});
const event = (type: string, created_at = NOW): Event => ({
  id: 1,
  type,
  severity: "info",
  model_name: "iris-classifier",
  title: type,
  message: "",
  payload: null,
  actor: null,
  created_at,
});
const flowing = (over: Partial<MapInput>) =>
  buildStages({ ...input, ...over })
    .filter((s) => s.flowing)
    .map((s) => s.key);

beforeEach(() => {
  resetDb();
  const db = getDb();
  const snapshot = liveSnapshot(db);
  input = {
    live: {
      ...snapshot,
      ts: NOW,
      events: [],
      jobs: [],
      traffic: { ...snapshot.traffic, per_second: 0 },
    },
    models: db.overview().models.map((m) => ({ ...m, challenger: null, drift_status: "healthy" })),
    datasets: [],
    policies: db.models.map((m) => m.policy),
    events: [],
  };
});

describe("buildStages", () => {
  it("follows the loop, and nothing moves while nothing happens", () => {
    expect(buildStages(input).map((s) => s.key)).toEqual([
      "data",
      "training",
      "gate",
      "serving",
      "monitoring",
      "retraining",
    ]);
    expect(flowing({})).toEqual([]);
    expect(stage("serving").status.label).toBe("Quiet");
  });

  it("moves only where something really moves", () => {
    expect(flowing(live({ jobs: [job("train")] }))).toEqual(["data"]);
    expect(flowing(live({ jobs: [job("train", "queued")] }))).toEqual([]);
    expect(flowing(live({ jobs: [job("retrain_pipeline")] }))).toEqual([
      "data",
      "monitoring",
      "retraining",
    ]);
    expect(flowing(live({ traffic: { ...input.live.traffic, per_second: 0.2 } }))).toEqual([
      "serving",
    ]);
    expect(flowing(live({ events: [event("model.promoted")] }))).toEqual(["gate"]);
    // Two minutes ago is history.
    expect(flowing(live({ events: [event("model.promoted", "2026-12-20T11:58:00Z")] }))).toEqual(
      [],
    );
  });

  it("points a running job's box to the job", () => {
    const training = stage("training", live({ jobs: [job("train")] }));
    expect(training).toMatchObject({ to: "/jobs/7", progress: 0.4, status: { label: "Running" } });
    expect(training.detail).toBe("iris-classifier · 40%");
  });

  it("asks for a decision when a challenger waits, and links to that model", () => {
    const [first, ...rest] = input.models;
    const models = [{ ...first!, challenger: first!.champion }, ...rest];
    expect(stage("gate", { models })).toMatchObject({
      value: "1",
      status: { tone: "warning" },
      to: `/models/${first!.name}/versions`,
    });
  });

  it("shows one model with its own numbers and pages", () => {
    const only = { ...input.models[0]!, drift_share: 0.5, drift_status: "drifting" as const };
    const one = { models: [only], model: only.name };
    expect(stage("monitoring", one)).toMatchObject({
      value: "50%",
      status: { label: "Drifting" },
      to: `/models/${only.name}/monitoring`,
    });
    expect(stage("training", one).value).toBe(`v${only.latest_version}`);
    expect(stage("serving", { ...one, models: [{ ...only, champion: null }] }).status.label).toBe(
      "No champion",
    );
  });

  it("does not claim what it does not know yet", () => {
    const loading = { policies: undefined, datasets: undefined };
    expect(stage("retraining", loading).value).toBe("—");
    expect(stage("data", loading).value).toBe("—");
  });
});

describe("headline", () => {
  it("says the most important thing first", () => {
    const [first, ...rest] = input.models;
    const drifting = [{ ...first!, drift_status: "drifting" as const }, ...rest];
    expect(headline(input).text).toBe("All quiet");
    expect(headline({ ...input, models: drifting }).text).toBe(
      `${first!.display_name} is drifting`,
    );
    const busy = { ...input, ...live({ jobs: [job("train")] }), models: drifting };
    expect(headline(busy)).toEqual({ text: `Training ${first!.display_name}`, tone: "info" });
    expect(headline(busy, ["worker"])).toEqual({ text: "Not answering: worker", tone: "danger" });
  });
});
