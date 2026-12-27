/**
 * The live snapshot of the mock API. Traffic is a pure function of the clock (one draw per model
 * and second), so any two requests agree about the past without storing a prediction. What the
 * visitor does (playground, simulated traffic) is mixed in from the mock database.
 */
import type * as T from "@/lib/api/types";
import { sampleClass } from "./data/datasets";
import { SCHEDULER } from "./data/story";
import type { MockDb } from "./db";
import { hash01, rngFor, round } from "./prng";

const WINDOW_S = 300;
const BUCKET_S = 5;
const RATE_S = 60;
const FEED = 12;
const LABEL_LIMIT = 1000;
/** With nothing to do for this long, the scheduler checks the next model for drift. */
const IDLE_MS = 45_000;

/** Mean predictions per second of the models with a story. */
const RATE: Record<string, number> = {
  "iris-classifier": 1.5,
  "breast-cancer-screening": 0.7,
  "wine-cultivar-classifier": 0.4,
};

type Model = MockDb["models"][number];

const iso = (ms: number) => new Date(ms).toISOString();
const champion = (m: Model) => m.versions.find((v) => v.aliases.includes("champion"));

/** Requests of one model in one second, as `[time, latency]`, oldest first. */
function second(m: Model, sec: number): [number, number][] {
  const mean =
    (RATE[m.name] ?? 0) * (1 + 0.35 * Math.sin(sec / 40) + 0.15 * Math.sin(sec / 7 + m.rate));
  const n = Math.floor(mean + hash01("n", m.name, sec));
  return Array.from({ length: n }, (_, i) => {
    const slow = hash01("slow", m.name, sec, i) < 0.05 ? 2.6 : 1;
    return [
      sec * 1000 + Math.floor(((i + hash01("at", m.name, sec, i)) / n) * 1000),
      round(m.latencyMs * (0.65 + 0.7 * hash01("ms", m.name, sec, i)) * slow, 2),
    ];
  });
}

function streamed(m: Model, at: number, latency: number, now: number): T.LivePrediction {
  const names = m.def.classNames;
  const truth = sampleClass(m.def, hash01("cls", m.name, at));
  const wrong =
    hash01("ok", m.name, at) > (m.story?.accuracy(0, m.retrainedHoursAgo) ?? 0.95) ? 1 : 0;
  const prediction = names[(truth + wrong) % names.length]!;
  // The truth follows a few seconds later, for some of the answers.
  const known = now - at > 1200 && hash01("lab", m.name, at) < 0.45;
  const id = rngFor("live", m.name, at);
  return {
    id: `${id.hex(8)}-${id.hex(4)}-4${id.hex(3)}-9${id.hex(3)}-${id.hex(12)}`,
    model_name: m.name,
    model_version: champion(m)?.version ?? 1,
    prediction,
    confidence: round(wrong ? 0.5 + 0.2 * id.float() : 0.72 + 0.27 * id.float()),
    latency_ms: latency,
    source: hash01("src", m.name, at) < 0.8 ? "api" : "simulator",
    created_at: iso(at),
    label: known ? names[truth]! : null,
    correct: known ? !wrong : null,
  };
}

function percentile(sorted: number[], q: number): number | null {
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))]! : null;
}

function latency(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  return { p50_latency_ms: percentile(sorted, 0.5), p95_latency_ms: percentile(sorted, 0.95) };
}

export function liveSnapshot(db: MockDb, only?: string, now = Date.now()): T.Live {
  const models = db.models.filter((m) => (only ? m.name === only : true));
  const nowS = Math.floor(now / 1000);
  const start = nowS - (nowS % BUCKET_S) - WINDOW_S;
  const inWindow = now - WINDOW_S * 1000;

  const requests: { m: Model; at: number; ms: number; real?: T.Prediction }[] = [];
  for (const m of models) {
    if (m.archivedMs === null && champion(m))
      for (let s = start; s <= nowS; s++)
        for (const [at, ms] of second(m, s)) if (at <= now) requests.push({ m, at, ms });
    for (const p of m.live) {
      const at = Date.parse(p.created_at);
      if (at >= start * 1000 && at <= now) requests.push({ m, at, ms: p.latency_ms, real: p });
    }
  }
  requests.sort((a, b) => b.at - a.at);

  const recent = requests.filter((r) => r.at > inWindow);
  const series = Array.from({ length: WINDOW_S / BUCKET_S }, (_, i) => {
    const from = (start + i * BUCKET_S) * 1000;
    const group = requests.filter((r) => r.at >= from && r.at < from + BUCKET_S * 1000);
    return {
      ts: iso(from),
      per_second: round(group.length / BUCKET_S, 3),
      ...latency(group.map((r) => r.ms)),
    };
  });

  let labeled = 0;
  let correct = 0;
  for (const m of models) {
    for (const b of m.buckets.slice(-24)) {
      labeled += b.labeled;
      correct += b.correct;
    }
    for (const p of m.live)
      if (p.label) {
        labeled++;
        if (p.correct) correct++;
      }
  }
  const share = labeled ? correct / labeled : null;
  const count = Math.min(labeled, LABEL_LIMIT);

  return {
    ts: iso(now),
    traffic: {
      per_second: round(requests.filter((r) => r.at > now - RATE_S * 1000).length / RATE_S, 3),
      count: recent.length,
      ...latency(recent.map((r) => r.ms)),
      window_seconds: WINDOW_S,
      bucket_seconds: BUCKET_S,
      series,
    },
    labels: {
      count,
      correct: Math.round((share ?? 0) * count),
      share: share === null ? null : round(share),
      window_hours: 24,
      limit: LABEL_LIMIT,
    },
    predictions: requests.slice(0, FEED).map(({ m, at, ms, real }) => {
      if (!real) return streamed(m, at, ms, now);
      const { features: _f, class_index: _c, probabilities, label_at: _l, ...rest } = real;
      return { ...rest, confidence: probabilities?.[real.prediction] ?? null };
    }),
    events: db.events
      .filter((e) => !only || e.model_name === only)
      .slice(-8)
      .reverse(),
    jobs: db.jobs
      .filter((j) => (!only || j.model_name === only) && ["running", "queued"].includes(j.status))
      .sort((a, b) => b.status.localeCompare(a.status) || a.createdMs - b.createdMs)
      .map(({ id, type, model_name, status, trigger, progress, created_at, started_at }) => ({
        id,
        type,
        model_name,
        status,
        trigger,
        progress,
        created_at,
        started_at,
      })),
  };
}

/** Like the real scheduler, only more often: a demo should not stand still while someone watches. */
export function keepBusy(db: MockDb, now = Date.now()) {
  const last = db.jobs.at(-1);
  if (!last || !last.finished_at || now - Date.parse(last.finished_at) < IDLE_MS) return;
  const models = db.models.filter((m) => m.archivedMs === null && champion(m));
  const model = models[last.id % models.length];
  if (model)
    db.enqueue({
      type: "drift_check",
      model,
      params: { window_hours: model.policy.window_hours, min_samples: model.policy.min_samples },
      createdBy: SCHEDULER,
      trigger: "schedule",
    });
}
