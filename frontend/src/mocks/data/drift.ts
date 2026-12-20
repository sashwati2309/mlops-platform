/**
 * Analytic drift statistics for the mock layer. Given a dataset definition and a per-feature
 * shift (in "drift units", same meaning as simulate_traffic's `drift` in SPEC §5.7: means move
 * by drift × 2 SD and spread grows by 1 + drift/2), compute the same numbers the backend's
 * core/drift.py produces: KS statistic + p-value, PSI, JS distance, stats and histograms.
 */
import type { DriftStats, DriftThresholds, FeatureDrift } from "@/lib/api/types";
import { hash01, round } from "../prng";
import {
  mixtureCdf,
  mixtureQuantile,
  overallStats,
  type DatasetDef,
  type FeatureDef,
} from "./datasets";

export const DEFAULT_THRESHOLDS: DriftThresholds = {
  ks_pvalue: 0.05,
  psi: 0.2,
  psi_min_for_ks: 0.1,
  drift_share: 0.5,
};

const BINS = 12;
const EPS = 1e-4;

function stats(def: DatasetDef, feat: FeatureDef, shift: number): DriftStats {
  const { mean, sd } = overallStats(def, feat);
  const spread = 1 + shift * 0.5;
  const q = (p: number) => round(mixtureQuantile(def, feat, p, 2 * shift, spread), feat.digits + 2);
  return {
    mean: round(mean + 2 * shift * sd, feat.digits + 2),
    std: round(sd * (1 + shift * 0.35), feat.digits + 2),
    min: Math.max(0, q(0.005)),
    p25: q(0.25),
    p50: q(0.5),
    p75: q(0.75),
    max: q(0.995),
  };
}

function ksPValue(d: number, n: number, m: number): number {
  const ne = (n * m) / (n + m);
  const lambda = (Math.sqrt(ne) + 0.12 + 0.11 / Math.sqrt(ne)) * d;
  let sum = 0;
  for (let k = 1; k <= 100; k++) {
    const term = 2 * (-1) ** (k - 1) * Math.exp(-2 * k * k * lambda * lambda);
    sum += term;
    if (Math.abs(term) < 1e-10) break;
  }
  return Math.min(1, Math.max(0, sum));
}

export interface FeatureDriftInput {
  def: DatasetDef;
  feat: FeatureDef;
  /** Drift units (0 = identical distributions). */
  shift: number;
  nReference: number;
  nCurrent: number;
  /** Seed for small sampling noise so healthy features aren't exactly zero. */
  seed: string;
  thresholds?: DriftThresholds;
}

// Results depend only on (dataset, feature, quantised shift, sample sizes, thresholds), so they are
// memoised across MockDb rebuilds — this keeps test resets fast.
const cache = new Map<string, FeatureDrift>();

export function featureDrift({
  def,
  feat,
  shift,
  nReference,
  nCurrent,
  seed,
  thresholds = DEFAULT_THRESHOLDS,
}: FeatureDriftInput): FeatureDrift {
  const s = Math.round(Math.max(0, shift) * 400) / 400;
  const key = `${def.key}|${feat.name}|${s}|${nReference}|${nCurrent}|${thresholds.psi}|${thresholds.ks_pvalue}`;
  let base = cache.get(key);
  if (!base) {
    base = computeFeatureDrift(def, feat, s, nReference, nCurrent, thresholds);
    cache.set(key, base);
  }
  // Sampling noise: a finite production window never matches the reference exactly. Applied on
  // top of the analytic result (not as a mean shift) so healthy features stay healthy.
  const n1 = hash01(seed, feat.name, "psi");
  const n2 = hash01(seed, feat.name, "ks");
  const psi = round(base.psi + 0.004 + n1 * 0.028, 4);
  const ks = round(Math.min(1, base.ks_statistic + 0.012 + n2 * 0.03), 4);
  const pValue = round(ksPValue(ks, nReference, nCurrent), 6);
  const cur = base.histogram.current.map(
    (v, i) => v * (1 + (hash01(seed, feat.name, i) - 0.5) * 0.22),
  );
  const total = cur.reduce((a, b) => a + b, 0) || 1;
  return {
    ...base,
    psi,
    ks_statistic: ks,
    p_value: pValue,
    js_distance: round(base.js_distance + 0.01 + n1 * 0.025, 4),
    drifted:
      psi >= thresholds.psi || (pValue < thresholds.ks_pvalue && psi >= thresholds.psi_min_for_ks),
    histogram: { ...base.histogram, current: cur.map((v) => round(v / total, 4)) },
  };
}

function computeFeatureDrift(
  def: DatasetDef,
  feat: FeatureDef,
  s: number,
  nReference: number,
  nCurrent: number,
  thresholds: DriftThresholds,
): FeatureDrift {
  const shiftSd = 2 * s;
  const spread = 1 + s * 0.5;

  const lo = Math.min(
    mixtureQuantile(def, feat, 0.005),
    mixtureQuantile(def, feat, 0.005, shiftSd, spread),
  );
  const hi = Math.max(
    mixtureQuantile(def, feat, 0.995),
    mixtureQuantile(def, feat, 0.995, shiftSd, spread),
  );
  const edges = Array.from({ length: BINS + 1 }, (_, i) => lo + ((hi - lo) * i) / BINS);

  const binProps = (sh: number, sp: number) => {
    const out: number[] = [];
    for (let i = 0; i < BINS; i++) {
      const a = i === 0 ? -Infinity : edges[i]!;
      const b = i === BINS - 1 ? Infinity : edges[i + 1]!;
      const ca = a === -Infinity ? 0 : mixtureCdf(def, feat, a, sh, sp);
      const cb = b === Infinity ? 1 : mixtureCdf(def, feat, b, sh, sp);
      out.push(Math.max(0, cb - ca));
    }
    return out;
  };
  const ref = binProps(0, 1);
  const cur = binProps(shiftSd, spread);

  let psi = 0;
  let js = 0;
  for (let i = 0; i < BINS; i++) {
    const r = Math.max(ref[i]!, EPS);
    const c = Math.max(cur[i]!, EPS);
    psi += (c - r) * Math.log(c / r);
    const m = (r + c) / 2;
    js += 0.5 * r * Math.log2(r / m) + 0.5 * c * Math.log2(c / m);
  }

  let ks = 0;
  const steps = 120;
  for (let i = 0; i <= steps; i++) {
    const x = lo + ((hi - lo) * i) / steps;
    ks = Math.max(
      ks,
      Math.abs(mixtureCdf(def, feat, x) - mixtureCdf(def, feat, x, shiftSd, spread)),
    );
  }
  const pValue = ksPValue(ks, nReference, nCurrent);
  const drifted =
    psi >= thresholds.psi || (pValue < thresholds.ks_pvalue && psi >= thresholds.psi_min_for_ks);

  return {
    feature: feat.name,
    ks_statistic: round(ks, 4),
    p_value: round(pValue, 6),
    psi: round(psi, 4),
    js_distance: round(Math.sqrt(Math.max(0, js)), 4),
    drifted,
    reference_stats: stats(def, feat, 0),
    current_stats: stats(def, feat, s),
    histogram: {
      bin_edges: edges.map((e) => round(e, feat.digits + 2)),
      reference: ref.map((v) => round(v, 4)),
      current: cur.map((v) => round(v, 4)),
    },
  };
}

/** Prediction drift on the predicted-class distribution (classes as bins). */
export function predictionDrift(
  classNames: string[],
  reference: number[],
  current: number[],
  nReference: number,
  nCurrent: number,
  thresholds = DEFAULT_THRESHOLDS,
): FeatureDrift {
  let psi = 0;
  let js = 0;
  let cumR = 0;
  let cumC = 0;
  let ks = 0;
  reference.forEach((rr, i) => {
    const r = Math.max(rr, EPS);
    const c = Math.max(current[i]!, EPS);
    psi += (c - r) * Math.log(c / r);
    const m = (r + c) / 2;
    js += 0.5 * r * Math.log2(r / m) + 0.5 * c * Math.log2(c / m);
    cumR += rr;
    cumC += current[i]!;
    ks = Math.max(ks, Math.abs(cumR - cumC));
  });
  const pValue = ksPValue(ks, nReference, nCurrent);
  const statsOf = (p: number[]): DriftStats => {
    const mean = p.reduce((a, v, i) => a + v * i, 0);
    const variance = p.reduce((a, v, i) => a + v * (i - mean) ** 2, 0);
    return {
      mean: round(mean),
      std: round(Math.sqrt(variance)),
      min: 0,
      p25: 0,
      p50: 1,
      p75: 1,
      max: classNames.length - 1,
    };
  };
  return {
    feature: "prediction",
    ks_statistic: round(ks),
    p_value: round(pValue, 6),
    psi: round(psi),
    js_distance: round(Math.sqrt(Math.max(js, 0))),
    drifted:
      psi >= thresholds.psi || (pValue < thresholds.ks_pvalue && psi >= thresholds.psi_min_for_ks),
    reference_stats: statsOf(reference),
    current_stats: statsOf(current),
    histogram: {
      bin_edges: classNames.map((_, i) => i - 0.5).concat(classNames.length - 0.5),
      reference: reference.map((v) => round(v)),
      current: current.map((v) => round(v)),
    },
  };
}
