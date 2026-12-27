/**
 * The demo narrative behind the mock fixtures. Times are "hours ago" relative to when the
 * mock database is built, so the console always looks freshly active.
 *
 *  - iris-classifier: a supplier recalibrated its petal scanner ~4 days ago. Petal features
 *    drifted, live accuracy dipped, the scheduled drift check fired, autopilot retrained on
 *    labelled production data and promoted v4. The scanner was fixed ~2 days ago and drift
 *    cleared. Healthy now. A later manual v5 beat v4's accuracy but was badly calibrated, so the
 *    log-loss guardrail rejected it.
 *  - breast-cancer-screening: stable. A better challenger (v4) is waiting for human review
 *    because auto-promote is off for this clinical model.
 *  - wine-cultivar-classifier: mild ongoing drift on colour intensity and hue (warning). Live
 *    accuracy has been below its threshold for about a day (an accuracy alert), and a training
 *    job is running right now.
 */
import type { Algorithm, ModelCardTexts, Policy } from "@/lib/api/types";
import { clamp } from "@/lib/utils";
import { BREAST_CANCER, IRIS, WINE, type DatasetDef } from "./datasets";

export interface VersionSpec {
  version: number;
  algorithm: Algorithm;
  hyperparams: Record<string, number | string>;
  accuracy: number;
  createdHoursAgo: number;
  /** Final status after the whole story has played out. */
  status: "candidate" | "champion" | "archived" | "rejected";
  promotedHoursAgo?: number;
  promotedBy?: string;
  /**
   * A person's reason for a manual promotion, or the note on a candidate. Versions the gate rejected
   * or promoted automatically get the gate's own message instead (see `MockDb.buildVersion`).
   */
  reason?: string;
  /** Metrics that differ from what `metricsFor(accuracy)` would give (e.g. a poorly calibrated model). */
  metricOverrides?: Record<string, number>;
  trigger: "seed" | "manual" | "drift" | "schedule" | "api";
  createdBy: string;
  nTrain: number;
  nProduction: number;
  /** Champion value the candidate was compared against (re-evaluated on the new holdout). */
  comparedChampion?: number;
  /** Version created by the drift-triggered retrain (timestamps resolved at build time). */
  fromDriftRetrain?: boolean;
}

export interface ModelStory {
  name: string;
  displayName: string;
  description: string;
  def: DatasetDef;
  createdDaysAgo: number;
  /** Mean requests per hour. */
  rate: number;
  latencyMs: number;
  labelFraction: number;
  policy: Partial<Policy>;
  /** What editors wrote on the model card. */
  card?: ModelCardTexts;
  importance: Record<string, number>;
  versions: VersionSpec[];
  /** Production drift in "drift units" for a feature at a time. */
  drift: (hoursAgo: number, feature: string) => number;
  /** Live accuracy target at a time; `retrainedHoursAgo` is when the drift retrain landed. */
  accuracy: (hoursAgo: number, retrainedHoursAgo: number | null) => number;
}

export const ADMIN = "admin@driftwise.dev";
export const EDITOR = "editor@driftwise.dev";
export const AUTOPILOT = "autopilot";
export const SCHEDULER = "scheduler";

function trapezoid(h: number, start: number, full: number, endStart: number, end: number): number {
  if (h >= start || h <= end) return 0;
  if (h > full) return (start - h) / (start - full);
  if (h >= endStart) return 1;
  return (h - end) / (endStart - end);
}

/** petal_length drifts first (warning), petal_width follows ~a day later (dataset drift). */
export const IRIS_EPISODE = {
  petal_length: { start: 124, full: 100, endStart: 52, end: 40 },
  petal_width: { start: 101, full: 88, endStart: 50, end: 40 },
};

export const STORIES: ModelStory[] = [
  {
    name: "iris-classifier",
    displayName: "Iris Species Classifier",
    description:
      "Classifies iris flowers into setosa, versicolor or virginica from sepal and petal measurements captured by the grading line scanner.",
    def: IRIS,
    createdDaysAgo: 41,
    rate: 62,
    latencyMs: 3.4,
    labelFraction: 0.34,
    policy: {
      enabled: true,
      drift_check_interval_minutes: 360,
      window_hours: 24,
      min_samples: 100,
      auto_retrain: true,
      auto_promote: true,
      promotion_metric: "accuracy",
      promotion_min_delta: 0.005,
      include_feedback: true,
    },
    card: {
      purpose: "Tells the grading line which iris species is on the belt.",
      intended_use:
        "Sorting on the grading line, with a person checking a sample every hour. Not for plants outside the three species.",
      limitations:
        "Learned from 150 flowers of three species. A flower of any other species still gets one of the three names.",
    },
    importance: { petal_width: 0.44, petal_length: 0.41, sepal_length: 0.11, sepal_width: 0.04 },
    versions: [
      {
        version: 1,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 50, max_depth: "None" },
        accuracy: 0.9333,
        createdHoursAgo: 41 * 24,
        status: "archived",
        promotedHoursAgo: 41 * 24 - 0.1,
        promotedBy: AUTOPILOT,
        trigger: "seed",
        createdBy: ADMIN,
        nTrain: 120,
        nProduction: 0,
      },
      {
        version: 2,
        algorithm: "logistic_regression",
        hyperparams: { C: 1.0, max_iter: 200 },
        accuracy: 0.9,
        createdHoursAgo: 30 * 24,
        status: "rejected",
        trigger: "manual",
        createdBy: EDITOR,
        nTrain: 120,
        nProduction: 0,
        comparedChampion: 0.9333,
      },
      {
        version: 3,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 200, max_depth: 6, min_samples_leaf: 2 },
        accuracy: 0.9667,
        createdHoursAgo: 21 * 24,
        status: "archived",
        promotedHoursAgo: 21 * 24 - 0.05,
        promotedBy: AUTOPILOT,
        trigger: "manual",
        createdBy: EDITOR,
        nTrain: 186,
        nProduction: 66,
        comparedChampion: 0.9333,
      },
      {
        version: 4,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 200, max_depth: 6, min_samples_leaf: 2 },
        accuracy: 0.9712,
        createdHoursAgo: 0,
        status: "champion",
        promotedBy: AUTOPILOT,
        trigger: "drift",
        createdBy: AUTOPILOT,
        nTrain: 532,
        nProduction: 412,
        comparedChampion: 0.8871,
        fromDriftRetrain: true,
      },
      {
        version: 5,
        algorithm: "gradient_boosting",
        hyperparams: { n_estimators: 150, learning_rate: 0.1, max_depth: 3 },
        // Higher accuracy, but badly calibrated: the log-loss guardrail stops it (review R-09).
        accuracy: 0.9781,
        metricOverrides: { log_loss: 0.4127 },
        createdHoursAgo: 19,
        status: "rejected",
        trigger: "manual",
        createdBy: EDITOR,
        nTrain: 548,
        nProduction: 428,
        comparedChampion: 0.9712,
      },
    ],
    drift: (h, feature) => {
      const pl = IRIS_EPISODE.petal_length;
      const pw = IRIS_EPISODE.petal_width;
      if (feature === "petal_length")
        return 0.4 * trapezoid(h, pl.start, pl.full, pl.endStart, pl.end);
      if (feature === "petal_width")
        return 0.36 * trapezoid(h, pw.start, pw.full, pw.endStart, pw.end);
      if (feature === "sepal_length")
        return 0.03 * trapezoid(h, pw.start, pw.full, pw.endStart, pw.end);
      return 0;
    },
    accuracy: (h, retrained) => {
      const pl = IRIS_EPISODE.petal_length;
      const t = trapezoid(h, pl.start, pl.full, pl.endStart, pl.end);
      if (retrained !== null && h <= retrained) return 0.958 - 0.012 * t;
      return 0.956 - 0.19 * Math.min(1, t * 1.6);
    },
  },
  {
    name: "breast-cancer-screening",
    displayName: "Breast Cancer Screening",
    description:
      "Flags fine-needle aspirate samples as malignant or benign from 30 nucleus measurements. Human-in-the-loop: promotions require clinical review.",
    def: BREAST_CANCER,
    createdDaysAgo: 34,
    rate: 26,
    latencyMs: 5.6,
    labelFraction: 0.22,
    policy: {
      enabled: true,
      drift_check_interval_minutes: 360,
      window_hours: 48,
      min_samples: 150,
      auto_retrain: true,
      auto_promote: false,
      promotion_metric: "f1_macro",
      promotion_min_delta: 0.003,
      include_feedback: true,
    },
    importance: {
      worst_concave_points: 0.16,
      worst_perimeter: 0.13,
      worst_radius: 0.11,
      mean_concave_points: 0.1,
      worst_area: 0.09,
      mean_concavity: 0.06,
      worst_concavity: 0.05,
      mean_perimeter: 0.045,
      area_error: 0.035,
      mean_radius: 0.03,
      worst_texture: 0.025,
      mean_texture: 0.02,
      worst_smoothness: 0.018,
      mean_area: 0.016,
      worst_compactness: 0.014,
      worst_symmetry: 0.012,
      radius_error: 0.011,
      mean_compactness: 0.01,
    },
    versions: [
      {
        version: 1,
        algorithm: "logistic_regression",
        hyperparams: { C: 0.5, max_iter: 500 },
        accuracy: 0.9561,
        createdHoursAgo: 34 * 24,
        status: "archived",
        promotedHoursAgo: 34 * 24 - 0.1,
        promotedBy: AUTOPILOT,
        trigger: "seed",
        createdBy: ADMIN,
        nTrain: 455,
        nProduction: 0,
      },
      {
        version: 2,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 300, max_depth: 8 },
        accuracy: 0.9649,
        createdHoursAgo: 22 * 24,
        status: "archived",
        promotedHoursAgo: 22 * 24 - 2,
        promotedBy: EDITOR,
        reason: "Higher recall on malignant cases in validation review.",
        trigger: "manual",
        createdBy: EDITOR,
        nTrain: 455,
        nProduction: 0,
        comparedChampion: 0.9561,
      },
      {
        version: 3,
        algorithm: "gradient_boosting",
        hyperparams: { n_estimators: 250, learning_rate: 0.05, max_depth: 3 },
        accuracy: 0.9737,
        createdHoursAgo: 9 * 24 + 5,
        status: "champion",
        promotedHoursAgo: 9 * 24,
        promotedBy: EDITOR,
        reason: "Reviewed by clinical lead — false negatives down from 4 to 2 on holdout.",
        trigger: "manual",
        createdBy: EDITOR,
        nTrain: 611,
        nProduction: 156,
        comparedChampion: 0.9649,
      },
      {
        version: 4,
        algorithm: "gradient_boosting",
        hyperparams: { n_estimators: 400, learning_rate: 0.03, max_depth: 3, subsample: 0.9 },
        accuracy: 0.9825,
        createdHoursAgo: 5,
        status: "candidate",
        reason:
          "Candidate f1_macro 0.981 beats champion 0.972 by +0.9 pp — awaiting manual review (auto-promote is off).",
        trigger: "schedule",
        createdBy: AUTOPILOT,
        nTrain: 702,
        nProduction: 247,
        comparedChampion: 0.9737,
      },
    ],
    drift: () => 0,
    accuracy: (h) => 0.962 + 0.006 * Math.sin(h / 17),
  },
  {
    name: "wine-cultivar-classifier",
    displayName: "Wine Cultivar Classifier",
    description:
      "Identifies the cultivar of a wine from 13 chemical assay results produced by the lab's spectrometers.",
    def: WINE,
    createdDaysAgo: 12,
    rate: 14,
    latencyMs: 4.1,
    labelFraction: 0.28,
    policy: {
      enabled: true,
      drift_check_interval_minutes: 360,
      window_hours: 24,
      min_samples: 60,
      auto_retrain: false,
      auto_promote: true,
      promotion_metric: "accuracy",
      promotion_min_delta: 0.005,
      include_feedback: true,
      // Few labels a day: two days of them give a steadier accuracy reading.
      accuracy_window_hours: 48,
    },
    importance: {
      proline: 0.19,
      flavanoids: 0.17,
      color_intensity: 0.16,
      od280_od315_of_diluted_wines: 0.12,
      alcohol: 0.11,
      hue: 0.08,
      total_phenols: 0.05,
      malic_acid: 0.04,
      proanthocyanins: 0.03,
      alcalinity_of_ash: 0.02,
      magnesium: 0.015,
      nonflavanoid_phenols: 0.01,
      ash: 0.005,
    },
    versions: [
      {
        version: 1,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 100, max_depth: "None" },
        accuracy: 0.9444,
        createdHoursAgo: 12 * 24,
        status: "archived",
        promotedHoursAgo: 12 * 24 - 0.1,
        promotedBy: AUTOPILOT,
        trigger: "seed",
        createdBy: ADMIN,
        nTrain: 142,
        nProduction: 0,
      },
      {
        version: 2,
        algorithm: "random_forest",
        hyperparams: { n_estimators: 300, max_depth: 10, min_samples_leaf: 1 },
        accuracy: 0.9722,
        createdHoursAgo: 6 * 24,
        status: "champion",
        promotedHoursAgo: 6 * 24 - 0.05,
        promotedBy: AUTOPILOT,
        trigger: "manual",
        createdBy: ADMIN,
        nTrain: 198,
        nProduction: 56,
        comparedChampion: 0.9444,
      },
    ],
    drift: (h, feature) => {
      const ramp = clamp((76 - h) / 52, 0, 1);
      const peak: Record<string, number> = { color_intensity: 0.33, hue: 0.24, alcohol: 0.07 };
      return (peak[feature] ?? 0) * ramp;
    },
    accuracy: (h) => 0.936 - 0.03 * clamp((76 - h) / 52, 0, 1),
  },
];
