/**
 * Statistical descriptions of the three sklearn builtin datasets the backend ships with
 * (iris, breast_cancer, wine). Per-class means/SDs are taken from the real datasets, so
 * sampled rows, histograms and playground predictions look like the real thing.
 */
import type { FeatureSchema } from "@/lib/api/types";
import { normCdf, round, type Rng } from "../prng";

export interface FeatureDef extends FeatureSchema {
  /** Per-class mean, index-aligned with classNames. */
  means: number[];
  sds: number[];
  /** Decimal places for display/sampling. */
  digits: number;
}

export interface DatasetDef {
  /** `iris`, `breast_cancer`, `wine`, or `dataset:<id>` for a model built from an upload. */
  key: string;
  title: string;
  target: string;
  classNames: string[];
  priors: number[];
  nRows: number;
  features: FeatureDef[];
}

function f(
  name: string,
  means: number[],
  sds: number[],
  digits: number,
  unit = "",
  description = "",
): FeatureDef {
  return { name, dtype: "numeric", unit, description, means, sds, digits };
}

export const IRIS: DatasetDef = {
  key: "iris",
  title: "Iris flowers",
  target: "species",
  classNames: ["setosa", "versicolor", "virginica"],
  priors: [1 / 3, 1 / 3, 1 / 3],
  nRows: 150,
  features: [
    f("sepal_length", [5.006, 5.936, 6.588], [0.352, 0.516, 0.636], 1, "cm", "Length of the sepal"),
    f("sepal_width", [3.428, 2.77, 2.974], [0.379, 0.314, 0.322], 1, "cm", "Width of the sepal"),
    f("petal_length", [1.462, 4.26, 5.552], [0.174, 0.47, 0.552], 1, "cm", "Length of the petal"),
    f("petal_width", [0.246, 1.326, 2.026], [0.105, 0.198, 0.275], 1, "cm", "Width of the petal"),
  ],
};

const BC_RAW: [string, number, number, number, number, number, string][] = [
  // name, mean(malignant), mean(benign), sd(malignant), sd(benign), digits, description
  ["mean_radius", 17.46, 12.15, 3.2, 1.78, 2, "Mean distance from centre to perimeter"],
  ["mean_texture", 21.6, 17.91, 3.78, 3.99, 2, "Std-dev of grey-scale values"],
  ["mean_perimeter", 115.37, 78.08, 21.85, 11.81, 1, "Mean perimeter of the nucleus"],
  ["mean_area", 978.38, 462.79, 367.94, 134.29, 0, "Mean area of the nucleus"],
  ["mean_smoothness", 0.1029, 0.0925, 0.0126, 0.0134, 4, "Local variation in radius lengths"],
  ["mean_compactness", 0.1452, 0.0801, 0.054, 0.0337, 4, "perimeter² / area − 1.0"],
  ["mean_concavity", 0.1608, 0.0461, 0.075, 0.0434, 4, "Severity of concave portions"],
  ["mean_concave_points", 0.088, 0.0257, 0.0344, 0.0159, 4, "Number of concave portions"],
  ["mean_symmetry", 0.1929, 0.1742, 0.0276, 0.0248, 4, "Symmetry of the nucleus"],
  ["mean_fractal_dimension", 0.0627, 0.0629, 0.0076, 0.0067, 4, "Coastline approximation − 1"],
  ["radius_error", 0.609, 0.284, 0.345, 0.113, 3, "Standard error of the radius"],
  ["texture_error", 1.211, 1.22, 0.483, 0.589, 3, "Standard error of the texture"],
  ["perimeter_error", 4.324, 2.0, 2.569, 0.771, 2, "Standard error of the perimeter"],
  ["area_error", 72.67, 21.14, 61.36, 8.84, 1, "Standard error of the area"],
  ["smoothness_error", 0.00678, 0.0072, 0.00289, 0.00306, 5, "Standard error of smoothness"],
  ["compactness_error", 0.0323, 0.0214, 0.0183, 0.0164, 4, "Standard error of compactness"],
  ["concavity_error", 0.0418, 0.026, 0.0216, 0.0329, 4, "Standard error of concavity"],
  [
    "concave_points_error",
    0.0151,
    0.00986,
    0.00553,
    0.00571,
    5,
    "Standard error of concave points",
  ],
  ["symmetry_error", 0.0205, 0.0206, 0.0101, 0.00698, 4, "Standard error of symmetry"],
  [
    "fractal_dimension_error",
    0.00406,
    0.00364,
    0.00204,
    0.00294,
    5,
    "Standard error of fractal dimension",
  ],
  ["worst_radius", 21.13, 13.38, 4.28, 1.98, 2, "Largest mean radius"],
  ["worst_texture", 29.32, 23.52, 5.43, 5.49, 2, "Largest mean texture"],
  ["worst_perimeter", 141.37, 87.01, 29.46, 13.53, 1, "Largest mean perimeter"],
  ["worst_area", 1422.3, 558.9, 597.97, 163.6, 0, "Largest mean area"],
  ["worst_smoothness", 0.1448, 0.125, 0.0219, 0.0201, 4, "Largest mean smoothness"],
  ["worst_compactness", 0.3748, 0.1827, 0.1704, 0.0922, 4, "Largest mean compactness"],
  ["worst_concavity", 0.4506, 0.1662, 0.1813, 0.1404, 4, "Largest mean concavity"],
  ["worst_concave_points", 0.1822, 0.0744, 0.0464, 0.0358, 4, "Largest mean concave points"],
  ["worst_symmetry", 0.3235, 0.2702, 0.0745, 0.0418, 4, "Largest mean symmetry"],
  ["worst_fractal_dimension", 0.0915, 0.0794, 0.0216, 0.0138, 4, "Largest mean fractal dimension"],
];

export const BREAST_CANCER: DatasetDef = {
  key: "breast_cancer",
  title: "Breast cancer (Wisconsin diagnostic)",
  target: "diagnosis",
  classNames: ["malignant", "benign"],
  priors: [212 / 569, 357 / 569],
  nRows: 569,
  features: BC_RAW.map(([name, m0, m1, s0, s1, digits, description]) =>
    f(name, [m0, m1], [s0, s1], digits, "", description),
  ),
};

export const WINE: DatasetDef = {
  key: "wine",
  title: "Wine cultivars",
  target: "cultivar",
  classNames: ["class_0", "class_1", "class_2"],
  priors: [59 / 178, 71 / 178, 48 / 178],
  nRows: 178,
  features: [
    f("alcohol", [13.74, 12.28, 13.15], [0.46, 0.54, 0.53], 2, "% vol", "Alcohol content"),
    f("malic_acid", [2.01, 1.93, 3.33], [0.69, 1.02, 1.09], 2, "g/L", "Malic acid"),
    f("ash", [2.46, 2.24, 2.44], [0.23, 0.32, 0.18], 2, "g/L", "Ash"),
    f("alcalinity_of_ash", [17.04, 20.24, 21.42], [2.55, 3.35, 2.26], 1, "", "Alcalinity of ash"),
    f("magnesium", [106.3, 94.5, 99.3], [10.5, 16.8, 10.9], 0, "mg/L", "Magnesium"),
    f("total_phenols", [2.84, 2.26, 1.68], [0.34, 0.55, 0.36], 2, "", "Total phenols"),
    f("flavanoids", [2.98, 2.08, 0.78], [0.4, 0.71, 0.29], 2, "", "Flavanoids"),
    f(
      "nonflavanoid_phenols",
      [0.29, 0.36, 0.45],
      [0.07, 0.12, 0.12],
      2,
      "",
      "Non-flavanoid phenols",
    ),
    f("proanthocyanins", [1.9, 1.63, 1.15], [0.41, 0.6, 0.41], 2, "", "Proanthocyanins"),
    f("color_intensity", [5.53, 3.09, 7.4], [1.24, 0.92, 2.31], 2, "AU", "Colour intensity"),
    f("hue", [1.06, 1.06, 0.68], [0.12, 0.2, 0.11], 2, "", "Hue"),
    f(
      "od280_od315_of_diluted_wines",
      [3.16, 2.79, 1.68],
      [0.36, 0.5, 0.27],
      2,
      "",
      "OD280/OD315 of diluted wines",
    ),
    f("proline", [1116, 520, 630], [221, 158, 115], 0, "mg/L", "Proline"),
  ],
};

export const BUILTIN_DATASETS: Record<string, DatasetDef> = {
  iris: IRIS,
  breast_cancer: BREAST_CANCER,
  wine: WINE,
};

// --- distribution helpers --------------------------------------------------

/** Overall (mixture) mean and SD of a feature across classes. */
export function overallStats(def: DatasetDef, feat: FeatureDef): { mean: number; sd: number } {
  let mean = 0;
  def.priors.forEach((p, c) => (mean += p * feat.means[c]!));
  let variance = 0;
  def.priors.forEach((p, c) => {
    variance += p * (feat.sds[c]! ** 2 + (feat.means[c]! - mean) ** 2);
  });
  return { mean, sd: Math.sqrt(variance) };
}

/** Mixture CDF with each class mean shifted by `shiftSd` overall SDs. */
export function mixtureCdf(
  def: DatasetDef,
  feat: FeatureDef,
  x: number,
  shiftSd = 0,
  spread = 1,
): number {
  const { sd } = overallStats(def, feat);
  let cdf = 0;
  def.priors.forEach((p, c) => {
    const mu = feat.means[c]! + shiftSd * sd;
    cdf += p * normCdf((x - mu) / (feat.sds[c]! * spread));
  });
  return cdf;
}

export function mixtureQuantile(
  def: DatasetDef,
  feat: FeatureDef,
  q: number,
  shiftSd = 0,
  spread = 1,
): number {
  const { mean, sd } = overallStats(def, feat);
  let lo = mean - 8 * sd;
  let hi = mean + 8 * sd;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (mixtureCdf(def, feat, mid, shiftSd, spread) < q) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** Sample one row for a given class, optionally with drift applied to some features. */
export function sampleRow(
  def: DatasetDef,
  rng: Rng,
  classIndex: number,
  drift: Record<string, number> = {},
): Record<string, number> {
  const row: Record<string, number> = {};
  for (const feat of def.features) {
    const shift = drift[feat.name] ?? 0;
    const { sd } = overallStats(def, feat);
    const mu = feat.means[classIndex]! + 2 * shift * sd;
    const v = rng.normal(mu, feat.sds[classIndex]! * (1 + shift * 0.5));
    row[feat.name] = round(Math.max(0, v), feat.digits);
  }
  return row;
}

export function sampleClass(def: DatasetDef, u: number): number {
  let acc = 0;
  for (let c = 0; c < def.priors.length; c++) {
    acc += def.priors[c]!;
    if (u < acc) return c;
  }
  return def.priors.length - 1;
}

/**
 * Gaussian naive Bayes over the per-class statistics. Used by the mock /predict endpoint so the
 * playground responds sensibly to slider changes (petal sizes move iris between species, etc.).
 * Log-likelihoods are tempered for wide datasets so probabilities stay realistic, not 1.000.
 */
export function predictProba(def: DatasetDef, features: Record<string, number>): number[] {
  const temperature = Math.max(1, Math.sqrt(def.features.length) / 1.6);
  const logits = def.classNames.map((_, c) => {
    let lp = Math.log(def.priors[c]!);
    for (const feat of def.features) {
      const x = features[feat.name];
      if (x === undefined || Number.isNaN(x)) continue;
      const sd = feat.sds[c]!;
      const z = (x - feat.means[c]!) / sd;
      lp += -0.5 * z * z - Math.log(sd);
    }
    return lp / temperature;
  });
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}
