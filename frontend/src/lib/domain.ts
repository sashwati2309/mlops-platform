/** Static domain metadata shared by forms (create model, launch job). */

export const BUILTIN_DATASETS = [
  { value: "iris", label: "Iris flowers", detail: "150 rows · 4 features · 3 classes" },
  {
    value: "breast_cancer",
    label: "Breast cancer (Wisconsin)",
    detail: "569 rows · 30 features · 2 classes",
  },
  { value: "wine", label: "Wine cultivars", detail: "178 rows · 13 features · 3 classes" },
] as const;

export const ALGORITHMS = [
  { value: "random_forest", label: "Random forest" },
  { value: "gradient_boosting", label: "Gradient boosting" },
  { value: "logistic_regression", label: "Logistic regression" },
] as const;

/** "Fraud Scoring!" → "fraud-scoring" (valid model name). */
export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
}
