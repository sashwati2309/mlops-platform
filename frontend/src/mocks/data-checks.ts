/**
 * The four data checks of `core/data_checks.py`, for the mock API: rows against a reference
 * profile. Same thresholds, messages and report shape as the backend.
 */
import type * as T from "@/lib/api/types";

export const THRESHOLDS = {
  max_missing_share: 0.05,
  max_out_of_range_share: 0.01,
  range_margin: 0.1,
};

const LABELS: Record<T.DataCheckKey, string> = {
  missing_values: "Missing values",
  types: "Types",
  ranges: "Ranges",
  new_categories: "New categories",
};

type Row = Record<string, number | string | null | undefined>;

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const r6 = (x: number) => Math.round(x * 1e6) / 1e6;

function check(
  key: T.DataCheckKey,
  issues: T.DataCheckIssue[],
  details: Record<string, unknown> = {},
): T.DataCheck {
  return {
    key,
    label: LABELS[key],
    passed: issues.length === 0,
    n_issues: issues.length,
    issues: issues.slice(0, 50),
    details,
  };
}

function isEmpty(v: unknown): boolean {
  return v === null || v === undefined || (typeof v === "string" && !v.trim());
}

function asNumber(v: unknown): number | null {
  if (isEmpty(v)) return null;
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : null;
}

export function runDataChecks(input: {
  rows: Row[];
  features: string[];
  target: string;
  classNames: string[];
  reference: T.DatasetProfile | null;
  policy: T.DataCheckPolicy;
  facts: Partial<T.DataCheckReport> &
    Pick<T.DataCheckReport, "source" | "n_reference_rows" | "n_production_rows">;
}): T.DataCheckReport {
  const { rows, features, target, classNames, reference } = input;
  const n = rows.length;
  const refRows = reference?.n_rows ?? 0;

  const missing: T.DataCheckIssue[] = [];
  const shares: Record<string, number> = {};
  const types: T.DataCheckIssue[] = [];
  const ranges: T.DataCheckIssue[] = [];
  const bounds: Record<string, unknown> = {};
  for (const name of features) {
    const values = rows.map((r) => r[name]);
    if (n && values.every((v) => v === undefined)) {
      missing.push({
        message: `The column ${name} is missing`,
        feature: name,
        value: 1,
        limit: null,
      });
      shares[name] = 1;
      continue;
    }
    const empty = values.filter(isEmpty).length;
    const share = n ? empty / n : 0;
    shares[name] = r6(share);
    const refShare = refRows ? (reference?.features[name]?.missing ?? 0) / refRows : 0;
    const limit = Math.min(1, refShare + THRESHOLDS.max_missing_share);
    if (share > limit + 1e-12)
      missing.push({
        message: `${pct(share)} of ${name} is empty (the reference has ${pct(refShare)})`,
        feature: name,
        value: r6(share),
        limit: r6(limit),
      });

    const bad = values.filter((v) => !isEmpty(v) && asNumber(v) === null);
    if (bad.length) {
      const examples = [...new Set(bad.map((v) => String(v).slice(0, 40)))].sort().slice(0, 3);
      types.push({
        message: `${bad.length} value(s) of ${name} are not numbers, for example ${examples.map((e) => `'${e}'`).join(", ")}`,
        feature: name,
        value: bad.length,
        limit: 0,
      });
    }

    const stats = reference?.features[name];
    if (!stats) continue;
    const span = stats.max - stats.min;
    const margin = THRESHOLDS.range_margin * (span > 0 ? span : Math.max(Math.abs(stats.max), 1));
    const low = stats.min - margin;
    const high = stats.max + margin;
    const present = values.map(asNumber).filter((v): v is number => v !== null);
    const outside = present.filter((v) => v < low || v > high).length;
    const outShare = present.length ? outside / present.length : 0;
    bounds[name] = {
      low: r6(low),
      high: r6(high),
      observed_min: present.length ? Math.min(...present) : null,
      observed_max: present.length ? Math.max(...present) : null,
    };
    if (outside && outShare > THRESHOLDS.max_out_of_range_share + 1e-12)
      ranges.push({
        message: `${outside} value(s) of ${name} (${pct(outShare)}) lie outside ${low.toPrecision(4)} … ${high.toPrecision(4)}`,
        feature: name,
        value: r6(outShare),
        limit: THRESHOLDS.max_out_of_range_share,
      });
  }

  const categories: T.DataCheckIssue[] = [];
  const labelled = rows.map((r) => r[target]).filter((v) => !isEmpty(v));
  if (labelled.length) {
    const known = reference?.target
      ? new Set(
          Object.entries(reference.target)
            .filter(([, c]) => c > 0)
            .map(([k]) => k),
        )
      : null;
    const counts = new Map<string, number>();
    for (const v of labelled) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
    const unknown = [...counts].filter(([k]) => !classNames.includes(k)).sort();
    const unseen = [...counts].filter(([k]) => classNames.includes(k) && known && !known.has(k));
    for (const [label, c] of unknown)
      categories.push({
        message: `${c} row(s) are labelled '${label}', which is not a class of this model`,
        feature: null,
        value: c,
        limit: null,
      });
    for (const [label, c] of unseen.sort())
      categories.push({
        message: `${c} row(s) are labelled '${label}', a class the reference has no rows of`,
        feature: null,
        value: c,
        limit: null,
      });
  }

  const checks = [
    check("missing_values", missing, { shares }),
    check("types", types),
    check("ranges", ranges, { bounds }),
    check("new_categories", categories, { checked: labelled.length > 0 }),
  ];
  const failing = checks.filter((c) => !c.passed);
  const nIssues = checks.reduce((a, c) => a + c.n_issues, 0);
  return {
    status: !failing.length ? "passed" : input.policy === "block" ? "failed" : "warning",
    policy: input.policy,
    summary: failing.length
      ? `${nIssues} ${nIssues === 1 ? "problem" : "problems"} found (${failing.map((c) => c.label.toLowerCase()).join(", ")}).`
      : "All data checks passed.",
    n_issues: nIssues,
    checked_at: new Date().toISOString(),
    job_id: null,
    model_name: null,
    dataset_id: null,
    reference_dataset_id: null,
    n_rows: n,
    thresholds: { ...THRESHOLDS },
    ...input.facts,
    checks,
  };
}
