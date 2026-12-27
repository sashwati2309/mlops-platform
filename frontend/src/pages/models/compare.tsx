import { GitCompareArrows } from "lucide-react";
import { Link, useParams, useSearchParams } from "react-router";
import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { Legend, SERIES } from "@/components/charts/chart-kit";
import { ImportanceBars } from "@/components/charts/importance-bars";
import { MetricDelta } from "@/components/common/metric-delta";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useCompare, useModel, useVersions } from "@/lib/api/hooks";
import type { ModelVersion, ModelVersionDetail } from "@/lib/api/types";
import { formatMetric, humanizeAlgorithm, metricLabel } from "@/lib/format";
import { cn, isLowerBetter } from "@/lib/utils";

const METRICS = [
  "accuracy",
  "f1_macro",
  "precision_macro",
  "recall_macro",
  "roc_auc_ovr",
  "log_loss",
];

/** Minimum column widths (rem) of the metrics table: labels (w-40), each version (value + delta). */
const METRIC_COL_REM = 10;
const VERSION_COL_REM = 10.5;
/** Minimum width per column of the parameters table (names and values are short mono strings). */
const PARAM_COL_REM = 8.5;

function best(metric: string, versions: ModelVersionDetail[]): number | undefined {
  const values = versions.map((v) => v.metrics[metric]).filter((x): x is number => x !== undefined);
  if (!values.length) return undefined;
  return isLowerBetter(metric) ? Math.min(...values) : Math.max(...values);
}

/** Without a selection, compare the champion with the newest other version. */
function defaultPair(versions: ModelVersion[]): number[] {
  const newestFirst = [...versions].sort((a, b) => b.version - a.version);
  const champion = newestFirst.find((v) => v.aliases.includes("champion")) ?? newestFirst[0];
  const other = newestFirst.find((v) => v !== champion);
  return champion && other ? [champion.version, other.version].sort((a, b) => a - b) : [];
}

export default function ComparePage() {
  const { name = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const model = useModel(name);
  const versions = useVersions(name);
  const requested = params.get("versions");
  const selected =
    requested === null
      ? defaultPair(versions.data ?? [])
      : requested
          .split(",")
          .map(Number)
          .filter((n) => Number.isInteger(n) && n > 0)
          .slice(0, 3);
  const compare = useCompare(name, selected);

  const toggle = (v: number) => {
    const next = selected.includes(v)
      ? selected.filter((x) => x !== v)
      : [...selected, v].slice(-3);
    setParams({ versions: next.sort((a, b) => a - b).join(",") }, { replace: true });
  };

  const data = compare.data?.versions ?? [];
  const base = data[0];
  const paramKeys = [...new Set(data.flatMap((v) => Object.keys(v.params)))].sort();

  return (
    <>
      <PageHeader
        eyebrow={
          <Link to={`/models/${name}/versions`} className="hover:text-foreground">
            {model.data?.display_name ?? name}
          </Link>
        }
        title="Compare versions"
        description="Metrics side by side with deltas against the first selected version, parameter differences and feature importance."
      />

      <Card className="mb-4 p-4">
        <p className="mb-3 text-[13px] font-medium">
          Versions <span className="font-normal text-muted-foreground">· pick 2–3</span>
        </p>
        <div className="flex flex-wrap gap-2">
          {(versions.data ?? []).map((v) => {
            const on = selected.includes(v.version);
            return (
              <label
                key={v.version}
                className={cn(
                  "flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-[13px] transition-colors",
                  on ? "border-primary bg-brand-soft" : "border-border hover:border-border-strong",
                )}
              >
                <Checkbox
                  checked={on}
                  onCheckedChange={() => toggle(v.version)}
                  aria-label={`Compare v${v.version}`}
                />
                <span className="font-mono font-medium">v{v.version}</span>
                <span className="text-muted-foreground">{humanizeAlgorithm(v.algorithm)}</span>
                {v.aliases.includes("champion") && <StatusBadge status="champion" />}
              </label>
            );
          })}
        </div>
      </Card>

      {selected.length < 2 ? (
        <Card>
          <EmptyState
            icon={GitCompareArrows}
            title="Select at least two versions"
            description="Pick versions above to compare their metrics, parameters and feature importance."
          />
        </Card>
      ) : compare.isError ? (
        <ErrorState error={compare.error} onRetry={() => compare.refetch()} />
      ) : compare.isPending ? (
        <Skeleton className="h-96 rounded-xl" />
      ) : (
        <div className="space-y-4">
          <Card className="overflow-hidden">
            <CardHeader>
              <div>
                <CardTitle>Metrics</CardTitle>
                <CardDescription>
                  Best value per row is highlighted; deltas are relative to v{base?.version} and
                  colour-coded by whether they are better or worse.
                </CardDescription>
              </div>
            </CardHeader>
            {/* Fixed layout: the metric column keeps its width and the version columns share the
                rest equally; on narrow screens the table scrolls inside its card instead of
                squeezing labels onto several lines. */}
            <TableContainer>
              <Table
                className="table-fixed"
                style={{ minWidth: `${METRIC_COL_REM + data.length * VERSION_COL_REM}rem` }}
              >
                <colgroup>
                  <col className="w-40 lg:w-56" />
                  {data.map((v) => (
                    <col key={v.version} />
                  ))}
                </colgroup>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Metric</TableHead>
                    {data.map((v, i) => (
                      <TableHead key={v.version} className="text-right">
                        <span className="mr-[5.5rem] inline-flex items-center gap-1.5">
                          <span
                            aria-hidden
                            className="size-2 rounded-[3px]"
                            style={{ background: SERIES[i] }}
                          />
                          <span className="font-mono text-foreground">v{v.version}</span>
                        </span>
                      </TableHead>
                    ))}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {METRICS.map((m) => {
                    const top = best(m, data);
                    return (
                      <TableRow key={m}>
                        <TableCell className="whitespace-nowrap text-muted-foreground">
                          {metricLabel(m)}
                        </TableCell>
                        {data.map((v, i) => {
                          const val = v.metrics[m];
                          return (
                            <TableCell key={v.version} className="text-right whitespace-nowrap">
                              <span
                                className={cn(
                                  "tabular font-medium",
                                  val === top && data.length > 1 && "text-success",
                                )}
                              >
                                {formatMetric(m, val)}
                              </span>
                              {i === 0 && <span aria-hidden className="ml-2 inline-block w-20" />}
                              {i > 0 && base && (
                                <span className="ml-2 inline-block w-20 text-left">
                                  <MetricDelta
                                    metric={m}
                                    delta={
                                      val !== undefined && base.metrics[m] !== undefined
                                        ? val - base.metrics[m]!
                                        : null
                                    }
                                  />
                                </span>
                              )}
                            </TableCell>
                          );
                        })}
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </TableContainer>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card className="overflow-hidden">
              <CardHeader>
                <div>
                  <CardTitle>Parameters</CardTitle>
                  <CardDescription>Rows that differ are highlighted</CardDescription>
                </div>
              </CardHeader>
              <TableContainer>
                <Table style={{ minWidth: `${PARAM_COL_REM * (data.length + 1)}rem` }}>
                  <TableHeader>
                    <TableRow className="hover:bg-transparent">
                      <TableHead>Parameter</TableHead>
                      {data.map((v) => (
                        <TableHead key={v.version} className="text-right font-mono">
                          v{v.version}
                        </TableHead>
                      ))}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {paramKeys.map((k) => {
                      const vals = data.map((v) => v.params[k] ?? "—");
                      const differs = new Set(vals).size > 1;
                      return (
                        <TableRow key={k} className={cn(differs && "bg-warning-soft/40")}>
                          <TableCell className="h-9 font-mono text-xs whitespace-nowrap text-muted-foreground">
                            {differs && <span className="sr-only">Differs: </span>}
                            {k}
                          </TableCell>
                          {vals.map((val, i) => (
                            <TableCell
                              key={i}
                              className={cn(
                                "h-9 text-right font-mono text-xs",
                                differs && "font-semibold text-foreground",
                              )}
                            >
                              {val}
                            </TableCell>
                          ))}
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </TableContainer>
            </Card>
            <Card>
              <CardHeader>
                <div>
                  <CardTitle>Feature importance</CardTitle>
                  <CardDescription>
                    Top features of v{base?.version}, with the same features for the others
                  </CardDescription>
                </div>
              </CardHeader>
              <CardContent>
                <Legend
                  className="mb-4"
                  items={data.map((v, i) => ({ label: `v${v.version}`, color: SERIES[i]! }))}
                />
                <ImportanceBars
                  series={data.map((v) => ({
                    label: `v${v.version}`,
                    values: v.feature_importance,
                  }))}
                  limit={10}
                />
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Confusion matrices</CardTitle>
                <CardDescription>Each on its own held-out split</CardDescription>
              </div>
            </CardHeader>
            <CardContent
              className={cn("grid gap-6", data.length === 3 ? "xl:grid-cols-3" : "lg:grid-cols-2")}
            >
              {data.map((v) => (
                <div key={v.version}>
                  <p className="mb-2 text-center font-mono text-xs text-muted-foreground">
                    v{v.version}
                  </p>
                  <ConfusionMatrix matrix={v.confusion_matrix} classNames={v.class_names} />
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      )}
    </>
  );
}
