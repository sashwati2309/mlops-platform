import { Trophy } from "lucide-react";
import { Link } from "react-router";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useFeature } from "@/lib/api/hooks";
import type { TuningResult, TuningTrial } from "@/lib/api/types";
import { formatDuration, formatMetric, humanizeAlgorithm, metricLabel } from "@/lib/format";
import { cn } from "@/lib/utils";

const SECONDARY = ["log_loss", "roc_auc_ovr", "f1_macro"];

function settings(trial: TuningTrial): string {
  const entries = Object.entries(trial.hyperparams);
  if (!entries.length) return "Defaults";
  return entries.map(([k, v]) => `${k}=${v === null ? "None" : String(v)}`).join(", ");
}

/** Finished: winners first. Running: in the order the trials ran. */
export function orderTrials(tuning: TuningResult): TuningTrial[] {
  if (tuning.running) return [...tuning.trials].sort((a, b) => a.index - b.index);
  return [...tuning.trials].sort(
    (a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity) || a.index - b.index,
  );
}

/** The leaderboard of a tune job: every trial, scored on validation rows. */
export function TuningLeaderboard({
  tuning,
  modelName,
  version,
}: {
  tuning: TuningResult;
  modelName: string;
  version?: number;
}) {
  const experiments = useFeature("experiments") !== false;
  const metric = tuning.metric;
  const extra = SECONDARY.filter(
    (m) => m !== metric && tuning.trials.some((t) => t.metrics[m] !== undefined),
  ).slice(0, 2);
  const trials = orderTrials(tuning);
  const best = tuning.trials.find((t) => t.index === tuning.best_index);
  const total = tuning.n_trials;

  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <div className="min-w-0">
          <CardTitle className="flex flex-wrap items-center gap-2">
            Leaderboard
            {tuning.running ? (
              <Badge variant="info" dot pulse>
                {tuning.trials.length} of {total} trials
              </Badge>
            ) : (
              <Badge variant="neutral">{total} trials</Badge>
            )}
          </CardTitle>
          <CardDescription>
            Ranked by {metricLabel(metric).toLowerCase()} on validation rows, within the policy's
            guardrails. {tuning.search === "grid" ? "Grid" : "Random"} search, seed {tuning.seed}.
          </CardDescription>
        </div>
      </CardHeader>
      {best && !tuning.running && (
        <CardContent className="pt-0">
          <p className="flex flex-wrap items-center gap-1.5 text-[13px]">
            <Trophy className="size-4 text-brand" aria-hidden />
            <span>
              Best: <strong>{humanizeAlgorithm(best.algorithm)}</strong> with{" "}
              {settings(best).toLowerCase() === "defaults"
                ? "its default settings"
                : settings(best)}
              , {metricLabel(metric).toLowerCase()} {formatMetric(metric, best.metrics[metric])}.
            </span>
            {version !== undefined && (
              <span>
                Trained again on all training rows as{" "}
                <Link
                  to={`/models/${modelName}/versions/${version}`}
                  className="text-brand hover:underline"
                >
                  v{version}
                </Link>
                .
              </span>
            )}
          </p>
          {(tuning.notes ?? []).map((n) => (
            <p key={n} className="mt-1 text-xs text-muted-foreground">
              {n}
            </p>
          ))}
          {tuning.budget_exhausted && (
            <p className="mt-1 text-xs text-warning">
              The time budget ran out: {tuning.n_skipped} trial(s) did not run.
            </p>
          )}
        </CardContent>
      )}
      <TableContainer>
        <Table aria-label="Tuning trials">
          <TableHeader>
            <TableRow>
              <TableHead className="w-14">Rank</TableHead>
              <TableHead>Algorithm and settings</TableHead>
              <TableHead className="text-right">{metricLabel(metric)}</TableHead>
              {extra.map((m) => (
                <TableHead key={m} className="hidden text-right md:table-cell">
                  {metricLabel(m)}
                </TableHead>
              ))}
              <TableHead className="hidden text-right sm:table-cell">Fit</TableHead>
              <TableHead className="hidden lg:table-cell">MLflow run</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {trials.map((t) => {
              const winner = !tuning.running && t.index === tuning.best_index;
              return (
                <TableRow key={t.index} className={cn(winner && "bg-brand-soft/40")}>
                  <TableCell className="tabular">
                    {winner ? (
                      <span className="inline-flex items-center gap-1 font-semibold text-brand">
                        <Trophy className="size-3.5" aria-hidden />1
                        <span className="sr-only"> (best)</span>
                      </span>
                    ) : (
                      (t.rank ?? "—")
                    )}
                  </TableCell>
                  <TableCell className="max-w-[28rem]">
                    <p className="font-medium">
                      {humanizeAlgorithm(t.algorithm)}{" "}
                      <span className="font-normal text-muted-foreground">
                        · trial {t.index + 1}
                      </span>
                    </p>
                    <p
                      className="truncate font-mono text-xs text-muted-foreground"
                      title={settings(t)}
                    >
                      {settings(t)}
                    </p>
                    {t.status !== "ok" && (
                      <p className="text-xs">
                        <Badge variant={t.status === "failed" ? "danger" : "neutral"}>
                          {t.status === "failed" ? "Failed" : "Skipped"}
                        </Badge>{" "}
                        <span className="text-muted-foreground">{t.error}</span>
                      </p>
                    )}
                    {t.status === "ok" && !t.eligible && !tuning.running && (
                      <p className="text-xs text-muted-foreground">Outside a guardrail</p>
                    )}
                  </TableCell>
                  <TableCell className="tabular text-right font-medium">
                    {formatMetric(metric, t.metrics[metric])}
                  </TableCell>
                  {extra.map((m) => (
                    <TableCell key={m} className="tabular hidden text-right md:table-cell">
                      {formatMetric(m, t.metrics[m])}
                    </TableCell>
                  ))}
                  <TableCell className="tabular hidden text-right text-muted-foreground sm:table-cell">
                    {t.fit_s === null
                      ? "—"
                      : t.fit_s < 1
                        ? `${Math.round(t.fit_s * 1000)} ms`
                        : formatDuration(t.fit_s)}
                  </TableCell>
                  <TableCell className="hidden font-mono text-xs lg:table-cell">
                    {t.run_id ? (
                      experiments ? (
                        <Link to={`/runs/${t.run_id}`} className="text-brand hover:underline">
                          {t.run_id.slice(0, 8)}
                        </Link>
                      ) : (
                        t.run_id.slice(0, 8)
                      )
                    ) : (
                      "—"
                    )}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
    </Card>
  );
}
