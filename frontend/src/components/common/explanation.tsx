import { ContributionBars } from "@/components/charts/contribution-bars";
import { ErrorState } from "@/components/common/states";
import { Skeleton } from "@/components/ui/skeleton";
import { useExplanation } from "@/lib/api/hooks";
import type { FeatureValues } from "@/lib/api/types";
import { formatPercent } from "@/lib/format";

/** "Why this prediction?" for one row, answered by the version that made the prediction. */
export function Explanation({
  model,
  version,
  instance,
}: {
  model: string;
  version: number;
  instance: FeatureValues;
}) {
  const q = useExplanation(model, { instance, version });
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} back={null} />;
  if (q.isPending)
    return (
      <div className="space-y-3" role="status" aria-label="Working out the explanation">
        <Skeleton className="h-10" />
        <Skeleton className="h-40" />
      </div>
    );
  const e = q.data;
  return (
    <div className="space-y-4">
      <p className="text-[13px]">
        A typical row has a {formatPercent(e.base_value)} probability of{" "}
        <span className="font-mono text-xs font-semibold">{e.prediction}</span>, this row has{" "}
        {formatPercent(e.value)}. The inputs make up the difference:
      </p>
      <ContributionBars items={e.contributions} />
      <p className="text-xs text-muted-foreground">
        An estimate from swapping inputs with those of {e.n_samples} reference rows. It shows what
        moved the model, not what causes the outcome, and inputs that change together share the
        credit.
      </p>
    </div>
  );
}
