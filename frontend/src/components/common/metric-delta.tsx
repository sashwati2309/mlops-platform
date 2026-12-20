import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { formatDeltaPp, formatSigned } from "@/lib/format";
import { cn, isLowerBetter } from "@/lib/utils";

/** Signed delta with direction-aware colour (green = better, even for lower-is-better metrics). */
export function MetricDelta({
  metric,
  delta,
  className,
  threshold = 1e-6,
}: {
  metric: string;
  delta: number | null | undefined;
  className?: string;
  threshold?: number;
}) {
  if (delta === null || delta === undefined || Number.isNaN(delta)) {
    return <span className={cn("text-muted-foreground", className)}>—</span>;
  }
  const flat = Math.abs(delta) < threshold;
  const better = isLowerBetter(metric) ? delta < 0 : delta > 0;
  const Icon = flat ? Minus : delta > 0 ? ArrowUpRight : ArrowDownRight;
  const ratioMetric = !metric.includes("loss") && !metric.includes("error");
  return (
    <span
      className={cn(
        "tabular inline-flex items-center gap-0.5 text-xs font-medium",
        flat ? "text-muted-foreground" : better ? "text-success" : "text-danger",
        className,
      )}
    >
      <Icon className="size-3.5" aria-hidden />
      {ratioMetric ? formatDeltaPp(delta) : formatSigned(delta)}
      <span className="sr-only">{flat ? "(no change)" : better ? "(better)" : "(worse)"}</span>
    </span>
  );
}
