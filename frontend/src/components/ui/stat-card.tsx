import { ArrowDownRight, ArrowUpRight, Minus, type LucideIcon } from "lucide-react";
import { Sparkline } from "@/components/charts/sparkline";
import { cn } from "@/lib/utils";
import { Card } from "./card";
import { Skeleton } from "./skeleton";
import { Tooltip } from "./tooltip";

export interface StatDelta {
  /** Display text, e.g. "+12.4%" or "−0.8 pp". */
  label: string;
  /** Direction of the change in the underlying value. */
  direction: "up" | "down" | "flat";
  /** Whether that direction is good news (drives colour). */
  positive?: boolean;
  hint?: string;
}

export function StatCard({
  label,
  value,
  icon: Icon,
  delta,
  spark,
  sparkColor,
  footnote,
  loading,
  className,
}: {
  label: string;
  value: React.ReactNode;
  icon?: LucideIcon;
  delta?: StatDelta;
  spark?: number[];
  sparkColor?: string;
  footnote?: React.ReactNode;
  loading?: boolean;
  className?: string;
}) {
  if (loading) {
    return (
      <Card className={cn("p-4", className)}>
        <Skeleton className="h-3.5 w-24" />
        <Skeleton className="mt-3 h-7 w-20" />
        <Skeleton className="mt-4 h-8 w-full" />
      </Card>
    );
  }
  const DeltaIcon =
    delta?.direction === "up" ? ArrowUpRight : delta?.direction === "down" ? ArrowDownRight : Minus;
  const tone =
    !delta || delta.direction === "flat"
      ? "text-muted-foreground"
      : delta.positive
        ? "text-success"
        : "text-danger";
  return (
    <Card
      className={cn(
        "group relative overflow-hidden p-4 transition-colors hover:border-border-strong",
        className,
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <p className="text-[13px] font-medium text-muted-foreground">{label}</p>
        {Icon && <Icon className="size-4 text-muted-foreground/70" aria-hidden />}
      </div>
      <div className="mt-2 flex items-baseline gap-2">
        <p className="tabular text-2xl font-semibold tracking-tight">{value}</p>
        {delta && (
          <Tooltip content={delta.hint}>
            <span
              className={cn("tabular inline-flex items-center gap-0.5 text-xs font-medium", tone)}
            >
              <DeltaIcon className="size-3.5" aria-hidden />
              {delta.label}
            </span>
          </Tooltip>
        )}
      </div>
      {spark && spark.length > 1 ? (
        <Sparkline data={spark} color={sparkColor} className="mt-3" height={34} />
      ) : (
        <div className="mt-3 h-[34px]" />
      )}
      {footnote && <p className="mt-2 text-xs text-muted-foreground">{footnote}</p>}
    </Card>
  );
}
