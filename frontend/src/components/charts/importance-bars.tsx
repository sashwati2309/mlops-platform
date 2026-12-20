import { SERIES } from "./chart-kit";

/**
 * Horizontal bars of feature importance. With several series (version compare) bars are grouped
 * per feature and coloured by series slot; a single series uses the brand slot.
 */
export function ImportanceBars({
  series,
  limit = 12,
}: {
  series: { label: string; values: Record<string, number> }[];
  limit?: number;
}) {
  const first = series[0]?.values ?? {};
  const features = Object.keys(first)
    .sort((a, b) => (first[b] ?? 0) - (first[a] ?? 0))
    .slice(0, limit);
  const max = Math.max(0.0001, ...series.flatMap((s) => features.map((f) => s.values[f] ?? 0)));
  return (
    <div className="space-y-2.5">
      {features.map((f) => (
        <div
          key={f}
          className="grid grid-cols-[minmax(0,10rem)_1fr] items-center gap-3 sm:grid-cols-[minmax(0,12rem)_1fr]"
        >
          <span
            className="truncate text-right font-mono text-[11px] text-muted-foreground"
            title={f}
          >
            {f}
          </span>
          <div className="space-y-[2px]">
            {series.map((s, i) => {
              const v = s.values[f] ?? 0;
              return (
                <div key={s.label} className="flex items-center gap-2">
                  <div className="h-2.5 flex-1 overflow-hidden rounded-r-[4px] bg-transparent">
                    <div
                      className="h-full rounded-r-[4px] transition-[width] duration-500"
                      style={{
                        width: `${(v / max) * 100}%`,
                        background: series.length === 1 ? "var(--chart-1)" : SERIES[i],
                      }}
                      title={`${s.label}: ${(v * 100).toFixed(1)}%`}
                    />
                  </div>
                  <span className="tabular w-11 shrink-0 text-right text-[11px] text-muted-foreground">
                    {(v * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}
