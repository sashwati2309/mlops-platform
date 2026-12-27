import { useState } from "react";
import { Button } from "@/components/ui/button";
import { formatDeltaPp } from "@/lib/format";
import { cn } from "@/lib/utils";

const SHOWN = 8;

/**
 * Signed bars around a shared zero line: how far each input moved a probability. Every bar carries
 * its signed value as text, so the direction never depends on colour.
 */
export function ContributionBars({
  items,
}: {
  items: { feature: string; value: number; contribution: number }[];
}) {
  const [all, setAll] = useState(false);
  // One hidden row would take as much space as the row that sums it up.
  const cut = all || items.length <= SHOWN + 1 ? items.length : SHOWN;
  const rest = items.slice(cut);
  const rows = items.slice(0, cut).map((i) => ({
    key: i.feature,
    label: `${i.feature} = ${i.value}`,
    contribution: i.contribution,
  }));
  if (rest.length)
    rows.push({
      key: "",
      label: `${rest.length} other inputs together`,
      contribution: rest.reduce((sum, i) => sum + i.contribution, 0),
    });
  const min = Math.min(0, ...rows.map((r) => r.contribution));
  const max = Math.max(0, ...rows.map((r) => r.contribution));
  const span = max - min || 1;
  const zero = (-min / span) * 100;
  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <LegendKey up>Raises the probability</LegendKey>
        <LegendKey>Lowers it</LegendKey>
      </div>
      <ul className="space-y-2" aria-label="Effect of each input">
        {rows.map(({ key, label, contribution }) => {
          const up = contribution >= 0;
          return (
            <li key={key}>
              <div className="flex items-baseline justify-between gap-3 text-xs">
                <span
                  className={cn("min-w-0 truncate", key && "font-mono text-[11px]")}
                  title={label}
                >
                  {label}
                </span>
                <span className="tabular shrink-0">{formatDeltaPp(contribution)}</span>
              </div>
              <div className="relative mt-1 h-2.5" aria-hidden>
                <div
                  className="absolute -inset-y-0.5 w-px bg-[var(--chart-axis)]"
                  style={{ left: `${zero}%` }}
                />
                <div
                  className={cn(
                    "absolute h-full",
                    up ? "rounded-r-[4px] bg-chart-1" : "rounded-l-[4px] bg-chart-2",
                  )}
                  style={{
                    left: `${up ? zero : zero + (contribution / span) * 100}%`,
                    width: `${(Math.abs(contribution) / span) * 100}%`,
                  }}
                />
              </div>
            </li>
          );
        })}
      </ul>
      {(rest.length > 0 || all) && (
        <Button size="xs" variant="ghost" className="mt-2" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${items.length} inputs`}
        </Button>
      )}
    </div>
  );
}

function LegendKey({ up, children }: { up?: boolean; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={cn("size-2.5 rounded-[3px]", up ? "bg-chart-1" : "bg-chart-2")} />
      {children}
    </span>
  );
}
