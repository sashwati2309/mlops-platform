import { useState } from "react";
import { cn } from "@/lib/utils";

export interface HeatmapProps {
  rows: string[];
  columns: string[];
  /** values[row][col]; null = no data. */
  values: (number | null)[][];
  /** Value mapped to the darkest step. Larger values are clipped. */
  max: number;
  formatValue: (v: number) => string;
  formatColumn?: (c: string) => string;
  /** Column labels shown along the bottom: every nth. */
  columnLabelEvery?: number;
  /** Optional threshold — cells at/above it get an outline. */
  threshold?: number;
  onCellClick?: (row: number, col: number) => void;
  label: string;
  rowLabelWidth?: number;
}

/** Sequential single-hue heatmap: near-surface → brand violet, with a hover readout. */
export function Heatmap({
  rows,
  columns,
  values,
  max,
  formatValue,
  formatColumn = (c) => c,
  columnLabelEvery = 4,
  threshold,
  onCellClick,
  label,
  rowLabelWidth = 150,
}: HeatmapProps) {
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);
  const hv = hover ? values[hover.r]?.[hover.c] : null;
  return (
    <div className="w-full">
      <div className="mb-2 flex h-5 items-center text-xs text-muted-foreground" aria-live="polite">
        {hover && hv !== null && hv !== undefined ? (
          <span>
            <span className="font-mono text-foreground">{rows[hover.r]}</span> ·{" "}
            {formatColumn(columns[hover.c]!)} ·{" "}
            <span className="tabular font-medium text-foreground">{formatValue(hv)}</span>
          </span>
        ) : (
          <span>Hover a cell for details</span>
        )}
      </div>
      <div role="img" aria-label={label} className="overflow-x-auto">
        <div
          className="grid min-w-[560px] gap-y-[3px]"
          style={{ gridTemplateColumns: `${rowLabelWidth}px 1fr` }}
        >
          {rows.map((row, r) => (
            <div key={row} className="contents">
              <div
                className="truncate pr-3 text-right font-mono text-[11px] leading-[18px] text-muted-foreground"
                title={row}
              >
                {row}
              </div>
              <div
                className="grid gap-[2px]"
                style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0, 1fr))` }}
              >
                {columns.map((col, c) => {
                  const v = values[r]?.[c];
                  const t = v === null || v === undefined ? 0 : Math.min(1, v / max);
                  const hot =
                    threshold !== undefined && v !== null && v !== undefined && v >= threshold;
                  return (
                    <button
                      type="button"
                      key={col}
                      tabIndex={-1}
                      aria-hidden
                      onMouseEnter={() => setHover({ r, c })}
                      onMouseLeave={() => setHover(null)}
                      onClick={onCellClick ? () => onCellClick(r, c) : undefined}
                      className={cn(
                        "h-[18px] rounded-[3px] transition-[transform,box-shadow] hover:z-10 hover:scale-125 hover:shadow-md",
                        hot && "ring-1 ring-danger/70 ring-inset",
                        onCellClick ? "cursor-pointer" : "cursor-default",
                      )}
                      style={{
                        background:
                          v === null || v === undefined
                            ? "var(--muted)"
                            : `color-mix(in oklch, var(--seq-high) ${Math.round(6 + t * 94)}%, var(--seq-low))`,
                      }}
                    />
                  );
                })}
              </div>
            </div>
          ))}
          <div />
          <div
            className="mt-1.5 grid gap-[2px]"
            style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0, 1fr))` }}
          >
            {columns.map((col, c) => (
              <span
                key={col}
                className="overflow-visible text-[10px] whitespace-nowrap text-muted-foreground"
              >
                {c % columnLabelEvery === 0 ? formatColumn(col) : ""}
              </span>
            ))}
          </div>
        </div>
      </div>
      <div className="mt-3 flex items-center gap-2 text-[11px] text-muted-foreground">
        <span>0</span>
        <span
          aria-hidden
          className="h-2 w-32 rounded-full"
          style={{
            background:
              "linear-gradient(to right, color-mix(in oklch, var(--seq-high) 6%, var(--seq-low)), var(--seq-high))",
          }}
        />
        <span>
          {formatValue(max)}
          {"+"}
        </span>
        {threshold !== undefined && (
          <span className="ml-3 flex items-center gap-1.5">
            <span aria-hidden className="size-2.5 rounded-[3px] ring-1 ring-danger/70 ring-inset" />{" "}
            above threshold ({formatValue(threshold)})
          </span>
        )}
      </div>
    </div>
  );
}
