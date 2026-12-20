import type { TooltipContentProps } from "recharts";
import type { NameType, ValueType } from "recharts/types/component/DefaultTooltipContent";
import { cn } from "@/lib/utils";

/** Shared Recharts styling so every chart reads as one system in both themes. */
export const axisProps = {
  tick: { fill: "var(--chart-axis)", fontSize: 11 },
  tickLine: false,
  axisLine: false,
  tickMargin: 8,
} as const;

export const gridProps = {
  stroke: "var(--chart-grid)",
  strokeDasharray: "0",
  vertical: false,
} as const;

export const SERIES = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "var(--chart-6)",
];

export interface TooltipRow {
  label: string;
  value: string;
  color?: string;
}

/** Card-styled tooltip body; pass rows already formatted. */
export function TooltipCard({
  title,
  rows,
  className,
}: {
  title?: React.ReactNode;
  rows: TooltipRow[];
  className?: string;
}) {
  return (
    <div
      className={cn(
        "min-w-36 rounded-lg border border-border-strong bg-popover px-3 py-2 text-xs shadow-lg",
        className,
      )}
    >
      {title && <p className="mb-1.5 font-medium text-foreground">{title}</p>}
      <div className="space-y-1">
        {rows.map((r) => (
          <div key={r.label} className="flex items-center gap-2">
            {r.color && (
              <span
                aria-hidden
                className="size-2 shrink-0 rounded-[3px]"
                style={{ background: r.color }}
              />
            )}
            <span className="text-muted-foreground">{r.label}</span>
            <span className="tabular ml-auto pl-3 font-medium text-foreground">{r.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

type Formatter = (value: number, name: string) => string;

/** Generic Recharts tooltip adapter. */
export function makeTooltip(opts: {
  title?: (label: unknown) => React.ReactNode;
  format?: Formatter;
  names?: Record<string, string>;
}) {
  return function ChartTooltip({
    active,
    payload,
    label,
  }: TooltipContentProps<ValueType, NameType>) {
    if (!active || !payload?.length) return null;
    return (
      <TooltipCard
        title={opts.title ? opts.title(label) : String(label ?? "")}
        rows={payload.map((p) => ({
          label: opts.names?.[String(p.dataKey)] ?? String(p.name ?? p.dataKey),
          value: opts.format ? opts.format(Number(p.value), String(p.dataKey)) : String(p.value),
          color: (p.color ?? p.stroke ?? p.fill) as string | undefined,
        }))}
      />
    );
  };
}

export function Legend({
  items,
  className,
}: {
  items: { label: string; color: string; dashed?: boolean }[];
  className?: string;
}) {
  return (
    <ul
      className={cn(
        "flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground",
        className,
      )}
    >
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-1.5">
          {i.dashed ? (
            <span
              aria-hidden
              className="h-0 w-3 border-t-2 border-dashed"
              style={{ borderColor: i.color }}
            />
          ) : (
            <span aria-hidden className="size-2 rounded-[3px]" style={{ background: i.color }} />
          )}
          {i.label}
        </li>
      ))}
    </ul>
  );
}

/** Fixed-height wrapper; Recharts' ResponsiveContainer needs a sized parent. */
export function ChartFrame({
  height = 240,
  className,
  children,
  label,
}: {
  height?: number;
  className?: string;
  children: React.ReactNode;
  label: string;
}) {
  return (
    <div role="img" aria-label={label} className={cn("w-full", className)} style={{ height }}>
      {children}
    </div>
  );
}
