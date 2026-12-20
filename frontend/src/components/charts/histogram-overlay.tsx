import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { niceScale } from "@/lib/utils";
import { axisProps, ChartFrame, gridProps, makeTooltip } from "./chart-kit";

function fmtEdge(v: number): string {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}

/** Reference vs current distributions as grouped bars per bin (proportions). */
export function HistogramOverlay({
  edges,
  reference,
  current,
  height = 160,
  labels = { reference: "Reference", current: "Current" },
  categories,
}: {
  edges: number[];
  reference: number[];
  current: number[];
  height?: number;
  labels?: { reference: string; current: string };
  categories?: string[];
}) {
  const data = reference.map((r, i) => ({
    bin: categories ? categories[i] : `${fmtEdge(edges[i]!)}–${fmtEdge(edges[i + 1]!)}`,
    short: categories ? categories[i] : fmtEdge(((edges[i] ?? 0) + (edges[i + 1] ?? 0)) / 2),
    reference: r,
    current: current[i] ?? 0,
  }));
  return (
    <ChartFrame height={height} label={`${labels.reference} versus ${labels.current} distribution`}>
      <ResponsiveContainer>
        <BarChart
          data={data}
          barGap={1}
          barCategoryGap="18%"
          margin={{ top: 4, right: 12, left: 0, bottom: 0 }}
        >
          <CartesianGrid {...gridProps} />
          <XAxis
            dataKey="short"
            interval="preserveStartEnd"
            minTickGap={14}
            {...axisProps}
            tick={{ ...axisProps.tick, fontSize: 10 }}
          />
          <YAxis
            {...niceScale([0, ...reference, ...current], 4)}
            interval={0}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            {...axisProps}
            tick={{ ...axisProps.tick, fontSize: 10 }}
            width={44}
          />
          <Tooltip
            cursor={{ fill: "var(--accent)", opacity: 0.6 }}
            content={makeTooltip({
              title: (l) => {
                const d = data.find((x) => x.short === l);
                return d?.bin ?? String(l);
              },
              names: { reference: labels.reference, current: labels.current },
              format: (v) => `${(v * 100).toFixed(1)}%`,
            })}
          />
          <Bar
            dataKey="reference"
            fill="var(--chart-6)"
            fillOpacity={0.55}
            radius={[3, 3, 0, 0]}
            isAnimationActive={false}
          />
          <Bar
            dataKey="current"
            fill="var(--chart-2)"
            radius={[3, 3, 0, 0]}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
