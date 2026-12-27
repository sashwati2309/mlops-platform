import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PerformancePoint } from "@/lib/api/types";
import { formatDate, formatNumber, formatPercent } from "@/lib/format";
import { axisProps, ChartFrame, gridProps, Legend, TooltipCard } from "./chart-kit";

/**
 * Daily live accuracy (from ground-truth feedback) with the champion's offline accuracy as a
 * reference line and, when accuracy alerts are on, the threshold below which they react.
 */
export function AccuracyChart({
  data,
  offline,
  threshold,
  height = 220,
}: {
  data: PerformancePoint[];
  offline?: number | null;
  threshold?: number | null;
  height?: number;
}) {
  const values = data.map((d) => d.accuracy).filter((v): v is number => v !== null);
  const min = Math.min(...values, offline ?? 1, threshold ?? 1);
  // Round the lower bound down to a 5 % (or 10 %) step so ticks land on whole numbers.
  const step = 1 - min > 0.3 ? 0.1 : 0.05;
  const domainMin = Math.max(0, Math.floor((min - 0.01) / step) * step);
  const ticks: number[] = [];
  for (let t = domainMin; t <= 1.0001; t += step) ticks.push(Math.round(t * 100) / 100);
  return (
    <div>
      <ChartFrame height={height} label="Daily live accuracy">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid {...gridProps} />
            <XAxis
              dataKey="ts"
              tickFormatter={(v: string) => formatDate(v, "MMM d")}
              minTickGap={24}
              {...axisProps}
            />
            <YAxis
              domain={[domainMin, 1]}
              ticks={ticks}
              tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
              width={44}
              {...axisProps}
            />
            <Tooltip
              cursor={{ stroke: "var(--border-strong)" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const p = payload[0]!.payload as PerformancePoint;
                return (
                  <TooltipCard
                    title={formatDate(p.ts, "EEE, MMM d")}
                    rows={[
                      {
                        label: "Live accuracy",
                        value: formatPercent(p.accuracy),
                        color: "var(--chart-1)",
                      },
                      { label: "Labelled", value: formatNumber(p.n_labeled) },
                      ...(offline
                        ? [{ label: "Offline (champion)", value: formatPercent(offline) }]
                        : []),
                      ...(threshold
                        ? [{ label: "Alert threshold", value: formatPercent(threshold) }]
                        : []),
                    ]}
                  />
                );
              }}
            />
            {offline ? (
              <ReferenceLine
                y={offline}
                stroke="var(--muted-foreground)"
                strokeDasharray="4 4"
                strokeOpacity={0.7}
              />
            ) : null}
            {threshold ? (
              <ReferenceLine
                y={threshold}
                stroke="var(--danger)"
                strokeDasharray="4 4"
                strokeOpacity={0.8}
              />
            ) : null}
            <Line
              type="monotone"
              dataKey="accuracy"
              stroke="var(--chart-1)"
              strokeWidth={2}
              dot={{ r: 2.5, fill: "var(--chart-1)", strokeWidth: 0 }}
              activeDot={{ r: 5, strokeWidth: 2, stroke: "var(--card)" }}
              connectNulls
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </ChartFrame>
      <Legend
        className="mt-2"
        items={[
          { label: "Live accuracy (daily)", color: "var(--chart-1)" },
          ...(offline
            ? [
                {
                  label: "Offline accuracy of the champion",
                  color: "var(--muted-foreground)",
                  dashed: true,
                },
              ]
            : []),
          ...(threshold
            ? [{ label: "Accuracy alert threshold", color: "var(--danger)", dashed: true }]
            : []),
        ]}
      />
    </div>
  );
}
