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
import { axisProps, ChartFrame, gridProps, TooltipCard } from "./chart-kit";

/** Daily live accuracy (from ground-truth feedback) with the champion's offline accuracy as a reference line. */
export function AccuracyChart({
  data,
  offline,
  height = 220,
}: {
  data: PerformancePoint[];
  offline?: number | null;
  height?: number;
}) {
  const values = data.map((d) => d.accuracy).filter((v): v is number => v !== null);
  const min = Math.min(...values, offline ?? 1);
  const domainMin = Math.max(0, Math.floor((min - 0.03) * 50) / 50);
  return (
    <ChartFrame height={height} label="Daily live accuracy">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
          <CartesianGrid {...gridProps} />
          <XAxis
            dataKey="ts"
            tickFormatter={(v: string) => formatDate(v, "MMM d")}
            minTickGap={24}
            {...axisProps}
          />
          <YAxis
            domain={[domainMin, 1]}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            width={48}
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
              label={{
                value: "offline",
                position: "insideTopRight",
                fill: "var(--muted-foreground)",
                fontSize: 10,
              }}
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
  );
}
