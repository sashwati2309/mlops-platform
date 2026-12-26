import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TrafficPoint } from "@/lib/api/types";
import { formatCompact, formatDate, formatMs, formatNumber } from "@/lib/format";
import { axisProps, ChartFrame, gridProps, Legend, makeTooltip, TooltipCard } from "./chart-kit";

const tick = (ts: string) => formatDate(ts, "HH:mm");
const title = (ts: unknown) => formatDate(String(ts), "EEE MMM d · HH:mm");

/** Latency tooltip: an hour without requests has no latency — say so instead of "0 ms". */
export function LatencyTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: readonly { payload?: unknown }[];
  label?: unknown;
}) {
  const point = payload?.[0]?.payload as TrafficPoint | undefined;
  if (!active || !point) return null;
  return (
    <TooltipCard
      title={title(label)}
      rows={
        point.count === 0 || point.p95_latency_ms === null
          ? [{ label: "No traffic", value: "—" }]
          : [
              { label: "p95", value: formatMs(point.p95_latency_ms), color: "var(--chart-2)" },
              { label: "Average", value: formatMs(point.avg_latency_ms), color: "var(--chart-3)" },
            ]
      }
    />
  );
}

/**
 * Requests and p95 latency as two vertically stacked charts with a shared x-axis and synced
 * crosshair — two measures with different units never share one y-axis.
 */
export function TrafficCharts({
  data,
  syncId = "traffic",
  height = 200,
}: {
  data: TrafficPoint[];
  syncId?: string;
  height?: number;
}) {
  return (
    <div className="space-y-4">
      <div>
        <p className="mb-2 text-xs font-medium text-muted-foreground">Requests per hour</p>
        <ChartFrame height={height} label="Requests per hour">
          <ResponsiveContainer>
            <AreaChart
              data={data}
              syncId={syncId}
              margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
            >
              <defs>
                <linearGradient id={`req-fill-${syncId}`} x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="var(--chart-1)" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="var(--chart-1)" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="ts" tickFormatter={tick} minTickGap={40} {...axisProps} />
              <YAxis tickFormatter={(v: number) => formatCompact(v)} width={44} {...axisProps} />
              <Tooltip
                cursor={{ stroke: "var(--border-strong)", strokeWidth: 1 }}
                content={makeTooltip({
                  title,
                  names: { count: "Requests" },
                  format: (v) => (v === 0 ? "0 · no traffic" : formatNumber(v)),
                })}
              />
              <Area
                type="monotone"
                dataKey="count"
                stroke="var(--chart-1)"
                strokeWidth={2}
                fill={`url(#req-fill-${syncId})`}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>
      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs font-medium text-muted-foreground">Latency (ms)</p>
          <Legend
            items={[
              { label: "p95", color: "var(--chart-2)" },
              { label: "Average", color: "var(--chart-3)", dashed: true },
            ]}
          />
        </div>
        <ChartFrame height={Math.round(height * 0.6)} label="Average and p95 latency">
          <ResponsiveContainer>
            <LineChart
              data={data}
              syncId={syncId}
              margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
            >
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="ts" tickFormatter={tick} minTickGap={40} {...axisProps} />
              <YAxis width={44} tickFormatter={(v: number) => `${v}`} {...axisProps} />
              <Tooltip
                cursor={{ stroke: "var(--border-strong)", strokeWidth: 1 }}
                content={LatencyTooltip}
              />
              <Line
                type="monotone"
                dataKey="p95_latency_ms"
                stroke="var(--chart-2)"
                strokeWidth={2}
                dot={false}
                connectNulls={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="avg_latency_ms"
                stroke="var(--chart-3)"
                strokeWidth={2}
                strokeDasharray="4 3"
                dot={false}
                connectNulls={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>
    </div>
  );
}
