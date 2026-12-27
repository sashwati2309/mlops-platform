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
import type { LivePoint } from "@/lib/api/types";
import { formatDate, formatMs, formatRate, formatTime } from "@/lib/format";
import { niceScale } from "@/lib/utils";
import { axisProps, ChartFrame, gridProps, Legend, makeTooltip } from "./chart-kit";

const tick = (ts: string) => formatDate(ts, "HH:mm");
const title = (ts: unknown) => formatTime(String(ts));
const margin = { top: 8, right: 12, left: 0, bottom: 0 };
const cursor = { stroke: "var(--border-strong)", strokeWidth: 1 };
const activeDot = { r: 4, strokeWidth: 2, stroke: "var(--card)" };
/** One tick per minute: buckets are 5 s wide, so the labels do not repeat. */
const minutes = (data: LivePoint[]) =>
  data.map((p) => p.ts).filter((ts) => new Date(ts).getSeconds() === 0);

/** A bucket between two quiet ones has no line to be part of: draw it as a dot. */
const loneDot = (data: LivePoint[], color: string) =>
  function LoneDot({ cx, cy, index = 0 }: { cx?: number; cy?: number; index?: number }) {
    const quiet = (i: number) => (data[i]?.p50_latency_ms ?? null) === null;
    return quiet(index - 1) && quiet(index + 1) && !quiet(index) ? (
      <circle key={index} cx={cx} cy={cy} r={2} fill={color} />
    ) : (
      <g key={index} />
    );
  };

const latencyTooltip = makeTooltip({
  title,
  names: { p95_latency_ms: "p95", p50_latency_ms: "Median" },
  format: formatMs,
});
const rateTooltip = makeTooltip({
  title,
  names: { per_second: "Per second" },
  format: formatRate,
});

/** The last minutes in 5-second steps: rate and latency, one scale each. */
export function LiveCharts({ data }: { data: LivePoint[] }) {
  const xAxis = { dataKey: "ts", tickFormatter: tick, ticks: minutes(data), ...axisProps };
  const rate = niceScale([0, 0.2, ...data.map((p) => p.per_second)], 4);
  const latency = niceScale([0, ...data.map((p) => p.p95_latency_ms ?? 0)], 4);
  return (
    <div className="space-y-4">
      <div>
        <p className="mb-2 text-xs font-medium text-muted-foreground">Predictions per second</p>
        <ChartFrame height={180} label="Predictions per second over the last 5 minutes">
          <ResponsiveContainer>
            <AreaChart data={data} syncId="live" margin={margin}>
              <CartesianGrid {...gridProps} />
              <XAxis {...xAxis} />
              <YAxis width={44} {...rate} {...axisProps} />
              <Tooltip cursor={cursor} content={rateTooltip} />
              <Area
                type="monotone"
                dataKey="per_second"
                stroke="var(--chart-1)"
                strokeWidth={2}
                fill="var(--chart-1)"
                fillOpacity={0.12}
                activeDot={activeDot}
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
              { label: "Median", color: "var(--chart-3)", dashed: true },
            ]}
          />
        </div>
        <ChartFrame height={140} label="Median and p95 latency over the last 5 minutes">
          <ResponsiveContainer>
            <LineChart data={data} syncId="live" margin={margin}>
              <CartesianGrid {...gridProps} />
              <XAxis {...xAxis} />
              <YAxis width={44} {...latency} {...axisProps} />
              <Tooltip cursor={cursor} content={latencyTooltip} />
              <Line
                type="monotone"
                dataKey="p95_latency_ms"
                stroke="var(--chart-2)"
                strokeWidth={2}
                dot={loneDot(data, "var(--chart-2)")}
                activeDot={activeDot}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="p50_latency_ms"
                stroke="var(--chart-3)"
                strokeWidth={2}
                strokeDasharray="4 3"
                dot={loneDot(data, "var(--chart-3)")}
                activeDot={activeDot}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>
    </div>
  );
}
