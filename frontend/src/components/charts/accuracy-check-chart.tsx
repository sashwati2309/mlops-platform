import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AccuracyCheck } from "@/lib/api/types";
import { formatDate, formatNumber, formatPercent } from "@/lib/format";
import { dayTicks } from "@/lib/utils";
import { axisProps, ChartFrame, gridProps, Legend, TooltipCard } from "./chart-kit";

const STATUS_TEXT: Record<AccuracyCheck["status"], string> = {
  ok: "At or above the threshold",
  low: "Below the threshold",
  insufficient_labels: "Too few labels to decide",
  no_threshold: "No rule applies",
  no_champion: "No champion",
};

/**
 * Live accuracy of every scheduled check, with the threshold each check used. The threshold is a
 * step line: it moves when the policy or the champion changes. Checks with too few labels are
 * drawn hollow, because they decide nothing.
 */
export function AccuracyCheckChart({
  data,
  height = 200,
}: {
  data: AccuracyCheck[];
  height?: number;
}) {
  const points = data.map((c) => ({
    ...c,
    t: Date.parse(c.created_at),
    decided: c.status === "ok" || c.status === "low" ? c.accuracy : null,
  }));
  const from = points[0]?.t ?? 0;
  const to = points.at(-1)?.t ?? 0;
  const values = points.flatMap((p) => [p.accuracy, p.threshold]).filter((v) => v !== null);
  const min = Math.min(...(values as number[]), 1);
  const step = 1 - min > 0.3 ? 0.1 : 0.05;
  const domainMin = Math.max(0, Math.floor((min - 0.01) / step) * step);
  const ticks: number[] = [];
  for (let t = domainMin; t <= 1.0001; t += step) ticks.push(Math.round(t * 100) / 100);
  return (
    <div>
      <ChartFrame height={height} label="Live accuracy of each check against its threshold">
        <ResponsiveContainer>
          <LineChart data={points} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid {...gridProps} />
            <XAxis
              dataKey="t"
              type="number"
              scale="time"
              domain={["dataMin", "dataMax"]}
              ticks={dayTicks(from, to, 7)}
              tickFormatter={(v: number) => formatDate(v, "MMM d")}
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
                const p = payload[0]!.payload as (typeof points)[number];
                return (
                  <TooltipCard
                    title={formatDate(p.created_at, "EEE MMM d · HH:mm")}
                    rows={[
                      {
                        label: "Live accuracy",
                        value: formatPercent(p.accuracy),
                        color: "var(--chart-1)",
                      },
                      {
                        label: "Threshold",
                        value: formatPercent(p.threshold),
                        color: "var(--danger)",
                      },
                      { label: "Labelled", value: formatNumber(p.n_labeled) },
                      ...(p.model_version
                        ? [{ label: "Version", value: `v${p.model_version}` }]
                        : []),
                      { label: "Result", value: STATUS_TEXT[p.status] },
                    ]}
                  />
                );
              }}
            />
            <Line
              type="stepAfter"
              dataKey="threshold"
              stroke="var(--danger)"
              strokeDasharray="4 4"
              strokeOpacity={0.8}
              strokeWidth={1.5}
              dot={false}
              activeDot={false}
              connectNulls
              isAnimationActive={false}
            />
            {/* All checks, hollow; the ones that decided something are filled on top. */}
            <Line
              type="monotone"
              dataKey="accuracy"
              stroke="var(--chart-1)"
              strokeOpacity={0.35}
              strokeWidth={1.5}
              dot={{ r: 2.5, fill: "var(--card)", stroke: "var(--chart-1)", strokeWidth: 1 }}
              activeDot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="decided"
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
          { label: "Live accuracy (checks with enough labels)", color: "var(--chart-1)" },
          { label: "Threshold", color: "var(--danger)", dashed: true },
        ]}
      />
    </div>
  );
}
