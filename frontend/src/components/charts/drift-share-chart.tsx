import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DriftTimelinePoint } from "@/lib/api/types";
import { formatDate, formatPercent } from "@/lib/format";
import { dayTicks } from "@/lib/utils";
import { axisProps, ChartFrame, gridProps, TooltipCard } from "./chart-kit";

/** Share of drifted features per drift check, with the policy threshold. */
export function DriftShareChart({
  data,
  threshold,
  height = 200,
  onSelect,
}: {
  data: DriftTimelinePoint[];
  threshold: number;
  height?: number;
  onSelect?: (reportId: number) => void;
}) {
  // Epoch-ms x values: a time scale, so gaps between checks show as gaps (review R-15).
  const points = data.map((p) => ({ ...p, t: Date.parse(p.created_at) }));
  const from = points[0]?.t ?? 0;
  const to = points.at(-1)?.t ?? 0;
  return (
    <ChartFrame height={height} label="Drift share over time">
      <ResponsiveContainer>
        <AreaChart
          data={points}
          margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
          onClick={(e) => {
            const idx =
              typeof e?.activeTooltipIndex === "number"
                ? e.activeTooltipIndex
                : Number(e?.activeTooltipIndex);
            const p = Number.isFinite(idx) ? data[idx] : undefined;
            if (p && onSelect) onSelect(p.report_id);
          }}
          style={{ cursor: onSelect ? "pointer" : undefined }}
        >
          <defs>
            <linearGradient id="drift-share-fill" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="var(--chart-2)" stopOpacity={0.35} />
              <stop offset="100%" stopColor="var(--chart-2)" stopOpacity={0.02} />
            </linearGradient>
          </defs>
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
            domain={[0, 1]}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            width={44}
            {...axisProps}
          />
          <Tooltip
            cursor={{ stroke: "var(--border-strong)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0]!.payload as DriftTimelinePoint;
              return (
                <TooltipCard
                  title={formatDate(p.created_at, "EEE MMM d · HH:mm")}
                  rows={[
                    {
                      label: "Drift share",
                      value: formatPercent(p.drift_share, 0),
                      color: "var(--chart-2)",
                    },
                    { label: "Dataset drift", value: p.dataset_drift ? "Yes" : "No" },
                    { label: "Report", value: `#${p.report_id}` },
                  ]}
                />
              );
            }}
          />
          <ReferenceLine
            y={threshold}
            stroke="var(--danger)"
            strokeDasharray="4 4"
            strokeOpacity={0.8}
            label={{
              value: `threshold ${Math.round(threshold * 100)}%`,
              position: "insideTopLeft",
              fill: "var(--danger)",
              fontSize: 10,
            }}
          />
          <Area
            type="stepAfter"
            dataKey="drift_share"
            stroke="var(--chart-2)"
            strokeWidth={2}
            fill="url(#drift-share-fill)"
            activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
