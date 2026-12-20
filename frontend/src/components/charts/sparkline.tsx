import { useId } from "react";
import { cn } from "@/lib/utils";

/**
 * Dependency-free SVG sparkline. Draws a 1.5px line with a soft gradient fill.
 * Purely decorative next to a labelled number, so it is aria-hidden.
 */
export function Sparkline({
  data,
  className,
  color = "var(--brand)",
  height = 32,
  fill = true,
  strokeWidth = 1.5,
}: {
  data: number[];
  className?: string;
  color?: string;
  height?: number;
  fill?: boolean;
  strokeWidth?: number;
}) {
  const id = useId().replace(/:/g, "");
  const width = 120;
  const values = data.filter((v) => Number.isFinite(v));
  if (values.length < 2) {
    return <div className={cn("h-8", className)} style={{ height }} aria-hidden />;
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const pad = strokeWidth;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width;
    const y = pad + (1 - (v - min) / range) * (height - pad * 2);
    return [x, y] as const;
  });
  const line = pts
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`)
    .join(" ");
  const area = `${line} L${width},${height} L0,${height} Z`;
  const last = pts[pts.length - 1]!;
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      className={cn("w-full overflow-visible", className)}
      style={{ height }}
      aria-hidden
    >
      <defs>
        <linearGradient id={`spark-${id}`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={0.28} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      {fill && <path d={area} fill={`url(#spark-${id})`} />}
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth={strokeWidth}
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={last[0]} cy={last[1]} r={2.25} fill={color} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
