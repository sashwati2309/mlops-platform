import { useId } from "react";
import { cn } from "@/lib/utils";

type Pt = readonly [number, number];

/**
 * Monotone cubic interpolation (Fritsch–Carlson): a smooth path that never overshoots the data,
 * so a sparkline reads as a trend rather than a zig-zag, without inventing peaks.
 */
function smoothPath(pts: Pt[]): string {
  if (pts.length < 2) return "";
  const n = pts.length;
  const dx = (i: number) => pts[i + 1]![0] - pts[i]![0];
  const slope = (i: number) => (pts[i + 1]![1] - pts[i]![1]) / (dx(i) || 1);
  const m: number[] = new Array<number>(n).fill(0);
  m[0] = slope(0);
  m[n - 1] = slope(n - 2);
  for (let i = 1; i < n - 1; i++) {
    const a = slope(i - 1);
    const b = slope(i);
    m[i] = a * b <= 0 ? 0 : (a + b) / 2;
  }
  for (let i = 0; i < n - 1; i++) {
    const s = slope(i);
    if (s === 0) {
      m[i] = 0;
      m[i + 1] = 0;
      continue;
    }
    const a = m[i]! / s;
    const b = m[i + 1]! / s;
    const h = a * a + b * b;
    if (h > 9) {
      const t = 3 / Math.sqrt(h);
      m[i] = t * a * s;
      m[i + 1] = t * b * s;
    }
  }
  const f = (v: number) => v.toFixed(2);
  let d = `M${f(pts[0]![0])},${f(pts[0]![1])}`;
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = pts[i]!;
    const [x1, y1] = pts[i + 1]!;
    const h = (x1 - x0) / 3;
    d += ` C${f(x0 + h)},${f(y0 + m[i]! * h)} ${f(x1 - h)},${f(y1 - m[i + 1]! * h)} ${f(x1)},${f(y1)}`;
  }
  return d;
}

/**
 * Dependency-free SVG sparkline: a smooth 1.5px line with a soft gradient fill and a dot on the
 * latest value. Purely decorative next to a labelled number, so it is aria-hidden.
 *
 * The SVG stretches to its container (`preserveAspectRatio="none"`), so the end dot is an HTML
 * element positioned in percent — an SVG circle would be squashed into an ellipse.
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
  if (values.length === 1) {
    // One data point has no trend: show it as the latest-value dot alone (no flat line).
    return (
      <div className={cn("relative w-full", className)} style={{ height }} aria-hidden>
        <span
          data-slot="spark-dot"
          className="absolute top-1/2 left-full size-[5px] -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card"
          style={{ background: color }}
        />
      </div>
    );
  }
  if (values.length < 2) {
    return <div className={cn("h-8", className)} style={{ height }} aria-hidden />;
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const pad = 3;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width;
    const y = pad + (1 - (v - min) / range) * (height - pad * 2);
    return [x, y] as const;
  });
  const line = smoothPath(pts);
  const area = `${line} L${width},${height} L0,${height} Z`;
  const last = pts[pts.length - 1]!;
  return (
    <div className={cn("relative w-full", className)} style={{ height }} aria-hidden>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        className="block size-full overflow-visible"
      >
        <defs>
          <linearGradient id={`spark-${id}`} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.24} />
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
      </svg>
      <span
        data-slot="spark-dot"
        className="absolute size-[5px] -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card"
        style={{ left: "100%", top: `${(last[1] / height) * 100}%`, background: color }}
      />
    </div>
  );
}
