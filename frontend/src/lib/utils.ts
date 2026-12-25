import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Title-case a snake_case / kebab-case identifier: "petal_width" -> "Petal width". */
export function humanize(id: string): string {
  const s = id.replace(/[_-]+/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function pluralize(n: number, singular: string, plural = `${singular}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? singular : plural}`;
}

export function groupBy<T, K extends string | number>(
  items: T[],
  key: (item: T) => K,
): Record<K, T[]> {
  const out = {} as Record<K, T[]>;
  for (const item of items) {
    const k = key(item);
    (out[k] ??= []).push(item);
  }
  return out;
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const el = document.createElement("textarea");
      el.value = text;
      el.setAttribute("readonly", "");
      el.style.position = "fixed";
      el.style.opacity = "0";
      document.body.appendChild(el);
      el.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(el);
      return ok;
    } catch {
      return false;
    }
  }
}

/** Metrics where a lower value is better (used for delta colouring). */
const LOWER_IS_BETTER = new Set(["log_loss", "loss", "latency_ms", "mae", "rmse", "mse"]);
export function isLowerBetter(metric: string): boolean {
  return LOWER_IS_BETTER.has(metric) || metric.endsWith("_loss") || metric.endsWith("_error");
}

/**
 * Drops trailing time buckets that are still in progress. A partially filled current hour would
 * otherwise read as a sudden traffic collapse at the right edge of every chart. The bucket size is
 * inferred from the spacing of the series (one hour when there is a single point).
 */
export function completeBuckets<T extends { ts: string }>(points: T[], now = Date.now()): T[] {
  if (!points.length) return points;
  const times = points.map((p) => new Date(p.ts).getTime());
  const step = times.length > 1 ? times[times.length - 1]! - times[times.length - 2]! : 3_600_000;
  let end = points.length;
  while (end > 0 && times[end - 1]! + step > now) end--;
  return end === points.length ? points : points.slice(0, end);
}

/** `count` evenly spaced ticks across [min, max] (inclusive), for time axes with sparse data. */
export function evenTicks(min: number, max: number, count = 6): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (max <= min || count < 2) return [min];
  const step = (max - min) / (count - 1);
  return Array.from({ length: count }, (_, i) => Math.round(min + i * step));
}

/**
 * A y-axis domain and ticks on "nice" steps (1, 2, 2.5 or 5 × 10ⁿ) that cover `values`, so charts
 * show 0.70 / 0.80 / 0.90 rather than 0.70 / 0.77 / 0.84.
 */
export function niceScale(
  values: number[],
  count = 5,
): { domain: [number, number]; ticks: number[] } {
  const v = values.filter(Number.isFinite);
  if (!v.length) return { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1] };
  let lo = Math.min(...v);
  let hi = Math.max(...v);
  if (lo === hi) {
    lo -= Math.abs(lo) * 0.1 || 1;
    hi += Math.abs(hi) * 0.1 || 1;
  }
  const raw = (hi - lo) / Math.max(1, count - 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) ?? 10) * mag;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  for (let t = start; t <= end + step / 2; t += step) ticks.push(Number(t.toPrecision(12)));
  return { domain: [ticks[0]!, ticks[ticks.length - 1]!], ticks };
}

const DAY_MS = 86_400_000;

/**
 * Local-midnight ticks for a time axis spanning [from, to] (epoch ms): every day, or every n-th day
 * so there are at most `maxTicks`. Unlike a categorical axis, spacing follows time, not the number
 * of data points.
 */
export function dayTicks(from: number, to: number, maxTicks = 8): number[] {
  if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) return [];
  const first = new Date(from);
  first.setHours(0, 0, 0, 0);
  if (first.getTime() < from) first.setDate(first.getDate() + 1);
  const days = Math.floor((to - first.getTime()) / DAY_MS) + 1;
  const every = Math.max(1, Math.ceil(days / maxTicks));
  const ticks: number[] = [];
  for (const d = new Date(first); d.getTime() <= to; d.setDate(d.getDate() + every))
    ticks.push(d.getTime());
  return ticks;
}
