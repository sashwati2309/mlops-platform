import { useCallback, useEffect, useState } from "react";

/**
 * A one-second countdown, e.g. for a `Retry-After` lockout. `start(seconds)` (re)starts it;
 * `remaining` reaches 0 and `active` turns false when it runs out.
 */
export function useCountdown() {
  const [state, setState] = useState<{ until: number; remaining: number } | null>(null);
  const until = state?.until;

  useEffect(() => {
    if (until === undefined) return;
    const id = setInterval(() => {
      const remaining = Math.max(0, Math.ceil((until - Date.now()) / 1000));
      setState(remaining > 0 ? { until, remaining } : null);
    }, 1000);
    return () => clearInterval(id);
  }, [until]);

  const start = useCallback((seconds: number) => {
    const s = Math.max(0, Math.ceil(seconds));
    setState(s > 0 ? { until: Date.now() + s * 1000, remaining: s } : null);
  }, []);
  const clear = useCallback(() => setState(null), []);

  return { remaining: state?.remaining ?? 0, active: state !== null, start, clear };
}

/** 299 → "4:59", 45 → "0:45", 3700 → "1:01:40". */
export function formatClock(seconds: number): string {
  const s = Math.max(0, Math.ceil(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}
