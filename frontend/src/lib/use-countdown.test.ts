import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { formatClock, useCountdown } from "./use-countdown";

describe("useCountdown", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("counts down once per second and stops at zero", () => {
    const { result } = renderHook(() => useCountdown());
    expect(result.current).toMatchObject({ active: false, remaining: 0 });
    act(() => result.current.start(3));
    expect(result.current).toMatchObject({ active: true, remaining: 3 });
    act(() => vi.advanceTimersByTime(1000));
    expect(result.current.remaining).toBe(2);
    act(() => vi.advanceTimersByTime(2000));
    expect(result.current).toMatchObject({ active: false, remaining: 0 });
  });

  it("can be cleared, and ignores non-positive starts", () => {
    const { result } = renderHook(() => useCountdown());
    act(() => result.current.start(0));
    expect(result.current.active).toBe(false);
    act(() => result.current.start(10));
    act(() => result.current.clear());
    expect(result.current.active).toBe(false);
  });
});

describe("formatClock", () => {
  it("formats m:ss and h:mm:ss", () => {
    expect(formatClock(299)).toBe("4:59");
    expect(formatClock(45)).toBe("0:45");
    expect(formatClock(3700)).toBe("1:01:40");
    expect(formatClock(-3)).toBe("0:00");
  });
});
