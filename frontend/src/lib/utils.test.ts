import { describe, expect, it } from "vitest";
import {
  clamp,
  cn,
  completeBuckets,
  dayTicks,
  evenTicks,
  niceScale,
  groupBy,
  humanize,
  isLowerBetter,
  pluralize,
} from "./utils";
import { can, deniedReason } from "./permissions";

describe("utils", () => {
  it("puts time-axis ticks on local midnights, thinning long ranges", () => {
    const from = new Date(2026, 11, 10, 15).getTime();
    const to = new Date(2026, 11, 13, 9).getTime();
    expect(dayTicks(from, to)).toEqual([
      new Date(2026, 11, 11).getTime(),
      new Date(2026, 11, 12).getTime(),
      new Date(2026, 11, 13).getTime(),
    ]);
    const twoWeeks = dayTicks(new Date(2026, 11, 1).getTime(), new Date(2026, 11, 15).getTime(), 8);
    expect(twoWeeks.length).toBeLessThanOrEqual(8);
    expect(twoWeeks[0]).toBe(new Date(2026, 11, 1).getTime());
    expect(twoWeeks[1]! - twoWeeks[0]!).toBe(2 * 86_400_000);
    expect(dayTicks(5, 5)).toEqual([]);
  });

  it("builds nice axis scales", () => {
    expect(niceScale([0.74, 0.98])).toEqual({
      domain: [0.7, 1],
      ticks: [0.7, 0.8, 0.9, 1],
    });
    expect(niceScale([0.02, 0.6]).ticks).toEqual([0, 0.2, 0.4, 0.6]);
    expect(niceScale([3, 3]).domain[0]).toBeLessThan(3);
    expect(niceScale([]).domain).toEqual([0, 1]);
  });
  it("spreads ticks evenly", () => {
    expect(evenTicks(0, 100, 5)).toEqual([0, 25, 50, 75, 100]);
    expect(evenTicks(5, 5)).toEqual([5]);
    expect(evenTicks(Number.NaN, 1)).toEqual([]);
  });
  it("drops the in-progress trailing bucket", () => {
    const h = (n: number) => ({ ts: new Date(Date.UTC(2026, 0, 1, n)).toISOString() });
    const pts = [h(0), h(1), h(2)];
    const now = Date.UTC(2026, 0, 1, 2, 30);
    expect(completeBuckets(pts, now)).toEqual([h(0), h(1)]);
    expect(completeBuckets(pts, Date.UTC(2026, 0, 1, 3))).toBe(pts);
    expect(completeBuckets([h(0)], Date.UTC(2026, 0, 1, 0, 10))).toEqual([]);
    expect(completeBuckets([], now)).toEqual([]);
  });
  it("merges tailwind classes", () => {
    const hidden = false;
    expect(cn("px-2 py-1", "px-4", hidden && "hidden", undefined)).toBe("py-1 px-4");
  });
  it("clamps, humanizes and pluralizes", () => {
    expect(clamp(5, 0, 3)).toBe(3);
    expect(clamp(-1, 0, 3)).toBe(0);
    expect(humanize("petal_width")).toBe("Petal width");
    expect(pluralize(1, "model")).toBe("1 model");
    expect(pluralize(1200, "row")).toBe("1,200 rows");
  });
  it("groups items", () => {
    expect(groupBy([1, 2, 3, 4], (n) => (n % 2 ? "odd" : "even"))).toEqual({
      odd: [1, 3],
      even: [2, 4],
    });
  });
  it("knows which metrics are lower-is-better", () => {
    expect(isLowerBetter("log_loss")).toBe(true);
    expect(isLowerBetter("val_loss")).toBe(true);
    expect(isLowerBetter("accuracy")).toBe(false);
  });
});

describe("permissions", () => {
  it("implements the SPEC role matrix", () => {
    expect(can("viewer", "train")).toBe(false);
    expect(can("editor", "train")).toBe(true);
    expect(can("editor", "users")).toBe(false);
    expect(can("admin", "users")).toBe(true);
    expect(can(undefined, "predict")).toBe(false);
  });
  it("explains why an action is denied", () => {
    expect(deniedReason("viewer", "promote")).toMatch(/Viewer/);
    expect(deniedReason("editor", "users")).toMatch(/admins/);
  });
});
