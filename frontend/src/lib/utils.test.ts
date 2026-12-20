import { describe, expect, it } from "vitest";
import { clamp, cn, groupBy, humanize, isLowerBetter, pluralize } from "./utils";
import { can, deniedReason } from "./permissions";

describe("utils", () => {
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
