import { describe, expect, it } from "vitest";
import type { Policy } from "./api/types";
import { autopilotStatus, checkSchedule, formatInterval, slugify } from "./domain";

type P = Pick<Policy, "enabled" | "auto_retrain" | "auto_promote" | "drift_check_interval_minutes">;
const policy = (over: Partial<P> = {}): P => ({
  enabled: true,
  auto_retrain: true,
  auto_promote: true,
  drift_check_interval_minutes: 60,
  ...over,
});

describe("formatInterval", () => {
  it.each([
    [15, "15 min"],
    [60, "1h"],
    [90, "1h 30m"],
    [360, "6h"],
    [1440, "1 day"],
    [2880, "2 days"],
    [0, "—"],
  ])("%i minutes → %s", (minutes, label) => expect(formatInterval(minutes)).toBe(label));
});

describe("checkSchedule", () => {
  it("uses the shared interval of enabled policies", () => {
    expect(
      checkSchedule([
        policy(),
        policy(),
        policy({ enabled: false, drift_check_interval_minutes: 5 }),
      ]),
    ).toBe("every 1h");
  });
  it("summarises differing intervals as a range", () => {
    expect(
      checkSchedule([
        policy({ drift_check_interval_minutes: 360 }),
        policy({ drift_check_interval_minutes: 60 }),
      ]),
    ).toBe("every 1h–6h");
  });
  it("says when every schedule is paused, or there is none", () => {
    expect(checkSchedule([policy({ enabled: false })])).toBe("paused");
    expect(checkSchedule([])).toBeNull();
  });
});

describe("autopilotStatus", () => {
  it("is on only when every model retrains and promotes automatically", () => {
    expect(autopilotStatus([policy(), policy()]).state).toBe("on");
  });
  it("is partial when some models need a human", () => {
    const s = autopilotStatus([
      policy(),
      policy({ auto_promote: false }),
      policy({ auto_retrain: false }),
    ]);
    expect(s.state).toBe("partial");
    expect(s.label).toBe("Autopilot · 2 of 3 models");
    expect(s.detail).toBe("2 of 3 models retrain on drift; 1 of them also promote automatically.");
  });
  it("is off when nothing retrains automatically (disabled schedules count as off)", () => {
    expect(
      autopilotStatus([policy({ enabled: false }), policy({ auto_retrain: false })]).state,
    ).toBe("off");
    expect(autopilotStatus([]).state).toBe("off");
  });
});

describe("slugify", () => {
  it("makes a valid model name", () => expect(slugify("Fraud Scoring!")).toBe("fraud-scoring"));
});
