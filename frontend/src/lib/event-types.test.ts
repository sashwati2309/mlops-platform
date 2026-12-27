import { describe, expect, it } from "vitest";
// The backend's own list, read as text so the two can't drift apart unnoticed.
import eventsPy from "../../../backend/src/driftwise/services/events.py?raw";
import { ALERT_EVENT_GROUPS, EVENT_TYPES, isKnownEventFilter } from "./event-types";

const backendTypes = () => {
  const block = /^EVENT_TYPES = \(\n([\s\S]*?)\n\)/m.exec(eventsPy)?.[1] ?? "";
  return [...block.matchAll(/"([a-z_.]+)"/g)].map((m) => m[1]);
};

describe("event types", () => {
  it("lists the same types as the backend", () => {
    const backend = backendTypes();
    expect(backend.length).toBeGreaterThan(20);
    expect([...EVENT_TYPES].sort()).toEqual([...backend].sort());
  });

  it("puts every type in exactly one alert group", () => {
    for (const type of EVENT_TYPES) {
      const groups = ALERT_EVENT_GROUPS.filter((g) => type.startsWith(g.value));
      expect(
        groups.map((g) => g.value),
        type,
      ).toHaveLength(1);
    }
  });

  it("has no empty or duplicate groups", () => {
    const values = ALERT_EVENT_GROUPS.map((g) => g.value);
    expect(new Set(values).size).toBe(values.length);
    expect(new Set(ALERT_EVENT_GROUPS.map((g) => g.label)).size).toBe(values.length);
    for (const value of values) {
      expect(value.endsWith("."), value).toBe(true);
      expect(
        EVENT_TYPES.some((t) => t.startsWith(value)),
        value,
      ).toBe(true);
    }
  });

  it("accepts types and groups the API accepts, nothing else", () => {
    expect(isKnownEventFilter("shadow.completed")).toBe(true);
    expect(isKnownEventFilter("ai.")).toBe(true);
    expect(isKnownEventFilter("data_checks.")).toBe(true);
    expect(isKnownEventFilter("shadow")).toBe(false);
    expect(isKnownEventFilter("lineage.")).toBe(false);
    expect(isKnownEventFilter("model.exploded")).toBe(false);
  });
});
