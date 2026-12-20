import { describe, expect, it } from "vitest";
import {
  formatBytes,
  formatCompact,
  formatDate,
  formatWindow,
  formatDayHeading,
  formatDeltaPp,
  formatDuration,
  formatMetric,
  formatMs,
  formatNumber,
  formatPercent,
  formatRelative,
  formatSigned,
  humanizeAlgorithm,
  humanizeJobType,
  humanizeTrigger,
  metricLabel,
} from "./format";

describe("number formatting", () => {
  it("formats numbers, compact numbers and percentages", () => {
    expect(formatNumber(1234567)).toBe("1,234,567");
    expect(formatNumber(3.14159, 2)).toBe("3.14");
    expect(formatNumber(null)).toBe("—");
    expect(formatCompact(1234)).toBe("1.2K");
    expect(formatCompact(2_400_000)).toBe("2.4M");
    expect(formatCompact(undefined)).toBe("—");
    expect(formatPercent(0.9431)).toBe("94.3%");
    expect(formatPercent(0.5, 0)).toBe("50%");
    expect(formatPercent(Number.NaN)).toBe("—");
  });

  it("formats deltas with explicit signs", () => {
    expect(formatDeltaPp(0.012)).toBe("+1.2 pp");
    expect(formatDeltaPp(-0.006)).toBe("−0.6 pp");
    expect(formatDeltaPp(0)).toBe("±0.0 pp");
    expect(formatDeltaPp(null)).toBe("—");
    expect(formatSigned(0.25, 2)).toBe("+0.25");
    expect(formatSigned(-0.25, 2)).toBe("−0.25");
    expect(formatSigned(undefined)).toBe("—");
  });

  it("formats latency with adaptive precision", () => {
    expect(formatMs(0.42)).toBe("0.42 ms");
    expect(formatMs(42.25)).toBe("42.3 ms");
    expect(formatMs(420)).toBe("420 ms");
    expect(formatMs(1240)).toBe("1.24 s");
    expect(formatMs(null)).toBe("—");
  });

  it("formats durations", () => {
    expect(formatDuration(45)).toBe("45s");
    expect(formatDuration(192)).toBe("3m 12s");
    expect(formatDuration(7500)).toBe("2h 05m");
    expect(formatDuration(3 * 86400 + 4 * 3600)).toBe("3d 4h");
    expect(formatDuration(undefined)).toBe("—");
  });

  it("formats bytes", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
  });
});

describe("date formatting", () => {
  it("formats relative times", () => {
    const now = new Date();
    expect(formatRelative(new Date(now.getTime() - 10_000).toISOString(), now)).toBe("just now");
    expect(formatRelative(new Date(now.getTime() - 3 * 3600_000).toISOString(), now)).toBe(
      "3 hours ago",
    );
    expect(formatRelative(null)).toBe("—");
    expect(formatRelative("not a date")).toBe("—");
  });

  it("formats absolute dates and day headings", () => {
    expect(formatDate("2026-12-20T14:30:00Z", "yyyy-MM-dd")).toBe("2026-12-20");
    const sameDay = formatWindow("2026-12-20T06:00:00", "2026-12-20T12:00:00");
    expect(sameDay).toBe("Dec 20 06:00 → 12:00");
    expect(formatWindow("2026-12-19T18:00:00", "2026-12-20T18:00:00", true)).toBe(
      "Dec 19, 2026 18:00 → Dec 20, 2026 18:00",
    );
    expect(formatDayHeading(new Date().toISOString())).toBe("Today");
    expect(formatDayHeading(new Date(Date.now() - 86400_000).toISOString())).toBe("Yesterday");
    expect(formatDayHeading("2020-03-02T12:00:00Z")).toMatch(/Monday, Mar 2/);
  });
});

describe("domain formatting", () => {
  it("formats metrics by kind", () => {
    expect(formatMetric("accuracy", 0.9712)).toBe("97.1%");
    expect(formatMetric("log_loss", 0.0947)).toBe("0.095");
    expect(formatMetric("accuracy", undefined)).toBe("—");
    expect(metricLabel("f1_macro")).toBe("F1 (macro)");
    expect(metricLabel("custom_metric")).toBe("custom metric");
  });

  it("humanizes identifiers", () => {
    expect(humanizeAlgorithm("gradient_boosting")).toBe("Gradient boosting");
    expect(humanizeAlgorithm("xgboost_v2")).toBe("xgboost v2");
    expect(humanizeAlgorithm(null)).toBe("—");
    expect(humanizeJobType("retrain_pipeline")).toBe("Retrain pipeline");
    expect(humanizeTrigger("schedule")).toBe("Scheduled");
    expect(humanizeTrigger(undefined)).toBe("—");
  });
});
