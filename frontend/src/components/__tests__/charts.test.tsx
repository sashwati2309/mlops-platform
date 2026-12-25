import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LatencyTooltip } from "@/components/charts/traffic-charts";

describe("latency tooltip", () => {
  const point = (over = {}) => ({
    ts: "2026-12-18T10:00:00Z",
    count: 12,
    avg_latency_ms: 3.2,
    p95_latency_ms: 7.9,
    ...over,
  });

  it("shows p95 and average latency for an hour with traffic", () => {
    render(<LatencyTooltip active label={point().ts} payload={[{ payload: point() }]} />);
    expect(screen.getByText("p95")).toBeInTheDocument();
    expect(screen.getByText("7.90 ms")).toBeInTheDocument();
    expect(screen.getByText("3.20 ms")).toBeInTheDocument();
  });

  it("says there was no traffic instead of showing 0 ms", () => {
    const empty = point({ count: 0, avg_latency_ms: null, p95_latency_ms: null });
    render(<LatencyTooltip active label={empty.ts} payload={[{ payload: empty }]} />);
    expect(screen.getByText("No traffic")).toBeInTheDocument();
    expect(screen.queryByText(/0 ms/)).not.toBeInTheDocument();
  });

  it("renders nothing when inactive", () => {
    const { container } = render(<LatencyTooltip active={false} payload={[]} />);
    expect(container).toBeEmptyDOMElement();
  });
});
