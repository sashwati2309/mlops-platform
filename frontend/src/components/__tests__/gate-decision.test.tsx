import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { decisionCopy, formatTolerance, GateDecisionCard } from "@/components/models/gate-decision";

describe("promotion gate presentation", () => {
  it("formats the allowed regression in the metric's own units and direction", () => {
    expect(formatTolerance("log_loss", 0.05)).toBe("≤ 0.050 higher");
    expect(formatTolerance("roc_auc_ovr", 0.01)).toBe("≤ 1.0 pp lower");
  });

  it("maps reason codes, falling back to readable text for unknown ones", () => {
    expect(decisionCopy("guardrail_failed")).toEqual({
      title: "Failed a guardrail",
      tone: "danger",
    });
    expect(decisionCopy("brand_new_code")).toEqual({ title: "brand new code", tone: "info" });
  });

  it("renders a decision without guardrails (older APIs) and with them", () => {
    const base = {
      promote: true,
      reason: "beats_champion",
      message: "Candidate accuracy 0.95 beats champion 0.93.",
      metric: "accuracy",
      candidate_value: 0.95,
      champion_value: 0.93,
      delta: 0.02,
    };
    const { rerender } = render(<GateDecisionCard decision={base} />);
    expect(screen.getByText("Promotion gate · Beat the champion")).toBeInTheDocument();
    expect(screen.getByText("Passed the gate")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    rerender(
      <GateDecisionCard
        decision={{
          ...base,
          promote: false,
          reason: "guardrail_failed",
          guardrails: [
            { metric: "log_loss", candidate: 0.41, champion: 0.08, tolerance: 0.05, passed: false },
            {
              metric: "roc_auc_ovr",
              candidate: null,
              champion: 0.99,
              tolerance: 0.05,
              passed: true,
            },
          ],
        }}
        outcome="Rejected"
      />,
    );
    const table = screen.getByRole("table", { name: "Guardrail checks" });
    const rows = within(table).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("Log loss");
    expect(rows[1]).toHaveTextContent("Failed");
    expect(rows[1]).toHaveTextContent("(worse)");
    expect(rows[2]).toHaveTextContent("—");
    expect(screen.getByText("Rejected")).toBeInTheDocument();
  });
});
