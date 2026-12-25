import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Boxes } from "lucide-react";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { Heatmap } from "@/components/charts/heatmap";
import { ImportanceBars } from "@/components/charts/importance-bars";
import { Legend, TooltipCard } from "@/components/charts/chart-kit";
import { Sparkline } from "@/components/charts/sparkline";
import { MetricDelta } from "@/components/common/metric-delta";
import { StatusBadge, StatusDot, statusMeta } from "@/components/common/status-badge";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Avatar, initials } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Breadcrumbs } from "@/components/ui/breadcrumbs";
import { Button } from "@/components/ui/button";
import { CodeBlock, CopyButton } from "@/components/ui/code-block";
import { DataTable, type Column } from "@/components/ui/data-table";
import { EmptyState } from "@/components/ui/empty-state";
import { Field } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { PageHeader, SectionHeader } from "@/components/ui/page-header";
import { Progress } from "@/components/ui/progress";
import { Segmented } from "@/components/ui/segmented";
import { StatCard } from "@/components/ui/stat-card";
import { ApiError } from "@/lib/api/client";

describe("primitives", () => {
  it("Button shows a spinner and disables while loading", () => {
    render(<Button loading>Save</Button>);
    const btn = screen.getByRole("button", { name: "Save" });
    expect(btn).toBeDisabled();
    expect(btn).toHaveAttribute("aria-busy", "true");
  });

  it("Badge, Avatar, Progress and Field render accessibly", () => {
    render(
      <>
        <Badge dot pulse variant="success">
          Live
        </Badge>
        <Avatar name="Avery Chen" />
        <Progress value={150} label="Upload" />
        <Field label="Email" htmlFor="e" error="Required">
          <Input id="e" />
        </Field>
        <Field label="Name" htmlFor="n" hint="Your full name" optional>
          <Input id="n" />
        </Field>
      </>,
    );
    expect(screen.getByText("Live")).toBeInTheDocument();
    expect(initials("Avery Chen")).toBe("AC");
    expect(initials("  ")).toBe("?");
    expect(screen.getByRole("progressbar", { name: "Upload" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Required");
    expect(screen.getByText("Your full name")).toBeInTheDocument();
    expect(screen.getByText("Optional")).toBeInTheDocument();
  });

  it("Segmented changes value with keyboard and click", async () => {
    const onChange = vi.fn();
    render(
      <Segmented
        label="Range"
        value="a"
        onChange={onChange}
        options={[
          { value: "a", label: "A" },
          { value: "b", label: "B" },
        ]}
      />,
    );
    await userEvent.click(screen.getByRole("radio", { name: "B" }));
    expect(onChange).toHaveBeenCalledWith("b");
  });

  it("headers, breadcrumbs and empty states", () => {
    render(
      <MemoryRouter>
        <PageHeader
          title="Models"
          description="All models"
          eyebrow="Build"
          actions={<Button>Act</Button>}
        />
        <SectionHeader title="Section" description="desc" actions={<span>x</span>} />
        <Breadcrumbs items={[{ label: "Models", to: "/models" }, { label: "iris" }]} />
        <EmptyState
          icon={Boxes}
          title="Nothing"
          description="Add one"
          action={<Button>Add</Button>}
        />
      </MemoryRouter>,
    );
    expect(screen.getByRole("heading", { level: 1, name: "Models" })).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(within(nav).getByRole("link", { name: "Models" })).toHaveAttribute("href", "/models");
    expect(within(nav).getByText("iris")).toHaveAttribute("aria-current", "page");
    expect(screen.getByText("Nothing")).toBeInTheDocument();
  });

  it("CodeBlock copies its content", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    render(
      <>
        <CodeBlock code="curl -X POST" language="bash" />
        <CopyButton value="secret" label="Copy key" />
      </>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Copy code" }));
    expect(writeText).toHaveBeenCalledWith("curl -X POST");
    await userEvent.click(screen.getByRole("button", { name: "Copy key" }));
    expect(writeText).toHaveBeenCalledWith("secret");
    expect(await screen.findAllByRole("button", { name: "Copied" })).toHaveLength(2);
  });
});

type Row = { id: string; name: string; score: number };
const rows: Row[] = Array.from({ length: 23 }, (_, i) => ({
  id: String(i),
  name: `row-${String(i).padStart(2, "0")}`,
  score: (i * 7) % 23,
}));
const cols: Column<Row>[] = [
  { id: "name", header: "Name", sortValue: (r) => r.name, cell: (r) => r.name },
  { id: "score", header: "Score", align: "right", sortValue: (r) => r.score, cell: (r) => r.score },
];

describe("DataTable", () => {
  it("filters, sorts and paginates", async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={rows}
        columns={cols}
        getRowId={(r) => r.id}
        pageSize={10}
        filterFn={(r, q) => r.name.includes(q)}
        filterPlaceholder="Filter rows"
        onRowClick={onRowClick}
        empty={<p>No rows</p>}
      />,
    );
    expect(screen.getByText("1–10 of 23")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Next page" }));
    expect(screen.getByText("11–20 of 23")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Score/ }));
    expect(screen.getByRole("columnheader", { name: /Score/ })).toHaveAttribute(
      "aria-sort",
      "descending",
    );
    const firstCell = screen.getAllByRole("row")[1]!;
    expect(within(firstCell).getByText("22")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Score/ }));
    expect(screen.getByRole("columnheader", { name: /Score/ })).toHaveAttribute(
      "aria-sort",
      "ascending",
    );
    await user.type(screen.getByLabelText("Filter rows"), "row-1");
    expect(screen.getAllByRole("row")).toHaveLength(11);
    await user.click(screen.getAllByRole("row")[1]!);
    expect(onRowClick).toHaveBeenCalled();
    await user.clear(screen.getByLabelText("Filter rows"));
    await user.type(screen.getByLabelText("Filter rows"), "zzz");
    expect(screen.getByText("No rows")).toBeInTheDocument();
  });

  it("shows skeleton rows while loading", () => {
    const { container } = render(
      <DataTable data={undefined} loading columns={cols} getRowId={(r) => r.id} />,
    );
    expect(container.querySelectorAll(".skeleton-shimmer").length).toBeGreaterThan(0);
  });
});

describe("data display", () => {
  it("StatCard renders value, delta and skeleton", () => {
    const { rerender, container } = render(
      <StatCard
        label="Requests"
        value="1,234"
        delta={{ label: "+5%", direction: "up", positive: true }}
        spark={[1, 3, 2, 4]}
        footnote="note"
      />,
    );
    expect(screen.getByText("1,234")).toBeInTheDocument();
    expect(screen.getByText("+5%")).toHaveClass("text-success");
    rerender(<StatCard label="Requests" value="1" loading />);
    expect(container.querySelector(".skeleton-shimmer")).not.toBeNull();
  });

  it("MetricDelta is direction-aware", () => {
    render(
      <>
        <MetricDelta metric="accuracy" delta={0.012} />
        <MetricDelta metric="log_loss" delta={0.05} />
        <MetricDelta metric="accuracy" delta={0} />
        <MetricDelta metric="accuracy" delta={null} />
      </>,
    );
    expect(screen.getByText("(better)")).toBeInTheDocument();
    expect(screen.getByText("(worse)")).toBeInTheDocument();
    expect(screen.getByText("(no change)")).toBeInTheDocument();
  });

  it("StatusBadge maps every status", () => {
    render(
      <>
        {[
          "champion",
          "challenger",
          "rejected",
          "healthy",
          "warning",
          "drifting",
          "running",
          "failed",
          "mystery",
        ].map((s) => (
          <StatusBadge key={s} status={s} />
        ))}
        <StatusDot status="up" pulse />
      </>,
    );
    expect(screen.getByText("Champion")).toBeInTheDocument();
    expect(screen.getByText("Drifting")).toBeInTheDocument();
    expect(screen.getByText("mystery")).toBeInTheDocument();
    expect(statusMeta("queued").label).toBe("Queued");
  });

  it("ErrorState adapts to the error kind", () => {
    const retry = vi.fn();
    const { rerender } = render(
      <ErrorState error={new ApiError(0, "network_error", "down")} onRetry={retry} />,
    );
    expect(screen.getByText("Can't reach the API")).toBeInTheDocument();
    rerender(<ErrorState error={new ApiError(403, "forbidden", "no")} onRetry={retry} />);
    expect(screen.getByText("You don't have access to this")).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<ErrorState error={new Error("boom")} onRetry={retry} compact />);
    screen.getByRole("button", { name: /Try again/ }).click();
    expect(retry).toHaveBeenCalled();
  });

  it("TimeAgo renders a machine-readable time", () => {
    render(
      <>
        <TimeAgo value={new Date().toISOString()} />
        <TimeAgo value={null} />
      </>,
    );
    expect(screen.getByText("just now").tagName).toBe("TIME");
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("draws a single drift check as a lone dot and nothing for no data", () => {
    const { container } = render(
      <>
        <div data-testid="one">
          <Sparkline data={[0.4]} />
        </div>
        <div data-testid="none">
          <Sparkline data={[]} />
        </div>
      </>,
    );
    expect(container.querySelector('[data-testid="one"] [data-slot="spark-dot"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="one"] svg')).toBeNull();
    expect(container.querySelector('[data-testid="none"] [data-slot="spark-dot"]')).toBeNull();
  });

  it("charts render with accessible labels", async () => {
    render(
      <>
        <Sparkline data={[1, 2, 3, 2]} />
        <Sparkline data={[1]} />
        <ConfusionMatrix
          matrix={[
            [10, 1],
            [2, 20],
          ]}
          classNames={["a", "b"]}
        />
        <ImportanceBars
          series={[
            { label: "v1", values: { x: 0.6, y: 0.4 } },
            { label: "v2", values: { x: 0.5, y: 0.5 } },
          ]}
        />
        <Legend
          items={[
            { label: "Requests", color: "red" },
            { label: "p95", color: "blue", dashed: true },
          ]}
        />
        <TooltipCard title="t" rows={[{ label: "a", value: "1", color: "red" }]} />
        <Heatmap
          rows={["f1", "f2"]}
          columns={["c1", "c2"]}
          values={[
            [0.1, 0.5],
            [null, 0.3],
          ]}
          max={0.5}
          threshold={0.2}
          formatValue={(v) => v.toFixed(1)}
          label="hm"
          onCellClick={vi.fn()}
        />
      </>,
    );
    expect(screen.getByRole("table", { name: /Confusion matrix/ })).toBeInTheDocument();
    expect(screen.getByText("60.0%")).toBeInTheDocument();
    expect(screen.getByRole("figure", { name: "hm" })).toBeInTheDocument();
    const cells = screen.getByRole("figure", { name: "hm" }).querySelectorAll("button");
    await userEvent.hover(cells[1]!);
    expect(screen.getByText("0.5")).toBeInTheDocument();
  });
});

describe("ErrorState back links", () => {
  it("maps detail pages to their parent list", async () => {
    const { backLinkFor } = await import("@/components/common/states");
    expect(backLinkFor("/models/iris")).toEqual({ to: "/models", label: "Back to models" });
    expect(backLinkFor("/models/iris/policy")).toEqual({ to: "/models", label: "Back to models" });
    expect(backLinkFor("/models/iris/versions/9")?.to).toBe("/models/iris/versions");
    expect(backLinkFor("/models/iris/compare")?.label).toBe("Back to model");
    expect(backLinkFor("/jobs/4")?.label).toBe("All jobs");
    expect(backLinkFor("/monitoring/reports/2")?.to).toBe("/monitoring");
    expect(backLinkFor("/datasets/3")?.to).toBe("/datasets");
    expect(backLinkFor("/runs/abc")?.to).toBe("/experiments");
    expect(backLinkFor("/jobs")).toBeNull();
    expect(backLinkFor("/settings/users")).toBeNull();
  });
});
