import { Link } from "react-router";
import { StatusDot } from "@/components/common/status-badge";
import { Tooltip } from "@/components/ui/tooltip";
import { useSystemHealth } from "@/lib/api/hooks";
import { cn } from "@/lib/utils";

export function HealthIndicator({ className }: { className?: string }) {
  const health = useSystemHealth();
  const status = health.isError ? "down" : (health.data?.status ?? "unknown");
  const label =
    status === "healthy"
      ? "All systems operational"
      : status === "degraded"
        ? "Degraded performance"
        : status === "down"
          ? "System unavailable"
          : "Checking system health…";
  const dot =
    status === "healthy"
      ? "up"
      : status === "degraded"
        ? "degraded"
        : status === "down"
          ? "down"
          : "unknown";
  const content = health.data ? (
    <div className="space-y-1.5">
      <p className="font-medium">{label}</p>
      {Object.entries(health.data.components).map(([name, c]) => (
        <div key={name} className="flex items-center gap-2 text-muted-foreground">
          <StatusDot status={c.status} />
          <span className="text-foreground capitalize">{name}</span>
          {c.latency_ms !== null && (
            <span className="tabular ml-auto">{c.latency_ms.toFixed(1)} ms</span>
          )}
        </div>
      ))}
    </div>
  ) : (
    label
  );
  return (
    <Tooltip content={content} side="bottom" align="end">
      <Link
        to="/settings/system"
        className={cn(
          "inline-flex h-8 items-center gap-2 rounded-md px-2 text-xs text-muted-foreground transition-colors outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
          className,
        )}
      >
        <StatusDot status={dot} pulse={status === "healthy"} />
        <span className="hidden xl:inline">
          {status === "healthy" ? "Operational" : status === "unknown" ? "Checking" : label}
        </span>
        <span className="sr-only xl:hidden">{label}</span>
      </Link>
    </Tooltip>
  );
}
