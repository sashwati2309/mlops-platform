import {
  Archive,
  CircleCheck,
  CircleDashed,
  CircleSlash,
  CircleX,
  Clock,
  Crown,
  FlaskConical,
  HelpCircle,
  Loader2,
  ShieldCheck,
  TriangleAlert,
  Activity,
  type LucideIcon,
} from "lucide-react";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

export type StatusKind =
  | "champion"
  | "challenger"
  | "candidate"
  | "archived"
  | "rejected"
  | "healthy"
  | "warning"
  | "drifting"
  | "unknown"
  | "running"
  | "queued"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "up"
  | "down"
  | "degraded";

const STATUS: Record<
  StatusKind,
  { label: string; variant: NonNullable<BadgeProps["variant"]>; icon: LucideIcon; spin?: boolean }
> = {
  champion: { label: "Champion", variant: "brand", icon: Crown },
  challenger: { label: "Challenger", variant: "info", icon: FlaskConical },
  candidate: { label: "Candidate", variant: "neutral", icon: CircleDashed },
  archived: { label: "Archived", variant: "neutral", icon: Archive },
  rejected: { label: "Rejected", variant: "danger", icon: CircleSlash },
  healthy: { label: "Healthy", variant: "success", icon: ShieldCheck },
  warning: { label: "Warning", variant: "warning", icon: TriangleAlert },
  drifting: { label: "Drifting", variant: "danger", icon: Activity },
  unknown: { label: "No data", variant: "neutral", icon: HelpCircle },
  running: { label: "Running", variant: "info", icon: Loader2, spin: true },
  queued: { label: "Queued", variant: "neutral", icon: Clock },
  succeeded: { label: "Succeeded", variant: "success", icon: CircleCheck },
  failed: { label: "Failed", variant: "danger", icon: CircleX },
  cancelled: { label: "Cancelled", variant: "neutral", icon: CircleSlash },
  up: { label: "Operational", variant: "success", icon: CircleCheck },
  down: { label: "Down", variant: "danger", icon: CircleX },
  degraded: { label: "Degraded", variant: "warning", icon: TriangleAlert },
};

export function statusMeta(status: string) {
  return (
    STATUS[status as StatusKind] ?? { label: status, variant: "neutral" as const, icon: HelpCircle }
  );
}

export function StatusBadge({
  status,
  className,
  label,
}: {
  status: string;
  className?: string;
  label?: string;
}) {
  const meta = statusMeta(status);
  const Icon = meta.icon;
  return (
    <Badge variant={meta.variant} className={className}>
      <Icon className={cn("spin" in meta && meta.spin && "animate-spin")} aria-hidden />
      {label ?? meta.label}
    </Badge>
  );
}

/** Small coloured dot for dense contexts (tables, sidebar). */
export function StatusDot({
  status,
  className,
  pulse,
}: {
  status: string;
  className?: string;
  pulse?: boolean;
}) {
  const variant = statusMeta(status).variant;
  const color = {
    brand: "bg-brand text-brand",
    success: "bg-success text-success",
    warning: "bg-warning text-warning",
    danger: "bg-danger text-danger",
    info: "bg-info text-info",
    neutral: "bg-muted-foreground/60 text-muted-foreground",
    outline: "bg-muted-foreground text-muted-foreground",
  }[variant];
  return (
    <span
      aria-hidden
      className={cn(
        "inline-block size-2 shrink-0 rounded-full",
        color,
        pulse && "animate-pulse-ring",
        className,
      )}
    />
  );
}
