import {
  Anchor,
  Archive,
  ArchiveRestore,
  AlertTriangle,
  ArrowUpCircle,
  Brain,
  CheckCircle2,
  Database,
  FileText,
  KeyRound,
  RotateCcw,
  Settings2,
  ShieldAlert,
  ShieldX,
  ToggleRight,
  UserPlus,
  BellOff,
  BellRing,
  Trash2,
  XCircle,
  Radar,
  RefreshCcw,
  Boxes,
  TrendingDown,
  TrendingUp,
  FlaskConical,
  Ghost,
  Sparkles,
  Unplug,
  type LucideIcon,
} from "lucide-react";
import { createElement } from "react";
import { Link } from "react-router";
import type { Event } from "@/lib/api/types";
import { cn } from "@/lib/utils";
import { TimeAgo } from "./time-ago";

const TYPE_ICON: Record<string, LucideIcon> = {
  "model.created": Boxes,
  "model.trained": Brain,
  "model.promoted": ArrowUpCircle,
  "model.rejected": ShieldX,
  "model.rolled_back": RotateCcw,
  "model.archived": Archive,
  "feature.changed": ToggleRight,
  "demo.started": FlaskConical,
  "model.restored": ArchiveRestore,
  "model.card_updated": FileText,
  "drift.detected": Radar,
  "drift.cleared": CheckCircle2,
  "accuracy.dropped": TrendingDown,
  "accuracy.recovered": TrendingUp,
  "retrain.triggered": RefreshCcw,
  "job.failed": XCircle,
  "dataset.uploaded": Database,
  "data_checks.failed": ShieldAlert,
  "dataset.deleted": Trash2,
  "reference.changed": Anchor,
  "policy.updated": Settings2,
  "api_key.created": KeyRound,
  "api_key.revoked": KeyRound,
  "user.created": UserPlus,
  "user.password_changed": KeyRound,
  "alert_channel.created": BellRing,
  "alert_channel.updated": BellRing,
  "alert_channel.deleted": BellOff,
  "shadow.started": Ghost,
  "shadow.stopped": Ghost,
  "shadow.completed": Ghost,
  "ai.settings_changed": Sparkles,
  "ai.disconnected": Unplug,
};

const SEVERITY_TONE: Record<string, string> = {
  info: "bg-muted text-muted-foreground",
  success: "bg-success-soft text-success",
  warning: "bg-warning-soft text-warning",
  error: "bg-danger-soft text-danger",
};

export function eventIcon(type: string): LucideIcon {
  return TYPE_ICON[type] ?? AlertTriangle;
}

export function formatActor(actor: string | null): string {
  if (!actor) return "system";
  if (actor === "autopilot") return "Autopilot";
  if (actor === "scheduler") return "Scheduler";
  return actor.split("@")[0]!;
}

export function EventIcon({
  event,
  className,
}: {
  event: Pick<Event, "type" | "severity">;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "flex size-7 shrink-0 items-center justify-center rounded-full ring-4 ring-card",
        SEVERITY_TONE[event.severity] ?? SEVERITY_TONE.info,
        className,
      )}
    >
      {createElement(eventIcon(event.type), { className: "size-3.5", "aria-hidden": true })}
      <span className="sr-only">{event.severity}</span>
    </span>
  );
}

/** One row of the activity timeline. `compact` hides the message for dense feeds. */
export function EventItem({
  event,
  compact,
  showModel = true,
}: {
  event: Event;
  compact?: boolean;
  showModel?: boolean;
}) {
  return (
    <div className="relative flex gap-3">
      <EventIcon event={event} />
      <div className="min-w-0 flex-1 pb-0.5">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <p className="text-[13px] leading-snug font-medium">{event.title}</p>
          {showModel && event.model_name && (
            <Link
              to={`/models/${event.model_name}`}
              className="font-mono text-[11px] text-muted-foreground hover:text-brand hover:underline"
            >
              {event.model_name}
            </Link>
          )}
        </div>
        {!compact && (
          <p className="mt-0.5 text-[13px] leading-relaxed text-muted-foreground">
            {event.message}
          </p>
        )}
        <p className="mt-0.5 text-xs text-muted-foreground">
          <TimeAgo value={event.created_at} /> · {formatActor(event.actor)}
        </p>
      </div>
    </div>
  );
}
