import type { LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
  className,
  compact,
}: {
  icon?: LucideIcon;
  title: string;
  description?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
  compact?: boolean;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center text-center",
        compact ? "gap-2 px-4 py-8" : "gap-3 px-6 py-14",
        className,
      )}
    >
      {Icon && (
        <div className="relative mb-1">
          <div aria-hidden className="absolute inset-0 -m-3 rounded-full bg-brand/10 blur-xl" />
          <div className="relative flex size-11 items-center justify-center rounded-xl border border-border-strong bg-card shadow-sm">
            <Icon className="size-5 text-brand" aria-hidden />
          </div>
        </div>
      )}
      <div className="max-w-sm space-y-1">
        <p className="text-sm font-semibold">{title}</p>
        {description && (
          <p className="text-[13px] leading-relaxed text-muted-foreground">{description}</p>
        )}
      </div>
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}
