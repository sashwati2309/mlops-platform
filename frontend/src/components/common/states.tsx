import { AlertTriangle, RefreshCw, ShieldAlert, WifiOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/api/client";
import { describeError } from "@/lib/api/errors";
import { cn } from "@/lib/utils";

/** Inline error panel for a failed query, with retry. */
export function ErrorState({
  error,
  onRetry,
  title,
  className,
  compact,
}: {
  error: unknown;
  onRetry?: () => void;
  title?: string;
  className?: string;
  compact?: boolean;
}) {
  const api = error instanceof ApiError ? error : null;
  const described = describeError(error);
  const Icon = api?.isNetwork ? WifiOff : api?.isForbidden ? ShieldAlert : AlertTriangle;
  const heading =
    title ??
    (api?.isNotFound
      ? "Not found"
      : api?.isForbidden
        ? "You don't have access to this"
        : api?.isNetwork
          ? "Can't reach the API"
          : described.title);
  return (
    <div
      role="alert"
      className={cn(
        "flex flex-col items-center justify-center gap-3 text-center",
        compact ? "px-4 py-6" : "px-6 py-12",
        className,
      )}
    >
      <div className="flex size-10 items-center justify-center rounded-xl bg-danger-soft">
        <Icon className="size-5 text-danger" aria-hidden />
      </div>
      <div className="max-w-md space-y-1">
        <p className="text-sm font-semibold">{heading}</p>
        <p className="text-[13px] text-muted-foreground">{described.message}</p>
        {api && api.code && !api.isNetwork && (
          <p className="font-mono text-[11px] text-muted-foreground">
            {api.status} · {api.code}
          </p>
        )}
      </div>
      {onRetry && !api?.isForbidden && !api?.isNotFound && (
        <Button size="sm" variant="secondary" onClick={onRetry}>
          <RefreshCw /> Try again
        </Button>
      )}
    </div>
  );
}
