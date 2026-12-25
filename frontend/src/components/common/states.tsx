import { AlertTriangle, ArrowLeft, RefreshCw, ShieldAlert, WifiOff } from "lucide-react";
import { Link, useInRouterContext, useLocation } from "react-router";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/api/client";
import { describeError } from "@/lib/api/errors";
import { cn } from "@/lib/utils";

export interface BackLink {
  to: string;
  label: string;
}

/**
 * Where a detail page's error state should lead back to, from its path: `/models/x` → all models,
 * `/models/x/versions/9` → the model's versions, `/jobs/9` → all jobs, … Null for other pages.
 */
export function backLinkFor(pathname: string): BackLink | null {
  const p = pathname.replace(/\/+$/, "").split("/").slice(1).map(decodeURIComponent);
  const [section, id, sub] = p;
  if (!id) return null;
  if (section === "models") {
    if (sub === "versions" && p[3])
      return { to: `/models/${encodeURIComponent(id)}/versions`, label: "Back to versions" };
    if (sub === "compare")
      return { to: `/models/${encodeURIComponent(id)}`, label: "Back to model" };
    return { to: "/models", label: "Back to models" };
  }
  if (section === "jobs") return { to: "/jobs", label: "All jobs" };
  if (section === "monitoring") return { to: "/monitoring", label: "Back to monitoring" };
  if (section === "datasets") return { to: "/datasets", label: "Back to datasets" };
  if (section === "runs") return { to: "/experiments", label: "Back to experiments" };
  return null;
}

/** Inline error panel for a failed query: what went wrong, a way back and/or a retry. */
export function ErrorState(props: ErrorStateProps) {
  // `useLocation` needs a router; pages always have one, isolated component tests may not.
  return useInRouterContext() ? <RoutedErrorState {...props} /> : <ErrorPanel {...props} />;
}

function RoutedErrorState(props: ErrorStateProps) {
  const { pathname } = useLocation();
  return (
    <ErrorPanel {...props} back={props.back === undefined ? backLinkFor(pathname) : props.back} />
  );
}

interface ErrorStateProps {
  error: unknown;
  onRetry?: () => void;
  title?: string;
  className?: string;
  compact?: boolean;
  /**
   * Primary way out. Defaults to `backLinkFor(location)` on detail pages; pass null to hide it
   * (e.g. for an error inside a card).
   */
  back?: BackLink | null;
}

function ErrorPanel({ error, onRetry, title, className, compact, back }: ErrorStateProps) {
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
      {((back && !compact) || (onRetry && !api?.isForbidden && !api?.isNotFound)) && (
        <div className="flex flex-wrap justify-center gap-2">
          {back && !compact && (
            <Button size="sm" variant="primary" asChild>
              <Link to={back.to}>
                <ArrowLeft /> {back.label}
              </Link>
            </Button>
          )}
          {onRetry && !api?.isForbidden && !api?.isNotFound && (
            <Button size="sm" variant="secondary" onClick={onRetry}>
              <RefreshCw /> Try again
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
