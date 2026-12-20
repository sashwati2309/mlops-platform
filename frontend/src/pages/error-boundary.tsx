import { AlertOctagon, Home, RefreshCw } from "lucide-react";
import { isRouteErrorResponse, Link, useRouteError } from "react-router";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function RouteErrorBoundary({ inline }: { inline?: boolean }) {
  const error = useRouteError();
  const message = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : "Unknown error";
  // A stale chunk after a deploy surfaces as a dynamic import failure — a reload fixes it.
  const chunkError =
    /Failed to fetch dynamically imported module|Importing a module script failed/i.test(message);
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center px-6 text-center",
        inline ? "py-24" : "min-h-dvh",
      )}
      role="alert"
    >
      <div className="flex size-12 items-center justify-center rounded-2xl bg-danger-soft">
        <AlertOctagon className="size-6 text-danger" aria-hidden />
      </div>
      <h1 className="mt-5 text-lg font-semibold tracking-tight">
        {chunkError ? "A new version is available" : "This page crashed"}
      </h1>
      <p className="mt-2 max-w-md text-[13px] text-muted-foreground">
        {chunkError
          ? "The console was updated while this tab was open. Reload to get the latest version."
          : "An unexpected error occurred while rendering. The details below can help when reporting the issue."}
      </p>
      {!chunkError && (
        <pre className="mt-4 max-w-lg overflow-x-auto rounded-lg border border-border bg-muted px-4 py-3 text-left font-mono text-xs text-muted-foreground">
          {message}
        </pre>
      )}
      <div className="mt-6 flex gap-2">
        <Button variant="primary" size="sm" onClick={() => window.location.reload()}>
          <RefreshCw /> Reload
        </Button>
        <Button variant="secondary" size="sm" asChild>
          <Link to="/">
            <Home /> Back to overview
          </Link>
        </Button>
      </div>
    </div>
  );
}
