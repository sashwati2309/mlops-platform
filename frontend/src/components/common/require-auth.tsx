import { Navigate, useLocation } from "react-router";
import { LogoMark } from "@/components/common/logo";
import { useAuth } from "@/lib/auth";

export function FullPageLoader({ label = "Loading Driftwise…" }: { label?: string }) {
  return (
    <div
      className="flex min-h-dvh flex-col items-center justify-center gap-4"
      role="status"
      aria-live="polite"
    >
      <LogoMark className="size-10 animate-pulse" />
      <p className="text-[13px] text-muted-foreground">{label}</p>
    </div>
  );
}

export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, isLoading, sessionEndReason } = useAuth();
  const location = useLocation();
  if (isLoading) return <FullPageLoader />;
  if (!user) {
    const next = location.pathname + location.search;
    const query = new URLSearchParams();
    if (next !== "/") query.set("next", next);
    // expired=1 → "your session expired"; expired=revoked → "your password was changed".
    if (sessionEndReason) query.set("expired", sessionEndReason === "revoked" ? "revoked" : "1");
    const search = query.toString();
    return <Navigate to={`/login${search ? `?${search}` : ""}`} replace />;
  }
  return <>{children}</>;
}
