import { Navigate, useLocation } from "react-router";
import { LogoMark } from "@/components/common/logo";
import { tokenStore } from "@/lib/api/client";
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
  const { user, isLoading } = useAuth();
  const location = useLocation();
  if (isLoading) return <FullPageLoader />;
  if (!user) {
    const next = location.pathname + location.search;
    const expired = tokenStore.get() ? "&expired=1" : "";
    return (
      <Navigate
        to={`/login${next !== "/" ? `?next=${encodeURIComponent(next)}${expired}` : ""}`}
        replace
      />
    );
  }
  return <>{children}</>;
}
