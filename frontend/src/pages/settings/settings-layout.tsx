import {
  BellRing,
  KeyRound,
  Palette,
  Server,
  Sparkles,
  ToggleRight,
  UserRound,
  Users,
} from "lucide-react";
import { useEffect, useRef } from "react";
import { NavLink, Outlet, useLocation } from "react-router";
import { PageHeader } from "@/components/ui/page-header";
import { useAuth } from "@/lib/auth";
import { cn } from "@/lib/utils";

const ITEMS = [
  { to: "profile", label: "Profile", icon: UserRound },
  { to: "appearance", label: "Appearance", icon: Palette },
  { to: "api-keys", label: "API keys", icon: KeyRound },
  { to: "users", label: "Users", icon: Users, admin: true },
  { to: "alerts", label: "Alerts", icon: BellRing, admin: true },
  { to: "features", label: "Features", icon: ToggleRight, admin: true },
  { to: "ai", label: "AI", icon: Sparkles, admin: true },
  { to: "system", label: "System", icon: Server },
];

export default function SettingsLayout() {
  const { user } = useAuth();
  const { pathname } = useLocation();
  const nav = useRef<HTMLElement>(null);
  // On phones the tabs scroll sideways: keep the current one in view.
  useEffect(() => {
    const el = nav.current;
    const active = el?.querySelector<HTMLElement>("[aria-current=page]");
    if (el && active) el.scrollLeft = active.offsetLeft - (el.clientWidth - active.offsetWidth) / 2;
  }, [pathname]);
  return (
    <>
      <PageHeader
        title="Settings"
        description="Your account, appearance, programmatic access and workspace administration."
      />
      <div className="grid gap-6 lg:grid-cols-[200px_minmax(0,1fr)]">
        <nav
          ref={nav}
          aria-label="Settings"
          className="relative flex gap-1 overflow-x-auto lg:flex-col"
        >
          {ITEMS.filter((i) => !i.admin || user?.role === "admin").map((i) => (
            <NavLink
              key={i.to}
              to={i.to}
              className={({ isActive }) =>
                cn(
                  "flex h-8 shrink-0 items-center gap-2.5 rounded-md px-2.5 text-[13px] font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  isActive
                    ? "bg-accent text-foreground"
                    : "text-muted-foreground hover:bg-accent/60 hover:text-foreground",
                )
              }
            >
              <i.icon className="size-4" aria-hidden /> {i.label}
            </NavLink>
          ))}
        </nav>
        <div className="min-w-0">
          <Outlet />
        </div>
      </div>
    </>
  );
}
