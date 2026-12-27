import { ChevronsLeft, ChevronsRight } from "lucide-react";
import { NavLink } from "react-router";
import { Logo } from "@/components/common/logo";
import { Badge } from "@/components/ui/badge";
import { Tooltip } from "@/components/ui/tooltip";
import { useJobs, useSystemInfo } from "@/lib/api/hooks";
import { IS_MOCK } from "@/lib/env";
import { cn } from "@/lib/utils";
import { useNav, type NavItem } from "./nav";

function NavEntry({
  item,
  collapsed,
  onNavigate,
  badge,
}: {
  item: NavItem;
  collapsed: boolean;
  onNavigate?: () => void;
  badge?: number;
}) {
  const Icon = item.icon;
  const link = (
    <NavLink
      to={item.to}
      end={item.end}
      onClick={onNavigate}
      className={({ isActive }) =>
        cn(
          "group relative flex h-8 items-center gap-2.5 rounded-md px-2.5 text-[13px] font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
          isActive
            ? "bg-accent text-foreground shadow-xs dark:bg-white/[0.06]"
            : "text-muted-foreground hover:bg-accent/70 hover:text-foreground",
          collapsed && "justify-center px-0",
        )
      }
    >
      {({ isActive }) => (
        <>
          {isActive && (
            <span
              aria-hidden
              className="absolute top-1.5 bottom-1.5 -left-3 w-0.5 rounded-r bg-primary"
            />
          )}
          <Icon
            className={cn(
              "size-4 shrink-0",
              isActive ? "text-brand" : "text-muted-foreground group-hover:text-foreground",
            )}
            aria-hidden
          />
          {!collapsed && <span className="truncate">{item.label}</span>}
          {!collapsed && badge ? (
            <Badge
              variant="info"
              className="tabular ml-auto h-5 px-1.5"
              aria-label={`${badge} running`}
            >
              {badge}
            </Badge>
          ) : null}
          {collapsed && badge ? (
            <span
              aria-hidden
              className="absolute top-1.5 right-1.5 size-1.5 rounded-full bg-info"
            />
          ) : null}
        </>
      )}
    </NavLink>
  );
  return collapsed ? (
    <Tooltip content={item.label} side="right">
      {link}
    </Tooltip>
  ) : (
    link
  );
}

export function SidebarNav({
  collapsed = false,
  onNavigate,
}: {
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const jobs = useJobs({ status: "running", limit: 5 });
  const running = jobs.data?.total ?? 0;
  const nav = useNav();
  return (
    <nav aria-label="Main" className="flex flex-col gap-5">
      {nav.map((group, gi) => (
        <div key={gi} className="flex flex-col gap-0.5">
          {group.label && !collapsed && (
            <p className="mb-1 px-2.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
              {group.label}
            </p>
          )}
          {group.label && collapsed && (
            <div className="mx-auto mb-1 h-px w-5 bg-border" aria-hidden />
          )}
          {group.items.map((item) => (
            <NavEntry
              key={item.to}
              item={item}
              collapsed={collapsed}
              onNavigate={onNavigate}
              badge={item.to === "/jobs" ? running : undefined}
            />
          ))}
        </div>
      ))}
    </nav>
  );
}

export function EnvironmentBadge({ collapsed }: { collapsed?: boolean }) {
  const info = useSystemInfo();
  if (!info.data) return null;
  const label = info.data.demo_mode ? "Demo workspace" : info.data.environment;
  if (collapsed) {
    return (
      <Tooltip content={`${label} · v${info.data.version}`} side="right">
        <span className="mx-auto block size-2 rounded-full bg-warning" aria-label={label} />
      </Tooltip>
    );
  }
  return (
    <div className="rounded-lg border border-border bg-card/60 px-3 py-2.5">
      <div className="flex items-center gap-2">
        <span
          aria-hidden
          className={cn("size-1.5 rounded-full", info.data.demo_mode ? "bg-warning" : "bg-success")}
        />
        <span className="text-xs font-medium capitalize">{label}</span>
        <span className="ml-auto font-mono text-[11px] text-muted-foreground">
          v{info.data.version}
        </span>
      </div>
      {info.data.demo_mode && (
        <p className="mt-1 text-[11px] leading-snug text-muted-foreground">
          {IS_MOCK
            ? "Simulated in your browser, resets on reload."
            : "Sample models and traffic, seeded at start-up."}
        </p>
      )}
    </div>
  );
}

export function Sidebar({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  return (
    <aside
      className={cn(
        "sticky top-0 hidden h-dvh shrink-0 flex-col border-r border-sidebar-border bg-sidebar transition-[width] duration-200 ease-out lg:flex print:hidden",
        collapsed ? "w-[60px]" : "w-60",
      )}
    >
      <div className={cn("flex h-14 items-center", collapsed ? "justify-center" : "px-4")}>
        <NavLink
          to="/"
          aria-label="Driftwise home"
          className="rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Logo collapsed={collapsed} />
        </NavLink>
      </div>
      <div className={cn("flex-1 overflow-y-auto py-3", collapsed ? "px-2" : "px-3")}>
        <SidebarNav collapsed={collapsed} />
      </div>
      <div
        className={cn(
          "flex flex-col gap-2 border-t border-sidebar-border py-3",
          collapsed ? "px-2" : "px-3",
        )}
      >
        <EnvironmentBadge collapsed={collapsed} />
        <button
          type="button"
          onClick={onToggle}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          className={cn(
            "flex h-8 items-center gap-2 rounded-md px-2.5 text-xs text-muted-foreground transition-colors outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
            collapsed && "justify-center px-0",
          )}
        >
          {collapsed ? <ChevronsRight className="size-4" /> : <ChevronsLeft className="size-4" />}
          {!collapsed && <span>Collapse</span>}
        </button>
      </div>
    </aside>
  );
}
