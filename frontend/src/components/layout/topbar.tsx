import { Menu, Search } from "lucide-react";
import { useEffect } from "react";
import { Link, useMatches, type UIMatch } from "react-router";
import { AssistantButton } from "@/components/ai/assistant-panel";
import { Logo } from "@/components/common/logo";
import { Breadcrumbs, type Crumb } from "@/components/ui/breadcrumbs";
import { Button } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import { pageTitle } from "@/lib/page-title";
import { isMac, useCommandPalette } from "./command-palette";
import { HealthIndicator } from "./health-indicator";
import { ThemeToggle } from "./theme-toggle";
import { UserMenu } from "./user-menu";

export interface RouteHandle {
  crumb?: (params: Record<string, string | undefined>) => Crumb | Crumb[];
}

export function useBreadcrumbs(): Crumb[] {
  const matches = useMatches() as UIMatch<unknown, RouteHandle | undefined>[];
  return matches.flatMap((m) => {
    const c = m.handle?.crumb?.(m.params);
    if (!c) return [];
    return Array.isArray(c) ? c : [c];
  });
}

export function Topbar({ onOpenMobileNav }: { onOpenMobileNav: () => void }) {
  const crumbs = useBreadcrumbs();
  const { setOpen } = useCommandPalette();
  const title = pageTitle(crumbs.map((c) => c.label));
  useEffect(() => {
    document.title = title;
  }, [title]);
  return (
    <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-border bg-background/80 px-4 backdrop-blur-md supports-[backdrop-filter]:bg-background/70 md:px-6 print:hidden">
      <Button
        variant="ghost"
        size="icon-sm"
        className="lg:hidden"
        onClick={onOpenMobileNav}
        aria-label="Open navigation"
      >
        <Menu />
      </Button>
      <Link
        to="/"
        aria-label="Driftwise home"
        className="rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring sm:hidden"
      >
        <Logo />
      </Link>
      <Breadcrumbs items={crumbs} className="hidden flex-1 sm:block" />
      <div className="flex-1 sm:hidden" />
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="group hidden h-8 w-64 items-center gap-2 rounded-md border border-border bg-card px-2.5 text-[13px] text-muted-foreground shadow-xs transition-colors outline-none hover:border-border-strong hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring md:flex dark:bg-white/[0.03]"
        aria-keyshortcuts="Control+K Meta+K"
      >
        <Search className="size-3.5" aria-hidden />
        <span className="flex-1 text-left">Search or jump to…</span>
        <span className="flex gap-0.5">
          <Kbd>{isMac() ? "⌘" : "Ctrl"}</Kbd>
          <Kbd>K</Kbd>
        </span>
      </button>
      <Button
        variant="ghost"
        size="icon-sm"
        className="md:hidden"
        onClick={() => setOpen(true)}
        aria-label="Search"
      >
        <Search />
      </Button>
      <div className="flex items-center gap-1">
        <AssistantButton />
        <HealthIndicator />
        <ThemeToggle />
        <div className="ml-1">
          <UserMenu />
        </div>
      </div>
    </header>
  );
}
