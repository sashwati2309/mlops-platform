import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router";
import { Logo } from "@/components/common/logo";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { STORAGE_KEYS } from "@/lib/constants";
import { CommandPaletteProvider } from "./command-palette";
import { EnvironmentBadge, Sidebar, SidebarNav } from "./sidebar";
import { Topbar } from "./topbar";

function readCollapsed(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEYS.sidebar) === "collapsed";
  } catch {
    return false;
  }
}

export function AppShell() {
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const reduceMotion = useReducedMotion();

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEYS.sidebar, collapsed ? "collapsed" : "expanded");
    } catch {
      /* ignore */
    }
  }, [collapsed]);

  // Scroll to top on page change (not on tab/query changes).
  const pageKey = location.pathname.split("/").slice(0, 3).join("/");
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [pageKey]);

  return (
    <CommandPaletteProvider>
      <a
        href="#main"
        className="sr-only z-50 rounded-md bg-primary px-3 py-2 text-primary-foreground focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>
      <div className="flex min-h-dvh">
        <Sidebar collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} />
        <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
          <SheetContent side="left" className="p-0">
            <SheetTitle className="sr-only">Navigation</SheetTitle>
            <SheetDescription className="sr-only">Main navigation</SheetDescription>
            <div className="flex h-14 items-center px-4">
              <Logo />
            </div>
            <div className="flex-1 overflow-y-auto px-3 py-3">
              <SidebarNav onNavigate={() => setMobileOpen(false)} />
            </div>
            <div className="border-t border-sidebar-border p-3">
              <EnvironmentBadge />
            </div>
          </SheetContent>
        </Sheet>
        <div className="flex min-w-0 flex-1 flex-col">
          <Topbar onOpenMobileNav={() => setMobileOpen(true)} />
          <main id="main" tabIndex={-1} className="flex-1 outline-none">
            <motion.div
              key={pageKey}
              initial={reduceMotion ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
              className="mx-auto w-full max-w-[1400px] px-4 py-6 md:px-6 lg:px-8 lg:py-8"
            >
              <Outlet />
            </motion.div>
          </main>
        </div>
      </div>
    </CommandPaletteProvider>
  );
}
