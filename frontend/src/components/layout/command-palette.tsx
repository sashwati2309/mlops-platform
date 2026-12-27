import { Command } from "cmdk";
import { Boxes, LogOut, Moon, Play, Plus, Radar, Sun, Upload, Workflow } from "lucide-react";
import { Dialog as DialogPrimitive } from "radix-ui";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router";
import { StatusDot } from "@/components/common/status-badge";
import { Kbd } from "@/components/ui/kbd";
import { useFeature, useModels } from "@/lib/api/hooks";
import { useAuth } from "@/lib/auth";
import { useTheme } from "@/lib/theme";
import { useNav } from "./nav";

interface PaletteContextValue {
  open: boolean;
  setOpen: (open: boolean) => void;
}

const PaletteContext = createContext<PaletteContextValue>({ open: false, setOpen: () => {} });
export const useCommandPalette = () => useContext(PaletteContext);

export const isMac = () =>
  typeof navigator !== "undefined" &&
  /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

export function CommandPaletteProvider({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const value = useMemo(() => ({ open, setOpen }), [open]);
  return (
    <PaletteContext.Provider value={value}>
      {children}
      <CommandPalette open={open} onOpenChange={setOpen} />
    </PaletteContext.Provider>
  );
}

const itemClass =
  "flex h-9 cursor-default select-none items-center gap-3 rounded-md px-2.5 text-[13px] text-foreground outline-none data-[selected=true]:bg-accent [&_svg]:size-4 [&_svg]:shrink-0 [&_svg]:text-muted-foreground";
const groupClass =
  "[&_[cmdk-group-heading]]:px-2.5 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:pt-3 [&_[cmdk-group-heading]]:text-[11px] [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wider [&_[cmdk-group-heading]]:text-muted-foreground";

function CommandPalette({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const navigate = useNavigate();
  const { resolvedTheme, toggleTheme } = useTheme();
  const { logout, can } = useAuth();
  const models = useModels();
  const nav = useNav();
  const playground = useFeature("playground");

  const run = useCallback(
    (fn: () => void) => {
      onOpenChange(false);
      // Let the dialog close before navigating so focus restores cleanly.
      setTimeout(fn, 0);
    },
    [onOpenChange],
  );

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-50 bg-black/50 backdrop-blur-[2px] data-[state=open]:animate-fade-in" />
        <DialogPrimitive.Content
          className="fixed top-[14vh] left-1/2 z-50 w-[calc(100vw-2rem)] max-w-xl -translate-x-1/2 overflow-hidden rounded-xl border border-border-strong bg-popover shadow-lg outline-none data-[state=open]:animate-scale-in"
          aria-describedby={undefined}
        >
          <DialogPrimitive.Title className="sr-only">Command palette</DialogPrimitive.Title>
          <Command label="Command palette" loop className="flex flex-col">
            <div className="flex items-center gap-2 border-b border-border px-4">
              <Command.Input
                placeholder="Search pages, models and actions…"
                className="h-12 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground"
              />
              <Kbd>Esc</Kbd>
            </div>
            <Command.List className="max-h-[min(60vh,420px)] overflow-y-auto p-1.5">
              <Command.Empty className="py-10 text-center text-[13px] text-muted-foreground">
                No results found.
              </Command.Empty>
              <Command.Group heading="Actions" className={groupClass}>
                {can("train") && (
                  <Command.Item
                    className={itemClass}
                    onSelect={() => run(() => navigate("/jobs?launch=train"))}
                    keywords={["train", "job", "launch"]}
                  >
                    <Play /> New training job
                  </Command.Item>
                )}
                {can("train") && (
                  <Command.Item
                    className={itemClass}
                    onSelect={() => run(() => navigate("/models?create=1"))}
                    keywords={["create", "register"]}
                  >
                    <Plus /> Create model
                  </Command.Item>
                )}
                {playground !== false && (
                  <Command.Item
                    className={itemClass}
                    onSelect={() => run(() => navigate("/playground"))}
                    keywords={["predict", "try"]}
                  >
                    <Workflow /> Go to playground
                  </Command.Item>
                )}
                {can("train") && (
                  <Command.Item
                    className={itemClass}
                    onSelect={() => run(() => navigate("/jobs?launch=drift_check"))}
                    keywords={["drift", "check", "monitor"]}
                  >
                    <Radar /> Run drift check
                  </Command.Item>
                )}
                {can("upload") && (
                  <Command.Item
                    className={itemClass}
                    onSelect={() => run(() => navigate("/datasets?upload=1"))}
                    keywords={["csv", "upload"]}
                  >
                    <Upload /> Upload dataset
                  </Command.Item>
                )}
                <Command.Item
                  className={itemClass}
                  onSelect={() => run(toggleTheme)}
                  keywords={["theme", "dark", "light", "appearance"]}
                >
                  {resolvedTheme === "dark" ? <Sun /> : <Moon />} Switch to{" "}
                  {resolvedTheme === "dark" ? "light" : "dark"} theme
                </Command.Item>
              </Command.Group>
              <Command.Group heading="Pages" className={groupClass}>
                {nav
                  .flatMap((g) => g.items)
                  .map((item) => (
                    <Command.Item
                      key={item.to}
                      className={itemClass}
                      onSelect={() => run(() => navigate(item.to))}
                      keywords={item.keywords}
                      value={`page ${item.label}`}
                    >
                      <item.icon /> {item.label}
                    </Command.Item>
                  ))}
              </Command.Group>
              {models.data && models.data.length > 0 && (
                <Command.Group heading="Models" className={groupClass}>
                  {models.data.map((m) => (
                    <Command.Item
                      key={m.name}
                      className={itemClass}
                      value={`model ${m.name} ${m.display_name}`}
                      onSelect={() => run(() => navigate(`/models/${m.name}`))}
                    >
                      <Boxes />
                      <span className="truncate">{m.display_name}</span>
                      <span className="truncate font-mono text-xs text-muted-foreground">
                        {m.name}
                      </span>
                      <StatusDot status={m.drift_status} className="ml-auto" />
                    </Command.Item>
                  ))}
                </Command.Group>
              )}
              <Command.Group heading="Account" className={groupClass}>
                <Command.Item
                  className={itemClass}
                  onSelect={() =>
                    run(() => {
                      logout();
                      navigate("/login");
                    })
                  }
                >
                  <LogOut /> Sign out
                </Command.Item>
              </Command.Group>
            </Command.List>
            <div className="flex items-center gap-4 border-t border-border bg-subtle px-4 py-2 text-[11px] text-muted-foreground">
              <span className="flex items-center gap-1">
                <Kbd>↑</Kbd>
                <Kbd>↓</Kbd> navigate
              </span>
              <span className="flex items-center gap-1">
                <Kbd>↵</Kbd> select
              </span>
              <span className="ml-auto flex items-center gap-1">
                <Kbd>{isMac() ? "⌘" : "Ctrl"}</Kbd>
                <Kbd>K</Kbd> toggle
              </span>
            </div>
          </Command>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
