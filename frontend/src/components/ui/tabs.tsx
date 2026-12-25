import { Tabs as TabsPrimitive } from "radix-ui";
import * as React from "react";
import { cn } from "@/lib/utils";

export const Tabs = TabsPrimitive.Root;

/**
 * Page-level tabs (underline) or a compact segmented control (pill).
 *
 * Underline tabs scroll sideways inside themselves when they don't fit (phones): the edges that
 * hide more tabs fade out, and the active tab is scrolled into view — the page itself never
 * scrolls horizontally.
 */
export function TabsList({
  className,
  variant = "underline",
  ...props
}: React.ComponentPropsWithoutRef<typeof TabsPrimitive.List> & { variant?: "underline" | "pill" }) {
  if (variant === "pill")
    return (
      <TabsPrimitive.List
        className={cn(
          "inline-flex items-center gap-0.5 rounded-lg border border-border bg-muted/60 p-0.5",
          className,
        )}
        data-variant={variant}
        {...props}
      />
    );
  return <ScrollingTabsList className={className} {...props} />;
}

/** Width of the fade at an edge that hides more tabs. */
const FADE_PX = 28;

function ScrollingTabsList({
  className,
  style,
  ...props
}: React.ComponentPropsWithoutRef<typeof TabsPrimitive.List>) {
  const ref = React.useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = React.useState({ start: false, end: false });

  // Bring the active tab into view when it changes (e.g. /models/x/policy opened directly on a
  // phone) or when the bar's layout changes (fonts, a count badge) — never on the user's own scroll.
  const reveal = React.useCallback(() => {
    const el = ref.current;
    const tab = el?.querySelector<HTMLElement>('[role="tab"][data-state="active"]');
    if (!el || !tab) return;
    const left = tab.offsetLeft;
    const right = left + tab.offsetWidth;
    if (left < el.scrollLeft + FADE_PX) el.scrollLeft = Math.max(0, left - FADE_PX);
    else if (right > el.scrollLeft + el.clientWidth - FADE_PX)
      el.scrollLeft = right - el.clientWidth + FADE_PX;
  }, []);

  React.useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const max = el.scrollWidth - el.clientWidth;
      const start = el.scrollLeft > 1;
      const end = el.scrollLeft < max - 1;
      setOverflow((o) => (o.start === start && o.end === end ? o : { start, end }));
    };
    const relayout = () => {
      reveal();
      update();
    };
    relayout();
    el.addEventListener("scroll", update, { passive: true });
    // Watch the bar and every tab: tabs can grow without the bar itself changing size.
    const ro = new ResizeObserver(relayout);
    const observeAll = () => {
      ro.disconnect();
      ro.observe(el);
      for (const child of Array.from(el.children)) ro.observe(child);
    };
    observeAll();
    const mo = new MutationObserver(() => {
      observeAll();
      relayout();
    });
    // Children added/removed, or the active tab changed (Radix sets data-state).
    mo.observe(el, { childList: true, subtree: true, attributeFilter: ["data-state"] });
    return () => {
      el.removeEventListener("scroll", update);
      ro.disconnect();
      mo.disconnect();
    };
  }, [reveal]);

  const mask =
    overflow.start || overflow.end
      ? `linear-gradient(to right, ${overflow.start ? "transparent" : "#000"}, #000 ${
          overflow.start ? FADE_PX : 0
        }px, #000 calc(100% - ${overflow.end ? FADE_PX : 0}px), ${
          overflow.end ? "transparent" : "#000"
        })`
      : undefined;

  return (
    <TabsPrimitive.List
      ref={ref}
      className={cn(
        "relative flex [scrollbar-width:none] items-center gap-1 overflow-x-auto overscroll-x-contain border-b border-border [&::-webkit-scrollbar]:hidden",
        className,
      )}
      data-variant="underline"
      data-overflow-start={overflow.start || undefined}
      data-overflow-end={overflow.end || undefined}
      style={{ maskImage: mask, WebkitMaskImage: mask, ...style }}
      {...props}
    />
  );
}

export function TabsTrigger({
  className,
  ...props
}: React.ComponentPropsWithoutRef<typeof TabsPrimitive.Trigger>) {
  return (
    <TabsPrimitive.Trigger
      className={cn(
        "inline-flex shrink-0 items-center gap-1.5 text-[13px] font-medium whitespace-nowrap text-muted-foreground transition-colors outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-3.5",
        // underline style (default)
        "[[data-variant=underline]_&]:relative [[data-variant=underline]_&]:-mb-px [[data-variant=underline]_&]:border-b-2 [[data-variant=underline]_&]:border-transparent [[data-variant=underline]_&]:px-3 [[data-variant=underline]_&]:py-2.5 [[data-variant=underline]_&]:data-[state=active]:border-primary [[data-variant=underline]_&]:data-[state=active]:text-foreground",
        // pill style
        "[[data-variant=pill]_&]:h-7 [[data-variant=pill]_&]:rounded-md [[data-variant=pill]_&]:px-2.5 [[data-variant=pill]_&]:data-[state=active]:bg-card [[data-variant=pill]_&]:data-[state=active]:text-foreground [[data-variant=pill]_&]:data-[state=active]:shadow-sm",
        className,
      )}
      {...props}
    />
  );
}

export function TabsContent({
  className,
  ...props
}: React.ComponentPropsWithoutRef<typeof TabsPrimitive.Content>) {
  return (
    <TabsPrimitive.Content
      className={cn("outline-none data-[state=active]:animate-fade-in", className)}
      {...props}
    />
  );
}
