import { ScrollArea as ScrollPrimitive } from "radix-ui";
import * as React from "react";
import { cn } from "@/lib/utils";

export const ScrollArea = React.forwardRef<
  React.ComponentRef<typeof ScrollPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof ScrollPrimitive.Root> & {
    viewportRef?: React.Ref<HTMLDivElement>;
  }
>(({ className, children, viewportRef, ...props }, ref) => (
  <ScrollPrimitive.Root ref={ref} className={cn("relative overflow-hidden", className)} {...props}>
    <ScrollPrimitive.Viewport ref={viewportRef} className="size-full rounded-[inherit]">
      {children}
    </ScrollPrimitive.Viewport>
    <ScrollPrimitive.Scrollbar
      orientation="vertical"
      className="flex w-2.5 touch-none p-0.5 transition-colors select-none"
    >
      <ScrollPrimitive.Thumb className="relative flex-1 rounded-full bg-muted-foreground/25 hover:bg-muted-foreground/40" />
    </ScrollPrimitive.Scrollbar>
    <ScrollPrimitive.Scrollbar
      orientation="horizontal"
      className="flex h-2.5 touch-none flex-col p-0.5 select-none"
    >
      <ScrollPrimitive.Thumb className="relative flex-1 rounded-full bg-muted-foreground/25" />
    </ScrollPrimitive.Scrollbar>
    <ScrollPrimitive.Corner />
  </ScrollPrimitive.Root>
));
ScrollArea.displayName = "ScrollArea";
