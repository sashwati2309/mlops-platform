import { useId } from "react";
import { APP_NAME } from "@/lib/constants";
import { cn } from "@/lib/utils";

/**
 * Driftwise logomark: a violet tile with two waves — the faint reference distribution and the
 * live signal that has drifted away from it. Fixed colours so it reads on both themes.
 */
export function LogoMark({ className, title }: { className?: string; title?: string }) {
  // One id per logo: a shared one resolves to the first logo in the page, and the fill disappears
  // when that one is hidden (the sidebar on phones).
  const fill = useId();
  return (
    <svg
      viewBox="0 0 32 32"
      className={cn("size-7 shrink-0", className)}
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
    >
      {title && <title>{title}</title>}
      <defs>
        <linearGradient id={fill} x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#8b5cf6" />
          <stop offset="1" stopColor="#4f46e5" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill={`url(#${fill})`} />
      <rect
        x="0.5"
        y="0.5"
        width="31"
        height="31"
        rx="7.5"
        fill="none"
        stroke="#fff"
        strokeOpacity="0.18"
      />
      {/* Reference distribution (faint) and the live signal drifting above it. */}
      <path
        d="M6.5 21.5c2.6 0 3.4-4 6.2-4s3.3 4 6.1 4 3.6-4 6.7-4"
        fill="none"
        stroke="#fff"
        strokeOpacity="0.42"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M6.5 15c2.6 0 3.4-5 6.2-5s3.3 5 6.1 5 3.6-5 6.7-5"
        fill="none"
        stroke="#fff"
        strokeWidth="2.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function Logo({ className, collapsed }: { className?: string; collapsed?: boolean }) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <LogoMark title={collapsed ? APP_NAME : undefined} />
      {!collapsed && <span className="text-[15px] font-semibold tracking-tight">{APP_NAME}</span>}
    </span>
  );
}
