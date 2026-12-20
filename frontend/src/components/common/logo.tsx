import { APP_NAME } from "@/lib/constants";
import { cn } from "@/lib/utils";

/**
 * Driftwise logomark: a rounded square holding a drifting wave that loops back on itself —
 * the closed loop (train → serve → monitor → retrain). Uses currentColor-free gradients so it
 * reads on both themes.
 */
export function LogoMark({ className, title }: { className?: string; title?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      className={cn("size-7 shrink-0", className)}
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
    >
      {title && <title>{title}</title>}
      <defs>
        <linearGradient id="dw-bg" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#8b5cf6" />
          <stop offset="1" stopColor="#4f46e5" />
        </linearGradient>
        <linearGradient id="dw-wave" x1="6" y1="0" x2="26" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#fff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#fff" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill="url(#dw-bg)" />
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
      <path
        d="M6.5 18.5c2.6 0 3.4-5 6.2-5s3.3 5 6.1 5 3.6-5 6.7-5"
        fill="none"
        stroke="url(#dw-wave)"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M22.4 22.6a8.4 8.4 0 0 1-13.6-1.2"
        fill="none"
        stroke="#fff"
        strokeOpacity="0.5"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M22.9 19.6l-.4 3.1-3-.6"
        fill="none"
        stroke="#fff"
        strokeOpacity="0.5"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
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
