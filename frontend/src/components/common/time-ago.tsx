import { useEffect, useState } from "react";
import { formatDateTime, formatRelative } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Relative time that refreshes every 30s, with the absolute timestamp in a title + <time>. */
export function TimeAgo({
  value,
  className,
}: {
  value: string | null | undefined;
  className?: string;
}) {
  const [, tick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => tick((n) => n + 1), 30_000);
    return () => clearInterval(id);
  }, []);
  if (!value) return <span className={cn("text-muted-foreground", className)}>—</span>;
  return (
    <time
      dateTime={value}
      title={formatDateTime(value)}
      className={cn("whitespace-nowrap", className)}
    >
      {formatRelative(value)}
    </time>
  );
}
