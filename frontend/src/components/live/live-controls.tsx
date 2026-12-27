import type { UseQueryResult } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useModels } from "@/lib/api/hooks";
import type { Live } from "@/lib/api/types";
import { formatDuration } from "@/lib/format";
import { cn } from "@/lib/utils";

const ALL = "all";

/** The model in view, kept in the URL (`?model=`); undefined = the whole fleet. */
export function useModelParam(): [string | undefined, (model: string | undefined) => void] {
  const [params, setParams] = useSearchParams();
  return [
    params.get("model") || undefined,
    (model) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          if (model) next.set("model", model);
          else next.delete("model");
          return next;
        },
        { replace: true },
      ),
  ];
}

/** "Updated 2s ago", counted every second on its own so that nothing else renders again. */
function Freshness({
  live,
  paused,
}: {
  live: Pick<UseQueryResult<Live>, "dataUpdatedAt" | "failureCount" | "isError">;
  paused: boolean;
}) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const failing = live.failureCount > 0 || live.isError;
  const age = Math.max(0, Math.round((now - live.dataUpdatedAt) / 1000));
  return (
    <p className="flex items-center gap-2 text-xs text-muted-foreground">
      <span
        aria-hidden
        className={cn(
          "size-2 shrink-0 rounded-full",
          failing
            ? "bg-warning"
            : paused
              ? "bg-muted-foreground/60"
              : "animate-pulse-ring bg-success text-success",
        )}
      />
      <span className="tabular min-w-32">
        {failing ? "Reconnecting" : paused ? "Paused" : "Live"}
        {live.dataUpdatedAt > 0 && ` · updated ${age < 1 ? "now" : `${formatDuration(age)} ago`}`}
      </span>
    </p>
  );
}

export function LiveControls({
  live,
  paused,
  onPausedChange,
  model,
  onModelChange,
}: {
  live: Pick<UseQueryResult<Live>, "dataUpdatedAt" | "failureCount" | "isError">;
  paused: boolean;
  onPausedChange: (paused: boolean) => void;
  model: string | undefined;
  onModelChange: (model: string | undefined) => void;
}) {
  const models = useModels();
  return (
    <>
      <Freshness live={live} paused={paused} />
      <Button variant="secondary" size="sm" onClick={() => onPausedChange(!paused)}>
        {paused ? <Play /> : <Pause />} {paused ? "Resume" : "Pause"}
      </Button>
      <Select value={model ?? ALL} onValueChange={(v) => onModelChange(v === ALL ? undefined : v)}>
        <SelectTrigger size="sm" className="w-full sm:w-56" aria-label="Model">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={ALL}>All models</SelectItem>
          {(models.data ?? []).map((m) => (
            <SelectItem key={m.name} value={m.name}>
              {m.display_name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </>
  );
}
