import { History } from "lucide-react";
import { useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { EventItem } from "@/components/common/event-item";
import { ErrorState } from "@/components/common/states";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import { Segmented } from "@/components/ui/segmented";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { useEvents, useModels } from "@/lib/api/hooks";
import type { Event, EventSeverity } from "@/lib/api/types";
import { formatDate, formatDayHeading, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

const TYPE_GROUPS = [
  { value: "all", label: "All events" },
  { value: "model", label: "Models & versions" },
  { value: "drift", label: "Drift" },
  { value: "retrain", label: "Retraining" },
  { value: "job", label: "Job failures" },
  { value: "dataset", label: "Datasets" },
  { value: "policy", label: "Policies" },
  { value: "api_key", label: "API keys" },
  { value: "user", label: "Users" },
  { value: "alert_channel", label: "Alert channels" },
];

const PAGE = 40;

export default function ActivityPage() {
  const [params, setParams] = useSearchParams();
  const models = useModels();
  const model = params.get("model") ?? "all";
  const [severity, setSeverity] = useState<EventSeverity | "all">("all");
  const [type, setType] = useState("all");
  const [limit, setLimit] = useState(PAGE);
  const events = useEvents({
    model: model === "all" ? undefined : model,
    severity: severity === "all" ? undefined : severity,
    type: type === "all" ? undefined : type,
    limit,
  });

  const groups = useMemo(() => {
    const out: { day: string; items: Event[] }[] = [];
    for (const e of events.data?.items ?? []) {
      const day = formatDate(e.created_at, "yyyy-MM-dd");
      const last = out.at(-1);
      if (last?.day === day) last.items.push(e);
      else out.push({ day, items: [e] });
    }
    return out;
  }, [events.data]);

  const reset = () => setLimit(PAGE);

  return (
    <>
      <PageHeader
        title="Activity"
        description="An audit trail of everything that happened: training, promotions, drift, retrains, policy changes and access management."
      />
      <Card className="mb-4 flex flex-wrap items-center gap-2 p-3">
        <Segmented
          label="Filter by severity"
          value={severity}
          onChange={(v) => {
            setSeverity(v);
            reset();
          }}
          options={(["all", "info", "success", "warning", "error"] as const).map((s) => ({
            value: s,
            label: <span className="capitalize">{s}</span>,
          }))}
        />
        <div className="flex flex-wrap gap-2 sm:ml-auto">
          <Select
            value={type}
            onValueChange={(v) => {
              setType(v);
              reset();
            }}
          >
            <SelectTrigger size="sm" className="w-48" aria-label="Filter by event type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {TYPE_GROUPS.map((t) => (
                <SelectItem key={t.value} value={t.value}>
                  {t.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select
            value={model}
            onValueChange={(v) => {
              setParams(v === "all" ? {} : { model: v }, { replace: true });
              reset();
            }}
          >
            <SelectTrigger size="sm" className="w-56" aria-label="Filter by model">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All models</SelectItem>
              {(models.data ?? []).map((m) => (
                <SelectItem key={m.name} value={m.name}>
                  {m.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </Card>

      {events.isError ? (
        <Card>
          <ErrorState error={events.error} onRetry={() => events.refetch()} />
        </Card>
      ) : events.isPending ? (
        <Card className="space-y-5 p-6">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="flex gap-3">
              <Skeleton className="size-7 rounded-full" />
              <div className="flex-1 space-y-2">
                <Skeleton className="h-3.5 w-1/2" />
                <Skeleton className="h-3 w-3/4" />
              </div>
            </div>
          ))}
        </Card>
      ) : groups.length === 0 ? (
        <Card>
          <EmptyState
            icon={History}
            title="No events match"
            description="Try a different filter — or come back after the next drift check."
          />
        </Card>
      ) : (
        <div className="space-y-6">
          {groups.map((g) => (
            <section key={g.day} aria-label={formatDayHeading(g.items[0]!.created_at)}>
              <h2 className="sticky top-14 z-10 -mx-1 mb-2 bg-background/90 px-1 py-1.5 text-xs font-semibold tracking-wider text-muted-foreground uppercase backdrop-blur">
                {formatDayHeading(g.items[0]!.created_at)}{" "}
                <span className="font-normal tracking-normal normal-case">
                  · {g.items.length} events
                </span>
              </h2>
              <Card className="p-5">
                <ol className="relative space-y-5 before:absolute before:top-2 before:bottom-2 before:left-3.5 before:w-px before:bg-border">
                  {g.items.map((e) => (
                    <li key={e.id}>
                      <EventItem event={e} />
                    </li>
                  ))}
                </ol>
              </Card>
            </section>
          ))}
          <div
            className={cn(
              "flex flex-col items-center gap-2 pb-4",
              events.isPlaceholderData && "opacity-60",
            )}
          >
            <p className="text-xs text-muted-foreground">
              Showing {formatNumber(events.data.items.length)} of {formatNumber(events.data.total)}
            </p>
            {events.data.items.length < events.data.total && (
              <Button
                size="sm"
                variant="secondary"
                onClick={() => setLimit((l) => l + PAGE)}
                loading={events.isFetching}
              >
                Load older events
              </Button>
            )}
          </div>
        </div>
      )}
    </>
  );
}
