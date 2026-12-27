import { CircleAlert, CircleCheck, Info, Lightbulb, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { useFeature, useInsights } from "@/lib/api/hooks";
import type { InsightTarget, InsightTone, Insights } from "@/lib/api/types";
import { cn } from "@/lib/utils";

const TONE = {
  warning: { icon: CircleAlert, className: "text-warning", label: "Needs attention" },
  good: { icon: CircleCheck, className: "text-success", label: "Good" },
  info: { icon: Info, className: "text-muted-foreground", label: "Note" },
} satisfies Record<InsightTone, { icon: typeof Info; className: string; label: string }>;

const FALLBACK: Record<string, string> = {
  ai_limit_reached: "This month's AI token limit is used up.",
  ai_notes_rejected: "The AI's notes used numbers that are not in the data, so they are not shown.",
  ai_unavailable: "The AI service did not answer.",
  ai_rate_limited: "The AI service is rate limiting.",
  ai_auth_failed: "The AI service refused its key.",
  ai_secret_unreadable: "The stored AI key cannot be read.",
};

function sourceHint(data: Insights): string {
  if (data.source === "ai")
    return `Written by ${data.model ?? "the connected AI"} from the same numbers as the rules. Numbers not in the data are filtered out.`;
  const why = data.fallback_reason ? FALLBACK[data.fallback_reason] : null;
  return why
    ? `${why} These notes come from fixed rules.`
    : "Fixed rules turn the numbers on this page into notes. No AI service is involved.";
}

/**
 * Short notes next to a chart or table (feature `ai_insights`). Labelled "Rule-based" or "AI";
 * shows nothing while the switch is off or when the notes can't be loaded.
 */
export function InsightNotes({ target, className }: { target: InsightTarget; className?: string }) {
  const on = useFeature("ai_insights") === true;
  const insights = useInsights(target, on);
  if (!on || insights.isError) return null;
  const data = insights.data;
  return (
    <Card className={cn("p-4", className)} role="region" aria-label="Insights">
      <div className="flex items-center gap-2">
        {data?.source === "ai" ? (
          <Sparkles className="size-4 text-brand" aria-hidden />
        ) : (
          <Lightbulb className="size-4 text-muted-foreground" aria-hidden />
        )}
        <h2 className="text-[13px] font-semibold">Insights</h2>
        {data && (
          <Tooltip content={sourceHint(data)}>
            <Badge
              variant={data.source === "ai" ? "brand" : "neutral"}
              tabIndex={0}
              aria-label={`${data.label}: ${sourceHint(data)}`}
            >
              {data.label}
            </Badge>
          </Tooltip>
        )}
      </div>
      {insights.isPending ? (
        <div className="mt-3 space-y-2" aria-hidden>
          <Skeleton className="h-4 w-11/12" />
          <Skeleton className="h-4 w-2/3" />
        </div>
      ) : data && data.notes.length ? (
        <ul className="mt-2.5 space-y-1.5">
          {data.notes.map((note, i) => {
            const tone = TONE[note.tone] ?? TONE.info;
            return (
              <li key={i} className="flex gap-2 text-[13px] leading-snug">
                <tone.icon
                  className={cn("mt-0.5 size-3.5 shrink-0", tone.className)}
                  aria-label={tone.label}
                />
                <span>{note.text}</span>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="mt-2 text-[13px] text-muted-foreground">Nothing to point out.</p>
      )}
    </Card>
  );
}
