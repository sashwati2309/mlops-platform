import {
  Activity,
  Brain,
  Database,
  Radar,
  RefreshCcw,
  ShieldCheck,
  type LucideIcon,
} from "lucide-react";
import { Link } from "react-router";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import type { Stage, StageKey, Tone } from "@/lib/system-map";
import { cn } from "@/lib/utils";

const ICON: Record<StageKey, LucideIcon> = {
  data: Database,
  training: Brain,
  gate: ShieldCheck,
  serving: Activity,
  monitoring: Radar,
  retraining: RefreshCcw,
};

type Direction = "right" | "down" | "left" | "up";

/** Clockwise on wide screens: three boxes on top, three below, read from right to left. */
const PLACE: Record<StageKey, { cell: string; next: Direction }> = {
  data: { cell: "lg:col-start-1 lg:row-start-1", next: "right" },
  training: { cell: "lg:col-start-2 lg:row-start-1", next: "right" },
  gate: { cell: "lg:col-start-3 lg:row-start-1", next: "down" },
  serving: { cell: "lg:col-start-3 lg:row-start-2", next: "left" },
  monitoring: { cell: "lg:col-start-2 lg:row-start-2", next: "left" },
  retraining: { cell: "lg:col-start-1 lg:row-start-2", next: "up" },
};

const TONE_TEXT: Record<Tone, string> = {
  neutral: "text-muted-foreground",
  success: "text-success",
  warning: "text-warning",
  danger: "text-danger",
  info: "text-info",
};

/** Start, end and arrow head of a connector, as percentages of its box; and where the box sits. */
const LINE: Record<
  Direction,
  { box: string; ends: [number, number, number, number]; head: string }
> = {
  right: {
    box: "top-1/2 left-full h-4 w-14 -translate-y-1/2",
    ends: [8, 50, 84, 50],
    head: "right-1 top-1/2 -translate-y-1/2 rotate-45",
  },
  left: {
    box: "top-1/2 right-full h-4 w-14 -translate-y-1/2",
    ends: [92, 50, 16, 50],
    head: "left-1 top-1/2 -translate-y-1/2 -rotate-135",
  },
  down: {
    box: "top-full left-1/2 h-7 w-4 -translate-x-1/2 lg:h-20",
    ends: [50, 10, 50, 84],
    head: "bottom-1 left-1/2 -translate-x-1/2 rotate-135",
  },
  up: {
    box: "bottom-full left-1/2 h-20 w-4 -translate-x-1/2",
    ends: [50, 92, 50, 14],
    head: "top-1 left-1/2 -translate-x-1/2 -rotate-45",
  },
};

/** A thin arrow to the next box; dots travel along it only while something is moving. */
function Connector({
  direction,
  flowing,
  className,
}: {
  direction: Direction;
  flowing: boolean;
  className?: string;
}) {
  const { box, ends, head } = LINE[direction];
  const [x1, y1, x2, y2] = ends.map((n) => `${n}%`);
  const line = { x1, y1, x2, y2 };
  return (
    <span
      aria-hidden
      data-flowing={flowing}
      className={cn(
        "pointer-events-none absolute transition-colors duration-500",
        flowing ? "text-brand" : "text-muted-foreground/45",
        box,
        className,
      )}
    >
      <svg className="block size-full overflow-visible">
        <line {...line} stroke="currentColor" strokeWidth={1.5} opacity={flowing ? 0.35 : 1} />
        {flowing && (
          <line
            {...line}
            stroke="currentColor"
            strokeWidth={4.5}
            strokeLinecap="round"
            strokeDasharray="0 14"
            className="animate-flow"
          />
        )}
      </svg>
      <span
        className={cn("absolute size-1.5 border-t-[1.5px] border-r-[1.5px] border-current", head)}
      />
    </span>
  );
}

function StageBox({ stage, next, moving }: { stage: Stage; next: Stage; moving: boolean }) {
  const { cell, next: direction } = PLACE[stage.key];
  const Icon = ICON[stage.key];
  const flowing = stage.flowing && moving;
  const active = stage.status.tone === "info";
  return (
    <li className={cn("relative", cell)}>
      <div
        className={cn(
          "group relative flex h-full flex-col rounded-xl border bg-card p-4 shadow-xs transition-colors duration-300 hover:border-border-strong dark:shadow-none",
          active ? "border-info/50" : "border-border",
        )}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-brand">
              <Icon className="size-4" aria-hidden />
            </span>
            <h2 className="text-sm font-semibold">
              <Link
                to={stage.to}
                className="rounded-xl outline-none after:absolute after:inset-0 after:rounded-xl focus-visible:after:ring-2 focus-visible:after:ring-ring"
              >
                {stage.label}
              </Link>
            </h2>
          </div>
          <Badge variant={stage.status.tone} dot pulse={active && moving}>
            {stage.status.label}
          </Badge>
        </div>
        <p className="mt-4 flex flex-wrap items-baseline gap-x-1.5">
          <span className="tabular text-2xl font-semibold tracking-tight">{stage.value}</span>
          <span className="text-[13px] text-muted-foreground">{stage.unit}</span>
        </p>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          {stage.detail} {stage.when && <TimeAgo value={stage.when} />}
        </p>
        {stage.progress !== undefined && (
          <Progress
            value={stage.progress * 100}
            className="mt-2 h-1"
            indicatorClassName="bg-info"
            label={`${stage.label} progress`}
          />
        )}
        <span className="sr-only">
          Next: {next.label}
          {flowing && ", moving now"}.
        </span>
      </div>
      <Connector direction={direction} flowing={flowing} className="max-lg:hidden" />
      {stage.key !== "retraining" && (
        <Connector direction="down" flowing={flowing} className="lg:hidden" />
      )}
    </li>
  );
}

/**
 * The loop as an ordered list of six boxes: a column on phones, a ring on wide screens. One DOM for
 * both, so a screen reader hears the same story in the same order.
 */
export function SystemMap({
  stages,
  headline,
  moving,
}: {
  stages: Stage[];
  headline: { text: string; tone: Tone };
  /** False while paused: nothing on the map is known to be moving. */
  moving: boolean;
}) {
  return (
    <div className="relative">
      <p
        role="status"
        className="mb-4 flex justify-center lg:absolute lg:inset-x-0 lg:top-1/2 lg:mb-0 lg:-translate-y-1/2"
      >
        <span className="inline-flex max-w-full items-center gap-2 rounded-full border border-border bg-card px-3.5 py-1.5 text-[13px] font-medium shadow-xs lg:max-w-[calc(100%/3+3rem)]">
          <span
            aria-hidden
            className={cn(
              "size-2 shrink-0 rounded-full bg-current",
              TONE_TEXT[headline.tone],
              headline.tone === "info" && moving && "animate-pulse-ring",
            )}
          />
          <span className="truncate">{headline.text}</span>
        </span>
      </p>
      <ol
        aria-label="The loop, step by step"
        className="grid gap-7 lg:auto-rows-fr lg:grid-cols-3 lg:gap-x-14 lg:gap-y-20"
      >
        {stages.map((stage, i) => (
          <StageBox
            key={stage.key}
            stage={stage}
            next={stages[(i + 1) % stages.length]!}
            moving={moving}
          />
        ))}
      </ol>
      <p className="mt-3 text-center text-xs text-muted-foreground lg:hidden">
        Then it starts again with new data.
      </p>
    </div>
  );
}
