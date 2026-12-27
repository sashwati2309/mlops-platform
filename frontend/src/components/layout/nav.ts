import {
  Boxes,
  Database,
  FlaskConical,
  History,
  LayoutDashboard,
  Plug,
  Radar,
  RadioTower,
  Settings,
  SquareTerminal,
  Waypoints,
  Workflow,
  type LucideIcon,
} from "lucide-react";
import { useFeatures } from "@/lib/api/hooks";
import type { FeatureKey } from "@/lib/api/types";

export interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  /** Extra search terms for the command palette. */
  keywords?: string[];
  end?: boolean;
  /** Hidden while this optional part is switched off (Settings → Features). */
  feature?: FeatureKey;
}

export interface NavGroup {
  label: string | null;
  items: NavItem[];
}

export const NAV: NavGroup[] = [
  {
    label: null,
    items: [
      {
        to: "/",
        label: "Overview",
        icon: LayoutDashboard,
        end: true,
        keywords: ["home", "dashboard"],
      },
      {
        to: "/map",
        label: "System map",
        icon: Waypoints,
        feature: "system_map",
        keywords: ["loop", "architecture", "status"],
      },
      {
        to: "/live",
        label: "Live",
        icon: RadioTower,
        feature: "live",
        keywords: ["now", "traffic", "latency", "requests"],
      },
    ],
  },
  {
    label: "Build",
    items: [
      {
        to: "/models",
        label: "Models",
        icon: Boxes,
        keywords: ["registry", "versions", "champion"],
      },
      {
        to: "/experiments",
        label: "Experiments",
        icon: FlaskConical,
        feature: "experiments",
        keywords: ["runs", "mlflow"],
      },
      {
        to: "/datasets",
        label: "Datasets",
        icon: Database,
        keywords: ["reference", "upload", "csv"],
      },
    ],
  },
  {
    label: "Operate",
    items: [
      { to: "/jobs", label: "Jobs", icon: Workflow, keywords: ["training", "queue", "logs"] },
      { to: "/monitoring", label: "Monitoring", icon: Radar, keywords: ["drift", "psi", "ks"] },
      {
        to: "/playground",
        label: "Playground",
        icon: SquareTerminal,
        feature: "playground",
        keywords: ["predict", "inference", "serve"],
      },
      {
        to: "/connect",
        label: "Connect",
        icon: Plug,
        feature: "connect",
        keywords: ["api", "curl", "python", "javascript", "client", "code"],
      },
    ],
  },
  {
    label: "Workspace",
    items: [
      { to: "/activity", label: "Activity", icon: History, keywords: ["events", "audit", "log"] },
      {
        to: "/settings",
        label: "Settings",
        icon: Settings,
        keywords: ["api keys", "users", "theme", "profile"],
      },
    ],
  },
];

/** The navigation without the parts that are switched off. */
export function useNav(): NavGroup[] {
  const { data } = useFeatures();
  const shown = (i: NavItem) =>
    !i.feature || !data || data.some((f) => f.key === i.feature && f.enabled);
  return NAV.map((g) => ({ ...g, items: g.items.filter(shown) })).filter((g) => g.items.length);
}
