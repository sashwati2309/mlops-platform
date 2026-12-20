import {
  Boxes,
  Database,
  FlaskConical,
  History,
  LayoutDashboard,
  Radar,
  Settings,
  SquareTerminal,
  Workflow,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  /** Extra search terms for the command palette. */
  keywords?: string[];
  end?: boolean;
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
        keywords: ["predict", "inference", "serve"],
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
