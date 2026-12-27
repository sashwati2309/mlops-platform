import type { ComponentType } from "react";
import { createBrowserRouter, createMemoryRouter, Navigate, type RouteObject } from "react-router";
import { AppShell } from "@/components/layout/app-shell";
import type { RouteHandle } from "@/components/layout/topbar";
import { FullPageLoader, RequireAuth } from "@/components/common/require-auth";
import { FeatureGate } from "@/components/common/feature-gate";
import type { FeatureKey } from "@/lib/api/types";
import { RouteErrorBoundary } from "@/pages/error-boundary";

type PageModule = { default: ComponentType };
const page = (load: () => Promise<PageModule>) => async () => ({
  Component: (await load()).default,
});
const h = (crumb: RouteHandle["crumb"]): RouteHandle => ({ crumb });
/** Routes of an optional part: a page that says so replaces them while it is switched off. */
const gated = (feature: FeatureKey, ...children: RouteObject[]): RouteObject => ({
  element: <FeatureGate feature={feature} />,
  children,
});

export { MODEL_TABS } from "@/lib/constants";

export const routes: RouteObject[] = [
  {
    path: "/login",
    lazy: page(() => import("@/pages/login")),
    errorElement: <RouteErrorBoundary />,
    // Shown while the first route's lazy module loads (also silences React Router's
    // "No HydrateFallback element provided" warning on every initial load).
    hydrateFallbackElement: <FullPageLoader />,
  },
  {
    path: "/",
    hydrateFallbackElement: <FullPageLoader />,
    element: (
      <RequireAuth>
        <AppShell />
      </RequireAuth>
    ),
    errorElement: <RouteErrorBoundary />,
    children: [
      {
        errorElement: <RouteErrorBoundary inline />,
        children: [
          {
            index: true,
            lazy: page(() => import("@/pages/overview")),
            handle: h(() => ({ label: "Overview" })),
          },
          gated("system_map", {
            path: "map",
            lazy: page(() => import("@/pages/live/system-map")),
            handle: h(() => ({ label: "System map" })),
          }),
          gated("live", {
            path: "live",
            lazy: page(() => import("@/pages/live/live")),
            handle: h(() => ({ label: "Live" })),
          }),
          {
            path: "models",
            handle: h(() => ({ label: "Models", to: "/models" })),
            children: [
              { index: true, lazy: page(() => import("@/pages/models/models-list")) },
              {
                path: ":name",
                handle: h((p) => ({ label: p.name ?? "", to: `/models/${p.name}` })),
                children: [
                  { index: true, lazy: page(() => import("@/pages/models/model-detail")) },
                  {
                    path: "compare",
                    lazy: page(() => import("@/pages/models/compare")),
                    handle: h(() => ({ label: "Compare" })),
                  },
                  {
                    path: "versions/:version",
                    lazy: page(() => import("@/pages/models/version-detail")),
                    handle: h((p) => [
                      { label: "Versions", to: `/models/${p.name}/versions` },
                      { label: `v${p.version}` },
                    ]),
                  },
                  gated("model_cards", {
                    path: "versions/:version/card",
                    lazy: page(() => import("@/pages/models/model-card")),
                    handle: h((p) => [
                      { label: "Versions", to: `/models/${p.name}/versions` },
                      { label: `v${p.version}`, to: `/models/${p.name}/versions/${p.version}` },
                      { label: "Model card" },
                    ]),
                  }),
                  gated("batch_scoring", {
                    path: "batch",
                    lazy: page(() => import("@/pages/models/batch")),
                    handle: h(() => ({ label: "Batch predictions" })),
                  }),
                  { path: ":tab", lazy: page(() => import("@/pages/models/model-detail")) },
                ],
              },
            ],
          },
          gated("experiments", {
            path: "experiments",
            lazy: page(() => import("@/pages/experiments/experiments")),
            handle: h(() => ({ label: "Experiments" })),
          }),
          gated("experiments", {
            path: "runs/:runId",
            lazy: page(() => import("@/pages/experiments/run-detail")),
            handle: h((p) => [
              { label: "Experiments", to: "/experiments" },
              { label: `Run ${p.runId?.slice(0, 8)}` },
            ]),
          }),
          {
            path: "jobs",
            handle: h(() => ({ label: "Jobs", to: "/jobs" })),
            children: [
              { index: true, lazy: page(() => import("@/pages/jobs/jobs-list")) },
              {
                path: ":id",
                lazy: page(() => import("@/pages/jobs/job-detail")),
                handle: h((p) => ({ label: `Job #${p.id}` })),
              },
            ],
          },
          {
            path: "monitoring",
            handle: h(() => ({ label: "Monitoring", to: "/monitoring" })),
            children: [
              { index: true, lazy: page(() => import("@/pages/monitoring/monitoring")) },
              {
                path: "reports/:id",
                lazy: page(() => import("@/pages/monitoring/report-detail")),
                handle: h((p) => ({ label: `Report #${p.id}` })),
              },
            ],
          },
          gated("playground", {
            path: "playground",
            lazy: page(() => import("@/pages/playground/playground")),
            handle: h(() => ({ label: "Playground" })),
          }),
          gated("connect", {
            path: "connect",
            lazy: page(() => import("@/pages/connect")),
            handle: h(() => ({ label: "Connect" })),
          }),
          {
            path: "datasets",
            handle: h(() => ({ label: "Datasets", to: "/datasets" })),
            children: [
              { index: true, lazy: page(() => import("@/pages/datasets/datasets-list")) },
              {
                path: ":id",
                lazy: page(() => import("@/pages/datasets/dataset-detail")),
                handle: h((p) => ({ label: `Dataset #${p.id}` })),
              },
            ],
          },
          {
            path: "activity",
            lazy: page(() => import("@/pages/activity")),
            handle: h(() => ({ label: "Activity" })),
          },
          {
            path: "settings",
            lazy: page(() => import("@/pages/settings/settings-layout")),
            handle: h(() => ({ label: "Settings", to: "/settings" })),
            children: [
              { index: true, element: <Navigate to="profile" replace /> },
              {
                path: "profile",
                lazy: page(() => import("@/pages/settings/profile")),
                handle: h(() => ({ label: "Profile" })),
              },
              {
                path: "appearance",
                lazy: page(() => import("@/pages/settings/appearance")),
                handle: h(() => ({ label: "Appearance" })),
              },
              {
                path: "api-keys",
                lazy: page(() => import("@/pages/settings/api-keys")),
                handle: h(() => ({ label: "API keys" })),
              },
              {
                path: "users",
                lazy: page(() => import("@/pages/settings/users")),
                handle: h(() => ({ label: "Users" })),
              },
              {
                path: "alerts",
                lazy: page(() => import("@/pages/settings/alerts")),
                handle: h(() => ({ label: "Alerts" })),
              },
              {
                path: "features",
                lazy: page(() => import("@/pages/settings/features")),
                handle: h(() => ({ label: "Features" })),
              },
              {
                path: "ai",
                lazy: page(() => import("@/pages/settings/ai")),
                handle: h(() => ({ label: "AI" })),
              },
              {
                path: "system",
                lazy: page(() => import("@/pages/settings/system")),
                handle: h(() => ({ label: "System" })),
              },
            ],
          },
          // Inline env checks (not IS_DEV/IS_MOCK) so production builds drop the gallery chunk.
          ...(import.meta.env.DEV || import.meta.env.VITE_API_MOCK === "true"
            ? [
                {
                  path: "__ui",
                  lazy: page(() => import("@/pages/dev/ui-gallery")),
                  handle: h(() => ({ label: "UI gallery" })),
                },
              ]
            : []),
          {
            path: "*",
            lazy: page(() => import("@/pages/not-found")),
            handle: h(() => ({ label: "Not found" })),
          },
        ],
      },
    ],
  },
];

export function createAppRouter() {
  return createBrowserRouter(routes, {
    basename: import.meta.env.BASE_URL.replace(/\/$/, "") || "/",
  });
}

export function createTestRouter(initialEntries: string[]) {
  return createMemoryRouter(routes, { initialEntries });
}
