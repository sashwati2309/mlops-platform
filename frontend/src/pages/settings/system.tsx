import {
  BookOpen,
  Box,
  Database,
  ExternalLink,
  FlaskConical,
  HardDrive,
  NotebookPen,
  Server,
  Workflow,
} from "lucide-react";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useNotebookLink, useSystemHealth, useSystemInfo } from "@/lib/api/hooks";
import { IS_DEV, IS_STATIC_DEMO } from "@/lib/env";
import { formatDuration, formatMs } from "@/lib/format";

const COMPONENTS = {
  database: { label: "Application database", icon: Database },
  mlflow: { label: "MLflow tracking & registry", icon: FlaskConical },
  worker: { label: "Job worker & scheduler", icon: Workflow },
} as const;

export default function SystemSettings() {
  const health = useSystemHealth();
  const info = useSystemInfo();
  const notebookUrl = useNotebookLink();
  const links = info.data
    ? [
        {
          label: "MLflow UI",
          href: info.data.mlflow_ui_url,
          icon: FlaskConical,
          description: "Experiments, runs and the model registry",
        },
        {
          label: "Object storage console",
          href: info.data.object_store_console_url,
          icon: HardDrive,
          description: "Artifact storage (S3-compatible)",
        },
        ...(notebookUrl
          ? [
              {
                label: "JupyterLab",
                href: `${notebookUrl}/lab`,
                icon: NotebookPen,
                description: "Notebooks for exploring data; has its own token or password",
              },
            ]
          : []),
        {
          label: "API reference",
          href: "/api/docs",
          icon: BookOpen,
          description: "Interactive OpenAPI docs (Swagger UI)",
        },
        // The web container keeps /metrics private; only the dev server forwards it.
        ...(IS_DEV
          ? [
              {
                label: "Prometheus metrics",
                href: "/metrics",
                icon: Server,
                description: "Request, prediction, drift and job metrics",
              },
            ]
          : []),
      ].filter((l) => l.href) // an empty address means that the service is not published
    : [];
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Health</CardTitle>
            <CardDescription>Refreshes every 30 seconds</CardDescription>
          </div>
          {health.data && (
            <StatusBadge
              status={health.data.status === "healthy" ? "up" : health.data.status}
              label={health.data.status === "healthy" ? "All systems operational" : undefined}
            />
          )}
        </CardHeader>
        <CardContent>
          {health.isError ? (
            <ErrorState compact error={health.error} onRetry={() => health.refetch()} />
          ) : health.isPending ? (
            <Skeleton className="h-40" />
          ) : (
            <ul className="divide-y divide-border rounded-lg border border-border">
              {(Object.keys(COMPONENTS) as (keyof typeof COMPONENTS)[]).map((key) => {
                const c = health.data.components[key];
                const meta = COMPONENTS[key];
                return (
                  <li key={key} className="flex flex-wrap items-center gap-3 px-4 py-3">
                    <span className="flex size-8 items-center justify-center rounded-lg bg-muted">
                      <meta.icon className="size-4 text-muted-foreground" aria-hidden />
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-[13px] font-medium">{meta.label}</p>
                      <p className="truncate text-xs text-muted-foreground">{c.detail ?? "—"}</p>
                    </div>
                    {c.latency_ms !== null && (
                      <span className="tabular text-xs text-muted-foreground">
                        {formatMs(c.latency_ms)}
                      </span>
                    )}
                    <StatusBadge status={c.status} />
                  </li>
                );
              })}
            </ul>
          )}
        </CardContent>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Build</CardTitle>
          </CardHeader>
          <CardContent>
            {info.data && health.data ? (
              <dl className="grid grid-cols-2 gap-4 text-[13px]">
                {[
                  ["Product", info.data.app_name],
                  ["Version", `v${info.data.version}`],
                  ["Environment", info.data.environment],
                  ["Uptime", formatDuration(health.data.uptime_s)],
                  ["Demo mode", info.data.demo_mode ? "On" : "Off"],
                  ["Console", `v${info.data.version} · React`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt className="text-xs text-muted-foreground">{k}</dt>
                    <dd className="mt-0.5 font-medium capitalize">{v}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <Skeleton className="h-28" />
            )}
          </CardContent>
        </Card>
        {!IS_STATIC_DEMO && (
          <Card>
            <CardHeader>
              <CardTitle>Platform links</CardTitle>
            </CardHeader>
            <CardContent>
              <ul className="space-y-1">
                {links.map((l) => (
                  <li key={l.label}>
                    <a
                      href={l.href}
                      target="_blank"
                      rel="noreferrer noopener"
                      className="group flex items-center gap-3 rounded-lg px-2 py-2 transition-colors outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <l.icon className="size-4 text-muted-foreground" aria-hidden />
                      <span className="min-w-0 flex-1">
                        <span className="block text-[13px] font-medium">{l.label}</span>
                        <span className="block truncate text-xs text-muted-foreground">
                          {l.description}
                        </span>
                      </span>
                      <ExternalLink
                        className="size-3.5 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100"
                        aria-hidden
                      />
                      <span className="sr-only">(opens in a new tab)</span>
                    </a>
                  </li>
                ))}
                {!links.length && <Skeleton className="h-28" />}
              </ul>
              <p className="mt-3 flex items-center gap-1.5 text-[11px] text-muted-foreground">
                <Box className="size-3" aria-hidden /> Links come from the server&apos;s
                DRIFTWISE_MLFLOW_UI_URL, DRIFTWISE_OBJECT_STORE_CONSOLE_URL and
                DRIFTWISE_NOTEBOOK_URL settings.
              </p>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
