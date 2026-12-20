import { Bell, Boxes, Play, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { Heatmap } from "@/components/charts/heatmap";
import { HistogramOverlay } from "@/components/charts/histogram-overlay";
import { ImportanceBars } from "@/components/charts/importance-bars";
import { SERIES } from "@/components/charts/chart-kit";
import { MetricDelta } from "@/components/common/metric-delta";
import { StatusBadge } from "@/components/common/status-badge";
import { Avatar } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Breadcrumbs } from "@/components/ui/breadcrumbs";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { CodeBlock } from "@/components/ui/code-block";
import { DataTable } from "@/components/ui/data-table";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { EmptyState } from "@/components/ui/empty-state";
import { Input, Textarea } from "@/components/ui/input";
import { Kbd } from "@/components/ui/kbd";
import { Field, Label } from "@/components/ui/label";
import { PageHeader } from "@/components/ui/page-header";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Segmented } from "@/components/ui/segmented";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { StatCard } from "@/components/ui/stat-card";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip } from "@/components/ui/tooltip";

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-xs font-semibold tracking-wider text-muted-foreground uppercase">
        {title}
      </h2>
      {children}
    </section>
  );
}

const STATUSES = [
  "champion",
  "challenger",
  "candidate",
  "archived",
  "rejected",
  "healthy",
  "warning",
  "drifting",
  "running",
  "queued",
  "succeeded",
  "failed",
  "cancelled",
];

/** Dev-only gallery of every design-system component (route /__ui). */
export default function UiGalleryPage() {
  const [slider, setSlider] = useState([40]);
  const [seg, setSeg] = useState("day");
  return (
    <div className="space-y-10">
      <PageHeader
        eyebrow="Design system"
        title="Component gallery"
        description="Every primitive in both themes. Toggle the theme from the top bar to review contrast."
      />

      <Section title="Colour tokens">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
          {[
            "background",
            "card",
            "muted",
            "accent",
            "primary",
            "brand",
            "success",
            "warning",
            "danger",
            "info",
            "border",
            "border-strong",
          ].map((t) => (
            <div key={t} className="overflow-hidden rounded-lg border border-border">
              <div className="h-12" style={{ background: `var(--${t})` }} />
              <p className="px-2 py-1.5 font-mono text-[11px]">{t}</p>
            </div>
          ))}
          {SERIES.map((c, i) => (
            <div key={c} className="overflow-hidden rounded-lg border border-border">
              <div className="h-12" style={{ background: c }} />
              <p className="px-2 py-1.5 font-mono text-[11px]">chart-{i + 1}</p>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Typography">
        <Card className="space-y-2 p-5">
          <p className="text-2xl font-semibold tracking-tight">
            Models that notice when the world changes
          </p>
          <p className="text-sm">
            Body text — Inter Variable, 14px, with tabular numbers:{" "}
            <span className="tabular">1,234,567.89</span>
          </p>
          <p className="text-[13px] text-muted-foreground">
            Secondary text for descriptions and metadata.
          </p>
          <p className="font-mono text-xs">JetBrains Mono — iris-classifier · run 2ae8d094bc26</p>
        </Card>
      </Section>

      <Section title="Buttons">
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="primary">
            <Play /> Primary
          </Button>
          <Button>Secondary</Button>
          <Button variant="outline">Outline</Button>
          <Button variant="ghost">Ghost</Button>
          <Button variant="danger">
            <Trash2 /> Danger
          </Button>
          <Button variant="danger-ghost">Danger ghost</Button>
          <Button variant="link">Link</Button>
          <Button variant="primary" loading>
            Saving
          </Button>
          <Button disabled>Disabled</Button>
          <Button size="xs">XS</Button>
          <Button size="sm">SM</Button>
          <Button size="lg">LG</Button>
          <Button size="icon" aria-label="Add">
            <Plus />
          </Button>
        </div>
      </Section>

      <Section title="Badges & status">
        <div className="flex flex-wrap gap-2">
          {(["neutral", "outline", "brand", "success", "warning", "danger", "info"] as const).map(
            (v) => (
              <Badge key={v} variant={v}>
                {v}
              </Badge>
            ),
          )}
          <Badge variant="success" dot pulse>
            Live
          </Badge>
        </div>
        <div className="flex flex-wrap gap-2">
          {STATUSES.map((s) => (
            <StatusBadge key={s} status={s} />
          ))}
        </div>
        <div className="flex gap-4">
          <MetricDelta metric="accuracy" delta={0.012} />
          <MetricDelta metric="accuracy" delta={-0.006} />
          <MetricDelta metric="log_loss" delta={-0.02} />
        </div>
      </Section>

      <Section title="Form controls">
        <Card className="grid gap-5 p-5 md:grid-cols-2">
          <Field label="Display name" htmlFor="g-name" hint="Shown in the console">
            <Input id="g-name" placeholder="Fraud Scoring" />
          </Field>
          <Field label="With error" htmlFor="g-err" error="Name is required">
            <Input id="g-err" aria-invalid />
          </Field>
          <Field label="Description" htmlFor="g-desc" optional>
            <Textarea id="g-desc" rows={2} />
          </Field>
          <Field label="Algorithm" htmlFor="g-select">
            <Select defaultValue="rf">
              <SelectTrigger id="g-select">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="rf">Random forest</SelectItem>
                <SelectItem value="gb">Gradient boosting</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <div className="space-y-3">
            <Label htmlFor="g-slider">Slider · {slider[0]}</Label>
            <Slider id="g-slider" value={slider} onValueChange={setSlider} thumbLabel="Example" />
            <Progress value={slider[0] ?? 0} label="Example progress" />
          </div>
          <div className="flex flex-wrap items-center gap-6">
            <div className="flex items-center gap-2">
              <Switch id="g-switch" defaultChecked />
              <Label htmlFor="g-switch">Auto-promote</Label>
            </div>
            <div className="flex items-center gap-2">
              <Checkbox id="g-check" defaultChecked />
              <Label htmlFor="g-check">Include feedback</Label>
            </div>
            <Segmented
              label="Range"
              value={seg}
              onChange={setSeg}
              options={[
                { value: "day", label: "24h" },
                { value: "week", label: "7d" },
                { value: "month", label: "30d" },
              ]}
            />
          </div>
        </Card>
      </Section>

      <Section title="Overlays">
        <div className="flex flex-wrap gap-2">
          <Dialog>
            <DialogTrigger asChild>
              <Button>Open dialog</Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Promote v4 to champion</DialogTitle>
                <DialogDescription>
                  Serving switches to the new version within seconds.
                </DialogDescription>
              </DialogHeader>
              <DialogBody>
                <p className="text-[13px] text-muted-foreground">Dialog body content.</p>
              </DialogBody>
              <DialogFooter>
                <Button size="sm">Cancel</Button>
                <Button size="sm" variant="primary">
                  Promote
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button>Dropdown</Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start">
              <DropdownMenuLabel>Actions</DropdownMenuLabel>
              <DropdownMenuItem>
                <Bell /> Notify
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem destructive>
                <Trash2 /> Delete
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <Popover>
            <PopoverTrigger asChild>
              <Button>Popover</Button>
            </PopoverTrigger>
            <PopoverContent>
              <p className="text-[13px]">Popovers hold small forms or explanations.</p>
            </PopoverContent>
          </Popover>
          <Tooltip content="Tooltips explain thresholds and disabled actions">
            <Button>Tooltip</Button>
          </Tooltip>
          <Button
            onClick={() =>
              toast.success("Job #42 queued", { description: "Train · iris-classifier" })
            }
          >
            Toast
          </Button>
          <span className="flex items-center gap-1 text-[13px] text-muted-foreground">
            <Kbd>⌘</Kbd>
            <Kbd>K</Kbd> command palette
          </span>
        </div>
      </Section>

      <Section title="Cards & data">
        <div className="grid gap-4 md:grid-cols-3">
          <StatCard
            label="Predictions · 24h"
            value="1,284"
            delta={{ label: "+8.2%", direction: "up", positive: true }}
            spark={[3, 4, 3, 5, 6, 5, 7, 8]}
            footnote="312 labelled"
          />
          <StatCard
            label="p95 latency"
            value="9.4 ms"
            delta={{ label: "+1.1 ms", direction: "up", positive: false }}
            spark={[8, 9, 8, 10, 9, 11, 10]}
            sparkColor="var(--chart-2)"
          />
          <StatCard label="Loading" value="—" loading />
        </div>
        <Card className="overflow-hidden">
          <DataTable
            data={[
              { id: "1", name: "iris-classifier", acc: 0.971 },
              { id: "2", name: "breast-cancer-screening", acc: 0.974 },
              { id: "3", name: "wine-cultivar-classifier", acc: 0.972 },
            ]}
            getRowId={(r) => r.id}
            columns={[
              {
                id: "name",
                header: "Model",
                sortValue: (r) => r.name,
                cell: (r) => <span className="font-mono text-xs">{r.name}</span>,
              },
              {
                id: "acc",
                header: "Accuracy",
                align: "right",
                sortValue: (r) => r.acc,
                cell: (r) => `${(r.acc * 100).toFixed(1)}%`,
              },
            ]}
            filterFn={(r, q) => r.name.includes(q)}
            filterPlaceholder="Filter models…"
          />
        </Card>
        <Tabs defaultValue="a">
          <TabsList>
            <TabsTrigger value="a">Overview</TabsTrigger>
            <TabsTrigger value="b">Versions</TabsTrigger>
          </TabsList>
          <TabsContent value="a" className="pt-4 text-[13px] text-muted-foreground">
            Underline tabs for page sections.
          </TabsContent>
          <TabsContent value="b" className="pt-4 text-[13px] text-muted-foreground">
            Second tab.
          </TabsContent>
        </Tabs>
        <div className="flex items-center gap-4">
          <Avatar name="Avery Chen" />
          <Avatar name="Jordan Patel" />
          <Avatar name="Sam Okafor" />
          <Separator orientation="vertical" className="h-8" />
          <Breadcrumbs
            items={[
              { label: "Models", to: "/models" },
              { label: "iris-classifier", to: "/models/iris-classifier" },
              { label: "v4" },
            ]}
          />
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <EmptyState
              icon={Boxes}
              title="No models yet"
              description="Empty states explain what to do next."
              action={
                <Button size="sm" variant="primary">
                  Create model
                </Button>
              }
            />
          </Card>
          <Card className="space-y-3 p-5">
            <Skeleton className="h-4 w-1/2" />
            <Skeleton className="h-4 w-3/4" />
            <Skeleton className="h-24 w-full" />
          </Card>
        </div>
        <ScrollArea className="h-24 rounded-lg border border-border">
          <div className="space-y-1 p-3 font-mono text-xs">
            {Array.from({ length: 12 }).map((_, i) => (
              <p key={i}>
                [00:0{i % 10}.0] INFO scroll area line {i + 1}
              </p>
            ))}
          </div>
        </ScrollArea>
        <CodeBlock
          language="bash"
          code={`curl -X POST http://localhost:8000/api/v1/models/iris-classifier/predict \\\n  -H "X-API-Key: $DRIFTWISE_API_KEY" -d '{"instances": [...]}'`}
        />
      </Section>

      <Section title="Charts">
        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Histogram overlay</CardTitle>
            </CardHeader>
            <CardContent>
              <HistogramOverlay
                edges={[0, 1, 2, 3, 4, 5, 6]}
                reference={[0.05, 0.2, 0.35, 0.25, 0.1, 0.05]}
                current={[0.02, 0.08, 0.2, 0.32, 0.25, 0.13]}
              />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Confusion matrix</CardTitle>
                <CardDescription>Row-normalised intensity</CardDescription>
              </div>
            </CardHeader>
            <CardContent>
              <ConfusionMatrix
                matrix={[
                  [30, 0, 0],
                  [0, 27, 3],
                  [0, 1, 29],
                ]}
                classNames={["setosa", "versicolor", "virginica"]}
              />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Importance bars</CardTitle>
            </CardHeader>
            <CardContent>
              <ImportanceBars
                series={[
                  {
                    label: "v3",
                    values: {
                      petal_width: 0.44,
                      petal_length: 0.41,
                      sepal_length: 0.11,
                      sepal_width: 0.04,
                    },
                  },
                  {
                    label: "v4",
                    values: {
                      petal_width: 0.4,
                      petal_length: 0.45,
                      sepal_length: 0.1,
                      sepal_width: 0.05,
                    },
                  },
                ]}
              />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Heatmap</CardTitle>
            </CardHeader>
            <CardContent>
              <Heatmap
                label="Example heatmap"
                rows={["petal_length", "petal_width", "sepal_length", "sepal_width"]}
                columns={Array.from({ length: 24 }, (_, i) => String(i))}
                values={[0.9, 0.8, 0.1, 0.02].map((peak) =>
                  Array.from({ length: 24 }, (_, i) =>
                    Math.max(0.01, peak * Math.exp(-((i - 12) ** 2) / 18)),
                  ),
                )}
                max={0.5}
                threshold={0.2}
                formatValue={(v) => v.toFixed(2)}
                rowLabelWidth={110}
              />
            </CardContent>
          </Card>
        </div>
      </Section>
    </div>
  );
}
