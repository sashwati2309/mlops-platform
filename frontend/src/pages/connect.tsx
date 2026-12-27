import { ArrowUpRight, Boxes, KeyRound } from "lucide-react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ErrorState } from "@/components/common/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CodeBlock, CopyButton } from "@/components/ui/code-block";
import { EmptyState } from "@/components/ui/empty-state";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useDataset, useDatasets, useFeature, useModel, useModels } from "@/lib/api/hooks";
import type { DatasetDetail, ModelDetail } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { API_BASE_URL, IS_STATIC_DEMO } from "@/lib/env";

type Row = Record<string, number>;

/** One real row of the reference data (medians where the row has a gap). */
function exampleRow(model: ModelDetail, dataset: DatasetDetail | undefined): Row {
  const row = dataset?.preview[0];
  return Object.fromEntries(
    model.schema.features.map((f) => [
      f.name,
      Number(row?.[f.name] ?? dataset?.profile.features[f.name]?.p50 ?? 0),
    ]),
  );
}

function snippets(origin: string, model: string, row: Row) {
  const url = `${origin}/api/v1/models/${model}/predict`;
  const pretty = (value: unknown, indent: string) =>
    JSON.stringify(value, null, 2).replace(/\n/g, `\n${indent}`);
  // A single quote inside a single-quoted shell string: close it, escape one, open it again.
  const body = pretty({ instances: [row] }, "  ").replace(/'/g, `'\\''`);
  return {
    curl: `export DRIFTWISE_API_KEY="dw_..."

curl -X POST ${url} \\
  -H "X-API-Key: $DRIFTWISE_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '${body}'`,
    python: `# Install once, from a copy of the repository: pip install ./clients/python
# The key is read from the environment variable DRIFTWISE_API_KEY.
from driftwise_client import Client

with Client("${origin}") as client:
    result = client.predict("${model}", [
        ${pretty(row, "        ")}
    ])
    answer = result["predictions"][0]
    print(answer["prediction"], answer["probabilities"])

    # Later, when you know what was right:
    # client.send_feedback(answer["id"], "the right class")`,
    javascript: `// Run this on a server: a key in a web page is visible to every visitor.
const response = await fetch("${url}", {
  method: "POST",
  headers: {
    "X-API-Key": process.env.DRIFTWISE_API_KEY,
    "Content-Type": "application/json",
  },
  body: JSON.stringify(${pretty({ instances: [row] }, "  ")}),
});
if (!response.ok) throw new Error((await response.json()).error.message);
const { predictions } = await response.json();
console.log(predictions[0].prediction);`,
  };
}

/** How to add the MCP server, which runs on the user's own computer, to Claude. */
function ClaudeSetup({ origin, model }: { origin: string; model: ModelDetail }) {
  const env = { DRIFTWISE_API_URL: origin, DRIFTWISE_API_KEY: "dw_..." };
  const steps = [
    {
      title: "Install the MCP server once, from a copy of the repository",
      code: 'pip install "./clients/python[mcp]"',
      language: "bash",
    },
    {
      title: "Claude Code: run this in a terminal",
      code: `claude mcp add --env DRIFTWISE_API_URL=${origin} --env DRIFTWISE_API_KEY=dw_... \\
  --transport stdio driftwise -- driftwise-mcp`,
      language: "bash",
    },
    {
      title: "Claude Desktop: add this to claude_desktop_config.json and restart the app",
      code: JSON.stringify(
        { mcpServers: { driftwise: { command: "driftwise-mcp", env } } },
        null,
        2,
      ),
      language: "json",
    },
  ];
  return (
    <div className="space-y-4">
      <p className="text-[13px] text-muted-foreground">
        Claude can then read this workspace and answer questions such as &ldquo;Why is{" "}
        {model.display_name} drifting?&rdquo; It cannot change anything. Use a key with Read access.
        What Claude reads is sent to the AI service behind it.
      </p>
      {steps.map((step) => (
        <div key={step.title}>
          <p className="mb-1.5 text-[13px] font-medium">{step.title}</p>
          <CodeBlock code={step.code} language={step.language} />
        </div>
      ))}
    </div>
  );
}

function CodeCard({ origin, model }: { origin: string; model: ModelDetail }) {
  const datasets = useDatasets(model.name);
  const reference = datasets.data?.find((d) => d.kind === "reference") ?? datasets.data?.[0];
  const dataset = useDataset(reference?.id);
  const [tab, setTab] = useState("curl");
  const mcp = useFeature("mcp") === true;
  if (datasets.isPending || (reference && dataset.isPending))
    return <Skeleton className="h-72 rounded-lg" />;
  const code = snippets(origin, model.name, exampleRow(model, dataset.data));
  return (
    <>
      {!model.champion && (
        <p className="mb-3 text-[13px] text-muted-foreground">
          This model has no champion yet. Calls are refused until a version is promoted.
        </p>
      )}
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList variant="pill" className="mb-3">
          <TabsTrigger value="curl">curl</TabsTrigger>
          <TabsTrigger value="python">Python</TabsTrigger>
          <TabsTrigger value="javascript">JavaScript</TabsTrigger>
          {mcp && <TabsTrigger value="claude">Claude</TabsTrigger>}
        </TabsList>
        <TabsContent value="curl">
          <CodeBlock code={code.curl} language="bash" />
        </TabsContent>
        <TabsContent value="python">
          <CodeBlock code={code.python} language="python" />
        </TabsContent>
        <TabsContent value="javascript">
          <CodeBlock code={code.javascript} language="javascript" />
        </TabsContent>
        {mcp && (
          <TabsContent value="claude">
            <ClaudeSetup origin={origin} model={model} />
          </TabsContent>
        )}
      </Tabs>
    </>
  );
}

export default function ConnectPage() {
  const [params, setParams] = useSearchParams();
  const { can } = useAuth();
  const models = useModels();
  // "" (not undefined) until the models load, so the Select is controlled from the first render.
  const name = params.get("model") ?? models.data?.[0]?.name ?? "";
  const model = useModel(name);
  const origin = API_BASE_URL || window.location.origin;

  return (
    <>
      <PageHeader
        title="Connect"
        description="Call your models from your own programs."
        actions={
          !IS_STATIC_DEMO && (
            <Button variant="secondary" size="sm" asChild>
              <a href={`${API_BASE_URL}/api/docs`} target="_blank" rel="noreferrer">
                API reference <ArrowUpRight />
              </a>
            </Button>
          )
        }
      />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>1. Address</CardTitle>
              <CardDescription>Every call starts with this address.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <div className="flex items-center gap-2 rounded-lg border border-border-strong bg-subtle p-2 pl-3">
              <code className="min-w-0 flex-1 font-mono text-[13px] break-all">
                {origin}/api/v1
              </code>
              <CopyButton value={`${origin}/api/v1`} label="Copy address" />
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>2. Key</CardTitle>
              <CardDescription>
                A key proves who is calling. Choose Predict access for a program that only asks for
                predictions.
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {can("api_keys") ? (
              <Button variant="secondary" size="sm" asChild>
                <Link to="/settings/api-keys">
                  <KeyRound /> Create a key
                </Link>
              </Button>
            ) : (
              <p className="text-[13px] text-muted-foreground">
                Creating a key needs the Editor role. Ask an admin or an editor for one.
              </p>
            )}
          </CardContent>
        </Card>
        <Card className="min-w-0 lg:col-span-2">
          <CardHeader className="flex-col sm:flex-row">
            <div>
              <CardTitle>3. Code</CardTitle>
              <CardDescription>
                Ready to copy, with a real row from the model&apos;s reference data.
              </CardDescription>
            </div>
            {!!models.data?.length && (
              <Select
                value={name}
                onValueChange={(v) => setParams({ model: v }, { replace: true })}
              >
                <SelectTrigger className="w-full sm:w-72" aria-label="Model">
                  <SelectValue placeholder="Choose a model" />
                </SelectTrigger>
                <SelectContent>
                  {models.data.map((m) => (
                    <SelectItem key={m.name} value={m.name}>
                      {m.display_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </CardHeader>
          <CardContent>
            {models.isError ? (
              <ErrorState error={models.error} onRetry={() => models.refetch()} />
            ) : model.isError ? (
              <ErrorState error={model.error} onRetry={() => model.refetch()} />
            ) : models.data && !name ? (
              <EmptyState
                icon={Boxes}
                title="No models yet"
                description="Create a model first. The code to call it then appears here."
                action={
                  <Button variant="secondary" size="sm" asChild>
                    <Link to="/models">Open models</Link>
                  </Button>
                }
              />
            ) : model.data ? (
              <CodeCard key={model.data.name} origin={origin} model={model.data} />
            ) : (
              <Skeleton className="h-72 rounded-lg" />
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
