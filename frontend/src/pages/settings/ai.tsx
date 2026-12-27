import { CircleAlert, CircleCheck, FileKey2, PlugZap, ShieldCheck, Sparkles } from "lucide-react";
import { useState, type ChangeEvent, type FormEvent } from "react";
import { Link } from "react-router";
import { toast } from "sonner";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/dialog";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { buttonVariants } from "@/components/ui/button";
import { ApiError } from "@/lib/api/client";
import { errorMessage } from "@/lib/api/errors";
import {
  useAISettings,
  useAIUsage,
  useDeleteAISettings,
  useFeatures,
  useTestAISettings,
  useUpdateAISettings,
} from "@/lib/api/hooks";
import type {
  AIProvider,
  AIProviderKind,
  AISettings,
  AISettingsUpdate,
  AITestResult,
} from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatNumber } from "@/lib/format";
import { deniedReason } from "@/lib/permissions";
import { cn } from "@/lib/utils";

interface Form {
  provider: AIProviderKind | "";
  model: string;
  base_url: string;
  api_key: string;
  account: { name: string; text: string } | null;
  vertex_project: string;
  vertex_region: string;
  limit: string;
  allow_raw_rows: boolean;
}

const USAGE_LABELS = { insights: "Insights", assistant: "Assistant", test: "Connection tests" };

function initial(s: AISettings): Form {
  return {
    provider: s.provider ?? "",
    model: s.model,
    base_url: s.base_url,
    api_key: "",
    account: null,
    vertex_project: s.vertex_project,
    vertex_region: s.vertex_region,
    limit: s.monthly_token_limit ? String(s.monthly_token_limit) : "",
    allow_raw_rows: s.allow_raw_rows,
  };
}

/** What the form asks the API to change: secrets only when typed or chosen. */
function changes(form: Form, info: AIProvider | undefined): AISettingsUpdate {
  if (!form.provider) return {};
  const body: AISettingsUpdate = {
    provider: form.provider,
    model: form.model.trim(),
    base_url: form.base_url.trim(),
    monthly_token_limit: Number(form.limit.replace(/[\s,_]/g, "")) || 0,
    allow_raw_rows: form.allow_raw_rows,
  };
  if (form.api_key.trim()) body.api_key = form.api_key.trim();
  if (info?.credential === "service_account") {
    if (form.account) body.service_account_json = form.account.text;
    body.vertex_project = form.vertex_project.trim();
    body.vertex_region = form.vertex_region.trim();
  }
  return body;
}

function ConnectionForm({ settings }: { settings: AISettings }) {
  const update = useUpdateAISettings();
  const test = useTestAISettings();
  const remove = useDeleteAISettings();
  const [form, setForm] = useState<Form>(() => initial(settings));
  const [error, setError] = useState<{ field?: string; message: string } | null>(null);
  const [result, setResult] = useState<AITestResult | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const info = settings.providers.find((p) => p.kind === form.provider);
  const sameProvider = settings.provider === form.provider;
  const set = <K extends keyof Form>(key: K, value: Form[K]) =>
    setForm((f) => ({ ...f, [key]: value }));

  const chooseProvider = (kind: AIProviderKind) => {
    const next = settings.providers.find((p) => p.kind === kind);
    const keep = settings.provider === kind;
    setForm((f) => ({
      ...f,
      provider: kind,
      model: keep ? settings.model : (next?.default_model ?? ""),
      base_url: keep ? settings.base_url : "",
      api_key: "",
      account: null,
      vertex_project: keep ? settings.vertex_project : "",
      vertex_region: keep ? settings.vertex_region : "",
    }));
    setError(null);
    setResult(null);
  };

  const readAccount = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 20_000) {
      setError({ field: "service_account_json", message: "This file is too large for a key." });
      return;
    }
    set("account", { name: file.name, text: await file.text() });
    setError(null);
  };

  const fail = (err: unknown) => {
    const field = err instanceof ApiError ? (err.details.field as string | undefined) : undefined;
    setError({ field, message: errorMessage(err) });
  };

  const save = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      await update.mutateAsync(changes(form, info));
      toast.success("AI connection saved");
    } catch (err) {
      fail(err);
    }
  };

  const runTest = async () => {
    setError(null);
    setResult(null);
    try {
      setResult(await test.mutateAsync(changes(form, info)));
    } catch (err) {
      fail(err);
    }
  };

  const fieldError = (name: string) => (error?.field === name ? error.message : undefined);
  const keyHint =
    sameProvider && settings.has_key
      ? `A key is stored (${settings.key_hint}). Leave this empty to keep it.`
      : info?.credential === "optional_key"
        ? "Only if the server asks for one."
        : "Stored encrypted. It is never shown again.";

  return (
    <form onSubmit={save} className="space-y-4" noValidate>
      {!settings.secrets_readable && (
        <p
          role="alert"
          className="flex gap-2 rounded-lg border border-warning/40 bg-warning-soft p-3 text-[13px]"
        >
          <CircleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          The stored key can&apos;t be decrypted: the server&apos;s encryption key changed. Enter
          the key again.
        </p>
      )}
      <Field label="Provider" htmlFor="ai-provider" error={fieldError("provider")}>
        <Select value={form.provider} onValueChange={(v) => chooseProvider(v as AIProviderKind)}>
          <SelectTrigger id="ai-provider">
            <SelectValue placeholder="Choose an AI service" />
          </SelectTrigger>
          <SelectContent>
            {settings.providers.map((p) => (
              <SelectItem key={p.kind} value={p.kind}>
                {p.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
      {info && (
        <>
          <div className="grid gap-4 md:grid-cols-2">
            <Field
              label="Model"
              htmlFor="ai-model"
              hint={info.default_model ? `Default: ${info.default_model}` : undefined}
              error={fieldError("model")}
            >
              <Input
                id="ai-model"
                value={form.model}
                placeholder={info.model_hint}
                onChange={(e) => set("model", e.target.value)}
                autoComplete="off"
                spellCheck={false}
              />
            </Field>
            <Field
              label="Address"
              htmlFor="ai-base-url"
              optional={info.credential !== "optional_key"}
              hint={
                info.credential === "optional_key"
                  ? "Where the server answers, including /v1."
                  : "Leave empty for the public address. Set it for a proxy or gateway."
              }
              error={fieldError("base_url")}
            >
              <Input
                id="ai-base-url"
                value={form.base_url}
                placeholder={info.base_url_hint}
                onChange={(e) => set("base_url", e.target.value)}
                autoComplete="off"
                spellCheck={false}
                inputMode="url"
              />
            </Field>
          </div>
          {info.credential === "service_account" ? (
            <div className="grid gap-4 md:grid-cols-3">
              <Field
                label="Service account key (service.json)"
                htmlFor="ai-account"
                className="md:col-span-3"
                hint={
                  form.account
                    ? `Chosen: ${form.account.name}`
                    : sameProvider && settings.has_service_account
                      ? `Stored for ${settings.service_account_email}. Choose a file only to replace it.`
                      : "A JSON key of a service account with the Vertex AI User role. Stored encrypted."
                }
                error={fieldError("service_account_json")}
              >
                <Input
                  id="ai-account"
                  type="file"
                  accept="application/json,.json"
                  onChange={(e) => void readAccount(e)}
                />
              </Field>
              <Field
                label="Project"
                htmlFor="ai-project"
                className="md:col-span-2"
                hint="Taken from the file when empty."
                error={fieldError("vertex_project")}
              >
                <Input
                  id="ai-project"
                  value={form.vertex_project}
                  onChange={(e) => set("vertex_project", e.target.value)}
                  autoComplete="off"
                />
              </Field>
              <Field label="Region" htmlFor="ai-region" hint="e.g. global, europe-west4">
                <Input
                  id="ai-region"
                  value={form.vertex_region}
                  placeholder="global"
                  onChange={(e) => set("vertex_region", e.target.value)}
                  autoComplete="off"
                />
              </Field>
            </div>
          ) : (
            <Field
              label="API key"
              htmlFor="ai-key"
              optional={info.credential === "optional_key"}
              hint={keyHint}
              error={fieldError("api_key")}
            >
              <Input
                id="ai-key"
                type="password"
                value={form.api_key}
                placeholder={sameProvider && settings.has_key ? settings.key_hint : ""}
                onChange={(e) => set("api_key", e.target.value)}
                autoComplete="new-password"
                spellCheck={false}
              />
            </Field>
          )}
          <div className="grid gap-4 md:grid-cols-2">
            <Field
              label="Monthly token limit"
              htmlFor="ai-limit"
              optional
              hint="Input and output tokens per calendar month (UTC). Empty or 0: no limit."
              error={fieldError("limit")}
            >
              <Input
                id="ai-limit"
                inputMode="numeric"
                value={form.limit}
                placeholder="e.g. 2000000"
                onChange={(e) => set("limit", e.target.value)}
              />
            </Field>
            <div className="flex items-start gap-3 rounded-lg border border-border p-3">
              <Switch
                id="ai-rows"
                checked={form.allow_raw_rows}
                onCheckedChange={(v) => set("allow_raw_rows", v)}
                aria-describedby="ai-rows-text"
              />
              <div>
                <label htmlFor="ai-rows" className="text-[13px] font-medium">
                  Allow single predictions
                </label>
                <p id="ai-rows-text" className="text-xs text-muted-foreground">
                  The assistant may read logged predictions with their inputs. Off: only summaries
                  and statistics are sent.
                </p>
              </div>
            </div>
          </div>
        </>
      )}
      {error && !error.field && (
        <p role="alert" className="text-[13px] text-danger">
          {error.message}
        </p>
      )}
      {result && (
        <p
          role="status"
          className={cn(
            "flex items-start gap-2 rounded-lg border p-3 text-[13px]",
            result.ok ? "border-success/40 bg-success-soft" : "border-danger/40 bg-danger-soft",
          )}
        >
          {result.ok ? (
            <CircleCheck className="mt-0.5 size-4 shrink-0 text-success" aria-hidden />
          ) : (
            <CircleAlert className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
          )}
          <span>
            {result.ok ? "Connected. " : "Not connected. "}
            {result.message} ({Math.round(result.latency_ms)} ms
            {result.tokens ? `, ${result.tokens} tokens` : ""})
          </span>
        </p>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button
          type="submit"
          variant="primary"
          size="sm"
          loading={update.isPending}
          disabled={!info}
        >
          Save
        </Button>
        <Button
          type="button"
          size="sm"
          onClick={() => void runTest()}
          loading={test.isPending}
          disabled={!info}
        >
          <PlugZap /> Test connection
        </Button>
        {settings.configured && (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="ml-auto text-danger"
            onClick={() => setConfirmRemove(true)}
          >
            Disconnect
          </Button>
        )}
      </div>
      <AlertDialog open={confirmRemove} onOpenChange={setConfirmRemove}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Disconnect the AI service?</AlertDialogTitle>
            <AlertDialogDescription>
              The stored key and cached AI notes are deleted. Insights fall back to rule-based notes
              and the assistant stops answering. Chats and usage numbers stay.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "danger", size: "sm" })}
              onClick={() =>
                remove.mutate(undefined, {
                  onSuccess: () => toast.success("AI service disconnected"),
                  onError: (err) => fail(err),
                })
              }
            >
              Disconnect
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </form>
  );
}

function UsageCard() {
  const usage = useAIUsage();
  if (usage.isPending) return <Skeleton className="h-40 rounded-xl" />;
  if (usage.isError)
    return <ErrorState error={usage.error} onRetry={() => void usage.refetch()} compact />;
  const u = usage.data;
  const share = u.limit ? (u.used_tokens / u.limit) * 100 : 0;
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Usage in {u.month}</CardTitle>
          <CardDescription>
            Tokens counted from the provider&apos;s answers (UTC month).
          </CardDescription>
        </div>
        {u.limit_reached && <Badge variant="danger">Limit reached</Badge>}
      </CardHeader>
      <CardContent className="space-y-4">
        <div>
          <p className="tabular text-xl font-semibold">
            {formatNumber(u.used_tokens)}{" "}
            <span className="text-sm font-normal text-muted-foreground">
              {u.limit ? `of ${formatNumber(u.limit)} tokens` : "tokens, no limit"}
            </span>
          </p>
          {u.limit > 0 && (
            <Progress
              value={share}
              label="Share of the monthly limit used"
              className="mt-2"
              indicatorClassName={cn(share >= 100 ? "bg-danger" : share >= 80 && "bg-warning")}
            />
          )}
        </div>
        <dl className="grid grid-cols-3 gap-3 text-[13px]">
          {u.by_feature.map((f) => (
            <div key={f.feature}>
              <dt className="text-xs text-muted-foreground">{USAGE_LABELS[f.feature]}</dt>
              <dd className="tabular font-medium">
                {formatNumber(f.input_tokens + f.output_tokens)}
              </dd>
              <dd className="text-xs text-muted-foreground">
                {formatNumber(f.requests)} {f.requests === 1 ? "request" : "requests"}
              </dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  );
}

function SwitchesNote() {
  const features = useFeatures();
  const state = (key: string) => features.data?.find((f) => f.key === key)?.enabled;
  return (
    <p className="text-[13px] text-muted-foreground">
      Insights are{" "}
      <strong className="text-foreground">{state("ai_insights") ? "on" : "off"}</strong> and the
      assistant is{" "}
      <strong className="text-foreground">{state("ai_assistant") ? "on" : "off"}</strong>. Switch
      them under{" "}
      <Link to="/settings/features" className="text-foreground underline underline-offset-2">
        Settings → Features
      </Link>
      . Without a connection, insights are rule-based.
    </p>
  );
}

export default function AISettingsPage() {
  const { can, user } = useAuth();
  const settings = useAISettings();
  if (!can("ai_settings"))
    return (
      <Card>
        <EmptyState
          icon={Sparkles}
          title="Admins only"
          description={deniedReason(user?.role, "ai_settings")}
        />
      </Card>
    );
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>AI connection</CardTitle>
            <CardDescription>
              One AI service for insights and the assistant: Claude, OpenAI, Gemini, Vertex AI or
              your own OpenAI-compatible server.
            </CardDescription>
          </div>
          {settings.data?.configured ? (
            <Badge variant="success" dot>
              Connected
            </Badge>
          ) : (
            <Badge variant="neutral">Not connected</Badge>
          )}
        </CardHeader>
        <CardContent className="space-y-4">
          <SwitchesNote />
          {settings.isPending ? (
            <div className="space-y-3" aria-hidden>
              <Skeleton className="h-9" />
              <Skeleton className="h-9" />
            </div>
          ) : settings.isError ? (
            <ErrorState error={settings.error} onRetry={() => void settings.refetch()} compact />
          ) : (
            <>
              {/* A saved change remounts the form with the stored values (and an empty key field). */}
              <ConnectionForm key={settings.data.updated_at ?? "new"} settings={settings.data} />
              {settings.data.updated_at && (
                <p className="text-xs text-muted-foreground">
                  Changed <TimeAgo value={settings.data.updated_at} />
                  {settings.data.updated_by && ` by ${settings.data.updated_by}`}
                </p>
              )}
            </>
          )}
        </CardContent>
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck className="size-4 text-muted-foreground" aria-hidden /> What is sent
              </CardTitle>
              <CardDescription>
                Everything goes only to the service connected above.
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <ul className="list-disc space-y-1.5 pl-4 text-[13px]">
              <li>
                <strong>Insights:</strong> the numbers on the page (counts, accuracies, drift
                results) with model and input names. Never single predictions.
              </li>
              <li>
                <strong>Assistant:</strong> the question, the earlier messages of the chat and what
                it reads with the asker&apos;s rights: models, versions, drift statistics, jobs with
                their logs and the activity log.
              </li>
              <li>
                <strong>Single predictions</strong> (inputs and answers) only while &quot;Allow
                single predictions&quot; is on.
              </li>
              <li>
                <FileKey2 className="mr-1 inline size-3.5" aria-hidden />
                Keys and the service.json are stored encrypted and never shown or logged.
              </li>
            </ul>
          </CardContent>
        </Card>
        <UsageCard />
      </div>
    </div>
  );
}
