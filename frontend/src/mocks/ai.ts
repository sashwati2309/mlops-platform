/**
 * The AI connection, insights and assistant of the mock API (X-07). No AI service is called: the
 * "AI" is a set of canned answers built from the mock database, streamed like the real one.
 */
import type * as T from "@/lib/api/types";
import type { MockDb } from "./db";

export const AI_PROVIDERS: T.AIProvider[] = [
  {
    kind: "anthropic",
    label: "Claude (Anthropic)",
    credential: "api_key",
    default_model: "claude-opus-5-6",
    model_hint: "claude-opus-5-6",
    base_url_hint: "https://api.anthropic.com",
  },
  {
    kind: "openai",
    label: "OpenAI (ChatGPT)",
    credential: "api_key",
    default_model: "",
    model_hint: "A chat model of your OpenAI account",
    base_url_hint: "https://api.openai.com/v1",
  },
  {
    kind: "gemini",
    label: "Gemini (Google AI)",
    credential: "api_key",
    default_model: "",
    model_hint: "A Gemini model, e.g. gemini-2.5-flash",
    base_url_hint: "https://generativelanguage.googleapis.com",
  },
  {
    kind: "vertex",
    label: "Vertex AI (Google Cloud)",
    credential: "service_account",
    default_model: "",
    model_hint: "A Gemini model on Vertex AI, e.g. gemini-2.5-flash",
    base_url_hint: "https://<region>-aiplatform.googleapis.com",
  },
  {
    kind: "openai_compatible",
    label: "OpenAI-compatible (vLLM, Ollama, LM Studio, gateways)",
    credential: "optional_key",
    default_model: "",
    model_hint: "The model name the server knows",
    base_url_hint: "http://localhost:11434/v1",
  },
];

interface Stored {
  provider: T.AIProviderKind;
  base_url: string;
  model: string;
  key_hint: string;
  has_key: boolean;
  has_service_account: boolean;
  service_account_email: string;
  vertex_project: string;
  vertex_region: string;
  monthly_token_limit: number;
  allow_raw_rows: boolean;
  updated_at: string;
  updated_by: string;
}

interface ChatRec {
  id: number;
  userId: number;
  title: string;
  created_at: string;
  updated_at: string;
  messages: T.ChatMessage[];
}

export class MockAI {
  settings: Stored | null = null;
  usage: Record<
    T.AIUsageFeature,
    { input_tokens: number; output_tokens: number; requests: number }
  > = {
    insights: { input_tokens: 0, output_tokens: 0, requests: 0 },
    assistant: { input_tokens: 0, output_tokens: 0, requests: 0 },
    test: { input_tokens: 0, output_tokens: 0, requests: 0 },
  };
  chats: ChatRec[] = [];
  private nextId = 1;

  id(): number {
    return this.nextId++;
  }

  get configured(): boolean {
    return this.settings !== null;
  }

  get used(): number {
    return Object.values(this.usage).reduce((a, u) => a + u.input_tokens + u.output_tokens, 0);
  }

  get limitReached(): boolean {
    const limit = this.settings?.monthly_token_limit ?? 0;
    return limit > 0 && this.used >= limit;
  }

  record(feature: T.AIUsageFeature, input: number, output: number) {
    const u = this.usage[feature];
    u.input_tokens += input;
    u.output_tokens += output;
    u.requests += 1;
  }

  view(): T.AISettings {
    const s = this.settings;
    return {
      configured: s !== null,
      provider: s?.provider ?? null,
      base_url: s?.base_url ?? "",
      model: s?.model ?? "",
      has_key: s?.has_key ?? false,
      key_hint: s?.key_hint ?? "",
      has_service_account: s?.has_service_account ?? false,
      service_account_email: s?.service_account_email ?? "",
      vertex_project: s?.vertex_project ?? "",
      vertex_region: s?.vertex_region ?? "",
      monthly_token_limit: s?.monthly_token_limit ?? 0,
      allow_raw_rows: s?.allow_raw_rows ?? false,
      secrets_readable: true,
      updated_at: s?.updated_at ?? null,
      updated_by: s?.updated_by ?? null,
      providers: AI_PROVIDERS,
    };
  }

  status(): T.AIStatus {
    const s = this.settings;
    return {
      configured: s !== null,
      provider: s?.provider ?? null,
      provider_label: s ? AI_PROVIDERS.find((p) => p.kind === s.provider)!.label : null,
      model: s?.model ?? null,
      limit_reached: this.limitReached,
      allow_raw_rows: s?.allow_raw_rows ?? false,
    };
  }

  usageView(): T.AIUsage {
    const month = new Date().toISOString().slice(0, 7);
    const limit = this.settings?.monthly_token_limit ?? 0;
    const used = this.used;
    return {
      month,
      used_tokens: used,
      limit,
      remaining: limit ? Math.max(0, limit - used) : null,
      limit_reached: this.limitReached,
      by_feature: (Object.keys(this.usage) as T.AIUsageFeature[]).map((feature) => ({
        feature,
        ...this.usage[feature],
      })),
      history: used ? [{ month, tokens: used }] : [],
    };
  }

  /** Validates like `services/ai/connection.py`; returns the stored settings or an error. */
  draft(
    body: T.AISettingsUpdate,
    actor: string,
  ): { settings: Stored } | { error: [code: string, message: string, field: string] } {
    const current = this.settings;
    const provider = body.provider ?? current?.provider;
    const info = AI_PROVIDERS.find((p) => p.kind === provider);
    if (!info) return { error: ["invalid_ai_settings", "Choose a provider", "provider"] };
    const same = current?.provider === provider;
    const next: Stored = {
      provider: info.kind,
      base_url: body.base_url?.trim().replace(/\/$/, "") ?? (same ? current!.base_url : ""),
      model: body.model?.trim() || (same ? current!.model : "") || info.default_model,
      key_hint: same ? current!.key_hint : "",
      has_key: same ? current!.has_key : false,
      has_service_account: same ? current!.has_service_account : false,
      service_account_email: same ? current!.service_account_email : "",
      vertex_project: body.vertex_project?.trim() ?? (same ? current!.vertex_project : ""),
      vertex_region: body.vertex_region?.trim() ?? (same ? current!.vertex_region : ""),
      monthly_token_limit: body.monthly_token_limit ?? current?.monthly_token_limit ?? 0,
      allow_raw_rows: body.allow_raw_rows ?? current?.allow_raw_rows ?? false,
      updated_at: new Date().toISOString(),
      updated_by: actor,
    };
    if (next.base_url && !/^https?:\/\/[^/\s]+/.test(next.base_url))
      return {
        error: [
          "invalid_ai_settings",
          "The address must start with http:// or https:// and name a host",
          "base_url",
        ],
      };
    if (info.credential === "optional_key" && !next.base_url)
      return {
        error: ["invalid_ai_settings", "An OpenAI-compatible server needs its address", "base_url"],
      };
    if (!next.model) return { error: ["invalid_ai_settings", "Enter the model to use", "model"] };
    if (body.api_key !== undefined) {
      const key = body.api_key.trim();
      if (/\s/.test(key))
        return {
          error: [
            "invalid_ai_settings",
            "The key must not contain spaces or line breaks",
            "api_key",
          ],
        };
      next.has_key = key !== "";
      next.key_hint = key.length >= 12 ? `…${key.slice(-4)}` : key ? "••••" : "";
    }
    if (info.credential === "api_key" && !next.has_key)
      return { error: ["ai_key_required", `${info.label} needs an API key`, "api_key"] };
    if (body.service_account_json !== undefined) {
      if (body.service_account_json) {
        let parsed: { type?: string; client_email?: string; project_id?: string };
        try {
          parsed = JSON.parse(body.service_account_json) as typeof parsed;
        } catch {
          return {
            error: ["invalid_ai_settings", "This is not a JSON file", "service_account_json"],
          };
        }
        if (parsed.type !== "service_account" || !parsed.client_email)
          return {
            error: [
              "invalid_ai_settings",
              'This is not a service account key (its "type" must be service_account)',
              "service_account_json",
            ],
          };
        next.has_service_account = true;
        next.service_account_email = parsed.client_email;
        next.vertex_project ||= parsed.project_id ?? "";
      } else {
        next.has_service_account = false;
        next.service_account_email = "";
      }
    }
    if (info.credential === "service_account") {
      if (!next.has_service_account)
        return {
          error: [
            "ai_key_required",
            "Vertex AI needs a service account file (service.json)",
            "service_account_json",
          ],
        };
      if (!next.vertex_project)
        return {
          error: ["invalid_ai_settings", "Enter the Google Cloud project", "vertex_project"],
        };
      next.vertex_region ||= "global";
    }
    return { settings: next };
  }

  // --------------------------------------------------------------------- chats
  chatsOf(userId: number): T.Conversation[] {
    return this.chats
      .filter((c) => c.userId === userId)
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at) || b.id - a.id)
      .map((c) => this.chatView(c));
  }

  chat(userId: number, id: number): ChatRec | undefined {
    return this.chats.find((c) => c.id === id && c.userId === userId);
  }

  chatView(c: ChatRec): T.Conversation {
    const { id, title, created_at, updated_at } = c;
    return { id, title, created_at, updated_at, n_messages: c.messages.length };
  }

  newChat(userId: number, title?: string): ChatRec {
    const now = new Date().toISOString();
    const rec = {
      id: this.id(),
      userId,
      title: title?.trim() || "New chat",
      created_at: now,
      updated_at: now,
      messages: [],
    };
    this.chats.push(rec);
    return rec;
  }

  message(role: "user" | "assistant", content: string, extra: Partial<T.ChatMessage> = {}) {
    return {
      id: this.id(),
      role,
      content,
      sources: [],
      tools: [],
      input_tokens: 0,
      output_tokens: 0,
      error: null,
      created_at: new Date().toISOString(),
      ...extra,
    } satisfies T.ChatMessage;
  }
}

// ------------------------------------------------------------------------- insights
const pct = (x: number | null | undefined) => (x == null ? "unknown" : `${(x * 100).toFixed(1)}%`);

/** A shorter version of the rules in `services/ai/insights.py`. */
export function overviewNotes(db: MockDb): T.Insights["notes"] {
  const rows = db.models.filter((m) => m.archivedMs === null).map((m) => db.summary(m));
  if (!rows.length)
    return [{ text: "No models yet. Create one under Models to start the loop.", tone: "info" }];
  const notes: T.Insights["notes"] = [];
  const drifting = rows.filter((r) => r.drift_status === "drifting").map((r) => r.name);
  if (drifting.length)
    notes.push({
      text: `${drifting.length} of ${rows.length} models are drifting: ${drifting.slice(0, 3).join(", ")}. Open their monitoring tab to see which inputs changed.`,
      tone: "warning",
    });
  const low = rows
    .filter((r) => r.live_accuracy !== null)
    .sort((a, b) => a.live_accuracy! - b.live_accuracy!)[0];
  if (low && low.live_accuracy! < 0.8)
    notes.push({
      text: `Lowest live accuracy: ${low.name} at ${pct(low.live_accuracy)}.`,
      tone: "warning",
    });
  const waiting = rows
    .filter((r) => r.challenger)
    .map((r) => `${r.name} v${r.challenger!.version}`);
  if (waiting.length)
    notes.push({
      text: `${waiting.length} challengers wait for approval: ${waiting.join(", ")}.`,
      tone: "info",
    });
  if (!drifting.length)
    notes.push({ text: `None of the ${rows.length} models is drifting.`, tone: "good" });
  return notes.slice(0, 4);
}

export function modelNotes(db: MockDb, name: string): T.Insights["notes"] | null {
  const m = db.model(name);
  if (!m) return null;
  const s = db.summary(m);
  const notes: T.Insights["notes"] = [];
  if (s.drift_status === "drifting")
    notes.push({
      text: `Drifting: ${Math.round((s.drift_share ?? 0) * s.n_features)} of ${s.n_features} inputs changed in the latest check.`,
      tone: "warning",
    });
  else if (s.drift_status === "healthy")
    notes.push({ text: "No drift in the latest check.", tone: "good" });
  else if (s.drift_status === "warning")
    notes.push({
      text: "Small changes in the latest check, below the drift threshold.",
      tone: "info",
    });
  else notes.push({ text: "Never checked for drift yet.", tone: "info" });
  const offline = s.champion?.metrics.accuracy;
  if (s.live_accuracy !== null && offline !== undefined && (offline - s.live_accuracy) * 100 >= 5)
    notes.push({
      text: `Live accuracy ${pct(s.live_accuracy)} is ${((offline - s.live_accuracy) * 100).toFixed(1)} points below the offline accuracy ${pct(offline)}.`,
      tone: "warning",
    });
  if (s.challenger) {
    const gain = ((s.challenger.metrics.accuracy ?? 0) - (offline ?? 0)) * 100;
    notes.push({
      text:
        gain > 0
          ? `Challenger v${s.challenger.version} scores ${gain.toFixed(1)} points above the champion and waits for approval.`
          : `Challenger v${s.challenger.version} does not beat the champion (${gain.toFixed(1)} points).`,
      tone: "info",
    });
  }
  return notes.slice(0, 4);
}

export function reportNotes(r: T.DriftReport): T.Insights["notes"] {
  const notes: T.Insights["notes"] = [];
  const share = Math.round(r.drift_share * 100);
  if (r.dataset_drift)
    notes.push({
      text: `${r.n_drifted} of ${r.n_features} inputs drifted (${share}%), enough to count as drift for the whole data.`,
      tone: "warning",
    });
  else if (r.n_drifted)
    notes.push({
      text: `${r.n_drifted} of ${r.n_features} inputs drifted (${share}%), below the threshold.`,
      tone: "info",
    });
  else notes.push({ text: `None of the ${r.n_features} inputs drifted.`, tone: "good" });
  const top = [...r.features].sort((a, b) => b.psi - a.psi)[0];
  if (top?.drifted)
    notes.push({ text: `${top.feature} changed most (PSI ${top.psi.toFixed(2)}).`, tone: "info" });
  if (r.n_current < 100)
    notes.push({
      text: `Only ${r.n_current} live rows were compared; with so few the tests can mislead.`,
      tone: "warning",
    });
  return notes;
}

/** Notes as the console receives them: AI-labelled when the mock "AI" is connected. */
export function insightsResponse(
  db: MockDb,
  scope: string,
  notes: T.Insights["notes"],
): T.Insights {
  const ai = db.ai;
  const useAI = ai.configured && !ai.limitReached;
  if (useAI) ai.record("insights", 420, 60);
  return {
    scope,
    source: useAI ? "ai" : "rule",
    label: useAI ? "AI" : "Rule-based",
    notes: useAI ? notes.slice(0, 3) : notes,
    generated_at: new Date().toISOString(),
    cached: false,
    model: useAI ? ai.settings!.model : null,
    fallback_reason: ai.configured && ai.limitReached ? "ai_limit_reached" : null,
  };
}

// ------------------------------------------------------------------------- assistant
/** A canned answer from the mock database: which tool it "used", the text and its sources. */
export function cannedAnswer(
  db: MockDb,
  question: string,
): { tool: string; label: string; text: string; sources: T.ChatSource[] } {
  const rows = db.models.filter((m) => m.archivedMs === null).map((m) => db.summary(m));
  const named = rows.find((r) => question.toLowerCase().includes(r.name.toLowerCase()));
  if (named) {
    const offline = named.champion?.metrics.accuracy;
    return {
      tool: "get_model",
      label: "Reading a model",
      text:
        `${named.display_name} (${named.name}) is ${named.drift_status === "unknown" ? "not checked for drift yet" : named.drift_status}. ` +
        `The champion is v${named.champion?.version ?? "?"} with an offline accuracy of ${pct(offline)}; ` +
        `live accuracy is ${pct(named.live_accuracy)} over ${named.predictions_24h.toLocaleString("en-US")} predictions in the last 24 hours.` +
        (named.challenger
          ? `\n\n- Challenger v${named.challenger.version} waits for approval on the Versions tab.`
          : ""),
      sources: [{ label: named.display_name, href: `/models/${encodeURIComponent(named.name)}` }],
    };
  }
  const drifting = rows.filter((r) => r.drift_status === "drifting");
  const lines = rows
    .slice(0, 5)
    .map((r) => `- ${r.name}: ${r.drift_status}, live accuracy ${pct(r.live_accuracy)}`);
  return {
    tool: "workspace_overview",
    label: "Reading the overview",
    text:
      (rows.length
        ? `${drifting.length ? `${drifting.length} of ${rows.length} models need attention.` : `All ${rows.length} models look fine.`}\n\n${lines.join("\n")}`
        : "There are no models yet. Create one under Models.") +
      "\n\nThis is the demo: answers are made up from the demo data, no AI service is called.",
    sources: [
      { label: "Overview", href: "/" },
      { label: "Models", href: "/models" },
    ],
  };
}

const encoder = new TextEncoder();

/** An SSE body that sends `events` one after another, `gapMs` apart (0 in tests). */
export function sseStream(events: T.AssistantEvent[], gapMs: number): ReadableStream<Uint8Array> {
  return new ReadableStream({
    async start(controller) {
      for (const e of events) {
        controller.enqueue(
          encoder.encode(`event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`),
        );
        if (gapMs) await new Promise((resolve) => setTimeout(resolve, gapMs));
      }
      controller.close();
    },
  });
}

/** Splits a text into the small pieces a streamed answer arrives in. */
export function pieces(text: string): string[] {
  return text.match(/\S+\s*|\s+/g) ?? [];
}
