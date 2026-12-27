import { useQueryClient } from "@tanstack/react-query";
import {
  ArrowUp,
  Check,
  History,
  Link2,
  LoaderCircle,
  MessageSquarePlus,
  Pencil,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Link, useLocation } from "react-router";
import { TimeAgo } from "@/components/common/time-ago";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Input, Textarea } from "@/components/ui/input";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError } from "@/lib/api/client";
import { describeError } from "@/lib/api/errors";
import {
  qk,
  useAIStatus,
  useConversation,
  useConversations,
  useCreateConversation,
  useDeleteConversation,
  useFeature,
  useRenameConversation,
} from "@/lib/api/hooks";
import { askAssistant } from "@/lib/api/stream";
import type { ChatMessage, ChatSource, ConversationDetail } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { toastError } from "@/lib/notify";
import { cn } from "@/lib/utils";

const SUGGESTIONS = [
  "How are my models doing?",
  "Which models need my attention, and why?",
  "What happened in the last 24 hours?",
];

const STOP_REASONS: Record<string, string> = {
  cancelled: "Stopped.",
  ai_limit_reached: "This month's AI token limit is used up.",
  ai_refused: "The AI service declined to answer this question.",
  ai_answer_cut: "The answer was cut off at its maximum length.",
  ai_too_many_steps: "The answer needed too many lookups; ask a narrower question.",
};

/** Only links into the console itself; anything else from an answer is shown as text. */
function isConsolePath(href: string): boolean {
  return href.startsWith("/") && !href.startsWith("//");
}

/** Paragraphs and "- " lists; the text stays text (React escapes it). */
function AnswerText({ text }: { text: string }) {
  const blocks = text.split(/\n{2,}/).filter((b) => b.trim());
  return (
    <div className="space-y-2">
      {blocks.map((block, i) => {
        const lines = block.split("\n");
        if (lines.every((l) => /^\s*[-*] /.test(l)))
          return (
            <ul key={i} className="list-disc space-y-0.5 pl-4">
              {lines.map((l, j) => (
                <li key={j}>{l.replace(/^\s*[-*] /, "")}</li>
              ))}
            </ul>
          );
        return (
          <p key={i} className="whitespace-pre-wrap">
            {block}
          </p>
        );
      })}
    </div>
  );
}

function Sources({ sources }: { sources: ChatSource[] }) {
  const links = sources.filter((s) => isConsolePath(s.href));
  if (!links.length) return null;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
      <span>Data used:</span>
      {links.map((s) => (
        <Link
          key={s.href}
          to={s.href}
          className="inline-flex items-center gap-1 rounded-md border border-border px-1.5 py-0.5 text-foreground hover:bg-accent"
        >
          <Link2 className="size-3" aria-hidden />
          {s.label}
        </Link>
      ))}
    </div>
  );
}

function Message({ message }: { message: ChatMessage }) {
  if (message.role === "user")
    return (
      <div className="flex justify-end">
        <p className="max-w-[85%] rounded-lg bg-accent px-3 py-2 text-[13px] whitespace-pre-wrap">
          {message.content}
        </p>
      </div>
    );
  return (
    <div className="text-[13px] leading-relaxed">
      {message.content ? (
        <AnswerText text={message.content} />
      ) : (
        <p className="text-muted-foreground">No answer.</p>
      )}
      {message.error && (
        <p className="mt-1.5 text-xs text-warning">
          {STOP_REASONS[message.error] ?? "The answer stopped early."}
        </p>
      )}
      <Sources sources={message.sources} />
    </div>
  );
}

interface Pending {
  question: string;
  text: string;
  tool: string | null;
  error: string | null;
}

function ChatHistory({
  activeId,
  onOpen,
}: {
  activeId: number | null;
  onOpen: (id: number) => void;
}) {
  const conversations = useConversations();
  const rename = useRenameConversation();
  const remove = useDeleteConversation();
  const [editing, setEditing] = useState<number | null>(null);
  const [title, setTitle] = useState("");
  if (conversations.isPending)
    return (
      <div className="space-y-2 p-4" aria-hidden>
        <Skeleton className="h-10" />
        <Skeleton className="h-10" />
      </div>
    );
  if (!conversations.data?.length)
    return <p className="p-4 text-[13px] text-muted-foreground">No chats yet.</p>;
  return (
    <ul className="divide-y divide-border" aria-label="Your chats">
      {conversations.data.map((c) => (
        <li key={c.id} className="flex items-center gap-2 px-4 py-2.5">
          {editing === c.id ? (
            <form
              className="flex flex-1 items-center gap-1.5"
              onSubmit={(e) => {
                e.preventDefault();
                rename.mutate(
                  { id: c.id, title },
                  {
                    onSuccess: () => setEditing(null),
                    onError: (err) => toastError(err, { title: "Couldn't rename the chat" }),
                  },
                );
              }}
            >
              <Input
                aria-label="Chat title"
                value={title}
                maxLength={200}
                onChange={(e) => setTitle(e.target.value)}
                ref={(el) => el?.focus()}
                className="h-8"
              />
              <Button type="submit" size="icon-sm" variant="ghost" aria-label="Save title">
                <Check />
              </Button>
              <Button
                type="button"
                size="icon-sm"
                variant="ghost"
                aria-label="Cancel renaming"
                onClick={() => setEditing(null)}
              >
                <X />
              </Button>
            </form>
          ) : (
            <>
              <button
                type="button"
                onClick={() => onOpen(c.id)}
                aria-current={c.id === activeId ? "true" : undefined}
                className="min-w-0 flex-1 rounded-md text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span className="block truncate text-[13px] font-medium">{c.title}</span>
                <span className="text-xs text-muted-foreground">
                  <TimeAgo value={c.updated_at} /> · {c.n_messages} messages
                </span>
              </button>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label={`Rename ${c.title}`}
                onClick={() => {
                  setEditing(c.id);
                  setTitle(c.title);
                }}
              >
                <Pencil />
              </Button>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label={`Delete ${c.title}`}
                onClick={() => {
                  if (window.confirm(`Delete the chat "${c.title}"?`))
                    remove.mutate(c.id, {
                      onError: (err) => toastError(err, { title: "Couldn't delete the chat" }),
                    });
                }}
              >
                <Trash2 />
              </Button>
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

/** The chat itself: messages, the answer that is streaming in, and the question box. */
export function AssistantChat() {
  const { user } = useAuth();
  const status = useAIStatus();
  const qc = useQueryClient();
  const { pathname } = useLocation();
  const [chatId, setChatId] = useState<number | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState<Pending | null>(null);
  const chat = useConversation(chatId);
  const create = useCreateConversation();
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "end" });
  }, [chat.data?.messages.length, pending?.text, pending?.tool]);

  const busy = pending !== null && pending.error === null;

  async function ask(text: string) {
    const content = text.trim();
    if (!content || busy) return;
    setQuestion("");
    setPending({ question: content, text: "", tool: null, error: null });
    const controller = new AbortController();
    abort.current = controller;
    try {
      const id = chatId ?? (await create.mutateAsync(undefined)).id;
      if (chatId === null) {
        qc.setQueryData<ConversationDetail>(qk.conversation(id), {
          id,
          title: content.slice(0, 80),
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          n_messages: 0,
          messages: [],
        });
        setChatId(id);
      }
      let questionId = -1;
      await askAssistant(
        id,
        { content, page: pathname },
        (e) => {
          if (e.event === "start") questionId = e.data.message_id;
          else if (e.event === "tool") setPending((p) => p && { ...p, tool: e.data.label });
          else if (e.event === "delta")
            setPending((p) => p && { ...p, text: p.text + e.data.text, tool: null });
          else if (e.event === "done") {
            const asked: ChatMessage = {
              ...e.data.message,
              id: questionId,
              role: "user",
              content,
              sources: [],
              tools: [],
              error: null,
            };
            qc.setQueryData<ConversationDetail>(qk.conversation(id), (old) =>
              old ? { ...old, messages: [...old.messages, asked, e.data.message] } : old,
            );
            setPending(null);
          }
        },
        controller.signal,
      );
      setPending((p) => (p && p.error === null ? null : p));
      void qc.invalidateQueries({ queryKey: qk.conversations });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setPending(null);
        void qc.invalidateQueries({ queryKey: qk.conversation(chatId ?? 0) });
        return;
      }
      if (err instanceof ApiError && err.isUnauthorized) return;
      setQuestion(content);
      setPending((p) => p && { ...p, error: describeError(err).message });
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void ask(question);
    }
  }

  function newChat() {
    abort.current?.abort();
    setChatId(null);
    setPending(null);
    setShowHistory(false);
  }

  const header = (
    <div className="flex items-center gap-2 border-b border-border px-4 py-3 pr-12">
      <Sparkles className="size-4 text-brand" aria-hidden />
      <div className="min-w-0 flex-1">
        <SheetTitle className="text-sm font-semibold">Assistant</SheetTitle>
        <SheetDescription className="truncate text-xs text-muted-foreground">
          {status.data?.configured
            ? `Read-only · ${status.data.provider_label}, ${status.data.model}`
            : "Read-only questions about this workspace"}
        </SheetDescription>
      </div>
      <Button
        size="icon-sm"
        variant={showHistory ? "secondary" : "ghost"}
        aria-label="Chat history"
        aria-pressed={showHistory}
        onClick={() => setShowHistory((v) => !v)}
      >
        <History />
      </Button>
      <Button size="icon-sm" variant="ghost" aria-label="New chat" onClick={newChat}>
        <MessageSquarePlus />
      </Button>
    </div>
  );

  if (status.isPending)
    return (
      <>
        {header}
        <div className="p-4">
          <Skeleton className="h-24" />
        </div>
      </>
    );

  if (!status.data?.configured)
    return (
      <>
        {header}
        <EmptyState
          className="m-4"
          icon={Sparkles}
          title="No AI service is connected"
          description={
            user?.role === "admin"
              ? "Connect Claude, OpenAI, Gemini, Vertex AI or your own server under Settings → AI."
              : "Ask an admin to connect an AI service under Settings → AI."
          }
          action={
            user?.role === "admin" ? (
              <Button variant="secondary" size="sm" asChild>
                <Link to="/settings/ai">Open AI settings</Link>
              </Button>
            ) : undefined
          }
        />
      </>
    );

  const messages = chat.data?.messages ?? [];
  return (
    <>
      {header}
      {showHistory ? (
        <div className="min-h-0 flex-1 overflow-y-auto">
          <ChatHistory
            activeId={chatId}
            onOpen={(id) => {
              abort.current?.abort();
              setPending(null);
              setChatId(id);
              setShowHistory(false);
            }}
          />
        </div>
      ) : (
        <div
          className="min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-4"
          aria-live="polite"
          aria-busy={busy}
        >
          {!messages.length && !pending && (
            <div className="space-y-3">
              <p className="text-[13px] text-muted-foreground">
                Ask about models, drift, jobs and activity. The assistant looks the facts up with
                your rights and links to the data it used. It can&apos;t change anything.
              </p>
              <div className="flex flex-col items-start gap-1.5">
                {SUGGESTIONS.map((s) => (
                  <Button
                    key={s}
                    variant="secondary"
                    size="sm"
                    onClick={() => void ask(s)}
                    className="h-auto py-1.5 text-left whitespace-normal"
                  >
                    {s}
                  </Button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m) => (
            <Message key={m.id} message={m} />
          ))}
          {pending && (
            <>
              <Message
                message={{
                  id: -1,
                  role: "user",
                  content: pending.question,
                  sources: [],
                  tools: [],
                  input_tokens: 0,
                  output_tokens: 0,
                  error: null,
                  created_at: "",
                }}
              />
              <div className="text-[13px] leading-relaxed">
                {pending.text && <AnswerText text={pending.text} />}
                {busy && (
                  <p className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
                    <LoaderCircle className="size-3 animate-spin" aria-hidden />
                    {pending.tool ? `${pending.tool}…` : pending.text ? "Writing…" : "Thinking…"}
                  </p>
                )}
                {pending.error && (
                  <p role="alert" className="mt-1 text-xs text-danger">
                    {pending.error}
                  </p>
                )}
              </div>
            </>
          )}
          <div ref={end} />
        </div>
      )}
      <form onSubmit={submit} className="border-t border-border p-3">
        <div className="flex items-end gap-2">
          <Textarea
            aria-label="Your question"
            placeholder={
              status.data.limit_reached
                ? "This month's AI token limit is used up"
                : "Ask about this workspace…"
            }
            value={question}
            maxLength={4000}
            rows={2}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={status.data.limit_reached}
            className="min-h-0 resize-none"
          />
          {busy ? (
            <Button
              type="button"
              size="icon"
              variant="secondary"
              aria-label="Stop the answer"
              onClick={() => abort.current?.abort()}
            >
              <Square />
            </Button>
          ) : (
            <Button
              type="submit"
              size="icon"
              variant="primary"
              aria-label="Send"
              disabled={!question.trim() || status.data.limit_reached}
            >
              <ArrowUp />
            </Button>
          )}
        </div>
        <p className="mt-1.5 text-[11px] text-muted-foreground">
          Answers can be wrong; check important numbers on the linked pages.
          {status.data.allow_raw_rows ? " It may read single predictions." : ""}
        </p>
      </form>
    </>
  );
}

/** Top bar button and side panel; shown while the `ai_assistant` switch is on. */
export function AssistantButton() {
  const on = useFeature("ai_assistant") === true;
  const [open, setOpen] = useState(false);
  if (!on) return null;
  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <Button
        variant="ghost"
        size="sm"
        onClick={() => setOpen(true)}
        aria-label="Open the assistant"
        className={cn("gap-1.5", open && "bg-accent")}
      >
        <Sparkles className="text-brand" />
        <span className="hidden md:inline">Ask</span>
      </Button>
      <SheetContent
        side="right"
        closeLabel="Close the assistant"
        className="w-full max-w-md bg-background sm:w-[28rem]"
        // A link in the panel (a source of an answer, the AI settings) opens a page behind it:
        // close the panel, or the page stays covered and out of reach.
        onClick={(e) => {
          if (e.target instanceof Element && e.target.closest("a[href]")) setOpen(false);
        }}
      >
        <AssistantChat />
      </SheetContent>
    </Sheet>
  );
}
