/**
 * Streamed answers of the assistant: `POST /assistant/conversations/{id}/messages` answers with
 * Server-Sent Events. `EventSource` can only GET and can't send the token, so this reads the
 * response body of a normal `fetch` and splits it into events.
 */
import { send } from "./client";
import type { AssistantEvent } from "./types";

/** Splits SSE text into events; returns the events and the unfinished rest of the buffer. */
export function parseSSE(buffer: string): {
  events: { event: string; data: string }[];
  rest: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = [];
  for (const block of blocks) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (data.length) events.push({ event, data: data.join("\n") });
  }
  return { events, rest };
}

const KNOWN = new Set(["start", "tool", "delta", "error", "done"]);

/**
 * Asks a question and calls `onEvent` for each event as it arrives. Errors before the stream
 * starts (feature off, no AI connected, limit reached) are thrown as `ApiError`.
 */
export async function askAssistant(
  conversationId: number,
  body: { content: string; page?: string },
  onEvent: (event: AssistantEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await send(`/assistant/conversations/${conversationId}/messages`, {
    method: "POST",
    body,
    signal,
    accept: "text/event-stream",
  });
  if (!res.body) {
    // Old browsers and some test environments: read it all at once.
    for (const e of parseSSE((await res.text()) + "\n\n").events) emit(e, onEvent);
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSSE(buffer);
    buffer = parsed.rest;
    for (const e of parsed.events) emit(e, onEvent);
  }
  buffer += decoder.decode();
  for (const e of parseSSE(buffer + "\n\n").events) emit(e, onEvent);
}

function emit(e: { event: string; data: string }, onEvent: (event: AssistantEvent) => void) {
  if (!KNOWN.has(e.event)) return;
  try {
    onEvent({ event: e.event, data: JSON.parse(e.data) } as AssistantEvent);
  } catch {
    // A broken event is skipped; the final `done` carries the stored answer anyway.
  }
}
