import { describe, expect, it } from "vitest";
import { parseSSE } from "./stream";

describe("parseSSE", () => {
  it("splits complete events and keeps the unfinished rest", () => {
    const { events, rest } = parseSSE(
      'event: delta\ndata: {"text":"Hel"}\n\nevent: delta\ndata: {"text":"lo"}\n\nevent: do',
    );
    expect(events).toEqual([
      { event: "delta", data: '{"text":"Hel"}' },
      { event: "delta", data: '{"text":"lo"}' },
    ]);
    expect(rest).toBe("event: do");
  });

  it("reads CRLF line ends, comments and multi-line data", () => {
    const { events } = parseSSE(": ping\r\n\r\nevent: x\r\ndata: a\r\ndata: b\r\n\r\n");
    expect(events).toEqual([{ event: "x", data: "a\nb" }]);
  });

  it("calls an event without a name a message", () => {
    expect(parseSSE("data: 1\n\n").events).toEqual([{ event: "message", data: "1" }]);
  });
});
