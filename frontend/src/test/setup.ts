import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, beforeEach, vi } from "vitest";
import { resetDb } from "@/mocks/db";
import { server } from "@/mocks/server";

/**
 * Async queries (findBy*, waitFor) default to a 1 s timeout. Every page is a lazy route module that
 * Vite transforms (and V8 instruments, under coverage) the first time a test file imports it; on a
 * loaded machine or CI runner that alone can take several seconds, so a 1 s wait after a navigation
 * fails spuriously. 8 s matches the slowest first render we have measured under CPU stress and stays
 * well inside the 30 s per-test timeout (vite.config.ts).
 */
configure({ asyncUtilTimeout: 8000 });

// jsdom gaps used by Radix, Recharts and our components.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= ResizeObserverStub as unknown as typeof ResizeObserver;

Object.defineProperty(window, "matchMedia", {
  writable: true,
  value: (query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    addListener: vi.fn(),
    removeListener: vi.fn(),
    dispatchEvent: vi.fn(),
  }),
});

Element.prototype.scrollIntoView ??= vi.fn();
Element.prototype.hasPointerCapture ??= () => false;
Element.prototype.releasePointerCapture ??= vi.fn();
Element.prototype.setPointerCapture ??= vi.fn();
window.HTMLElement.prototype.scrollTo ??= vi.fn();
window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;

/**
 * jsdom replaces FormData/File with its own classes, but fetch is Node's (undici), which rejects
 * them. Convert multipart bodies to Node's classes so upload code paths are testable unchanged.
 */
async function installMultipartShim() {
  const probe = await new Response(new URLSearchParams("a=1")).formData();
  const NodeFormData = probe.constructor as typeof FormData;
  // Node's File class, obtained without importing node built-ins into browser-typed code.
  const multipart =
    '--x\r\nContent-Disposition: form-data; name="f"; filename="a.txt"\r\nContent-Type: text/plain\r\n\r\nhi\r\n--x--\r\n';
  const parsed = await new Response(multipart, {
    headers: { "Content-Type": "multipart/form-data; boundary=x" },
  }).formData();
  const NodeFile = (parsed.get("f") as File).constructor as typeof File;
  const mswFetch = globalThis.fetch;
  globalThis.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.body instanceof FormData && init.body.constructor !== NodeFormData) {
      const fd = new NodeFormData();
      for (const [key, value] of init.body.entries()) {
        if (typeof value === "string") fd.append(key, value);
        else
          fd.append(
            key,
            new NodeFile([await value.text()], value.name, { type: value.type }),
            value.name,
          );
      }
      init = { ...init, body: fd };
    }
    return mswFetch(input, init);
  };
}

beforeAll(async () => {
  server.listen({ onUnhandledRequest: "error" });
  await installMultipartShim();
});
beforeEach(() => {
  resetDb();
  localStorage.clear();
});
afterEach(() => {
  cleanup();
  server.resetHandlers();
});
afterAll(() => server.close());
