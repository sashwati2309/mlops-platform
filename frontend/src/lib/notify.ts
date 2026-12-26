import { toast } from "sonner";
import { ApiError } from "./api/client";
import { describeError } from "./api/errors";

/**
 * Show an error toast with a short title and the friendly message from the central error-code map
 * (`lib/api/errors.ts`). Pass `title` to name the action that failed ("Upload failed").
 *
 * A 401 shows nothing: the session-expired flow already sends the user to the sign-in page, which
 * explains what happened.
 *
 * One error, one toast: a failed mutation reaches both the global `MutationCache.onError` and the
 * caller's own `catch`. Both toast the same error object, so it gets a stable toast id and the
 * second call (the caller's, with its more specific title) replaces the first instead of stacking.
 */
export function toastError(err: unknown, opts: { title?: string } = {}): void {
  if (err instanceof ApiError && err.isUnauthorized) return;
  const { title, message } = describeError(err);
  toast.error(opts.title ?? title, { description: message, id: toastIdFor(err) });
}

const toastIds = new WeakMap<object, string>();
let nextToastId = 0;

function toastIdFor(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  let id = toastIds.get(err);
  if (!id) {
    id = `error-${++nextToastId}`;
    toastIds.set(err, id);
  }
  return id;
}
