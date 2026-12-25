import { MutationCache, QueryCache, QueryClient } from "@tanstack/react-query";
import { ApiError } from "./api/client";
import { toastError } from "./notify";

/**
 * Shared QueryClient factory.
 * - Never retry 4xx (they won't fix themselves); retry network/5xx twice.
 * - Mutations without their own onError show a toast with the friendly message for the error code
 *   (lib/api/errors.ts).
 */
export function createQueryClient(opts: { test?: boolean } = {}) {
  return new QueryClient({
    queryCache: new QueryCache(),
    mutationCache: new MutationCache({
      onError: (error, _vars, _ctx, mutation) => {
        if (mutation.options.onError) return;
        toastError(error);
      },
    }),
    defaultOptions: {
      queries: {
        retry: opts.test
          ? false
          : (count, error) =>
              !(error instanceof ApiError && error.status >= 400 && error.status < 500) &&
              count < 2,
        refetchOnWindowFocus: !opts.test,
        staleTime: 30_000,
      },
      mutations: { retry: false },
    },
  });
}
