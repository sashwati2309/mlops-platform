import { APP_NAME } from "@/lib/constants";

/** Browser tab title: most specific part first, so tabs stay readable when they are narrow. */
export function pageTitle(parts: string[]): string {
  return parts.length
    ? [...parts].reverse().concat(APP_NAME).join(" · ")
    : `${APP_NAME} — Self-healing MLOps`;
}
