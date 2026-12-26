/** Runtime flags derived from Vite env. */
export const IS_MOCK = import.meta.env.VITE_API_MOCK === "true";

/** Optional absolute API origin (e.g. https://api.example.com). Empty = same origin. */
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

/** The static demo (`build:demo`): the console alone, with nothing behind it to link to. */
export const IS_STATIC_DEMO = import.meta.env.MODE === "demo";

export const IS_DEV = import.meta.env.DEV;
