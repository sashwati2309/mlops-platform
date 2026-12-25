/** Product name. Rebrand the console by changing this one constant (see SPEC §0). */
export const APP_NAME = "Driftwise";
export const APP_TAGLINE =
  "Self-healing MLOps — train, ship, monitor and retrain models on autopilot.";

export const STORAGE_KEYS = {
  token: "driftwise.token",
  theme: "driftwise.theme",
  density: "driftwise.density",
  sidebar: "driftwise.sidebar",
  modelsView: "driftwise.models.view",
} as const;

export const DOCS_URL = "https://github.com/sashwati2309/mlops-platform#readme";

/** Seeded demo accounts (backend `driftwise seed --demo` and the mock layer use the same ones). */
export const DEMO_ACCOUNTS = [
  { role: "admin", email: "admin@driftwise.dev", password: "driftwise" },
  { role: "editor", email: "editor@driftwise.dev", password: "driftwise" },
  { role: "viewer", email: "viewer@driftwise.dev", password: "driftwise" },
] as const;

/** Tabs of the model detail page, in display order (SPEC §9). */
export const MODEL_TABS = ["overview", "versions", "monitoring", "predictions", "policy"] as const;

/**
 * Dataset upload limits enforced by the API (backend `services/datasets.py`): accepted extensions
 * (files without one are accepted too), `DRIFTWISE_MAX_UPLOAD_MB` (default 50) and `MAX_ROWS`. The
 * upload dialog checks them before sending; the server stays the authority.
 */
export const UPLOAD_LIMITS = {
  extensions: [".csv", ".txt"] as readonly string[],
  accept: ".csv,.txt",
  maxMb: 50,
  maxRows: 1_000_000,
} as const;
