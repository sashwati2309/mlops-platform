import type { Role } from "./api/types";

/** Capabilities from SPEC §7 roles: viewer = read; editor = + train/promote/predict/...; admin = + users. */
export type Capability =
  | "train"
  | "simulate"
  | "promote"
  | "predict"
  | "model_card"
  | "shadow"
  | "feedback"
  | "upload"
  | "policy"
  | "jobs"
  | "api_keys"
  | "users"
  | "alerts"
  | "features"
  | "ai_settings"
  | "delete_datasets";

const EDITOR_CAPS: Capability[] = [
  "train",
  "simulate",
  "promote",
  "predict",
  "model_card",
  "shadow",
  "feedback",
  "upload",
  "policy",
  "jobs",
  "api_keys",
];

export function can(role: Role | undefined | null, capability: Capability): boolean {
  if (!role) return false;
  if (role === "admin") return true;
  if (role === "editor") return EDITOR_CAPS.includes(capability);
  return false;
}

export function deniedReason(role: Role | undefined | null, capability: Capability): string {
  if (capability === "users") return "Only admins can manage users.";
  if (capability === "alerts") return "Only admins can manage alert channels.";
  if (capability === "features") return "Only admins can switch features.";
  if (capability === "ai_settings") return "Only admins can connect an AI service.";
  if (capability === "delete_datasets") return "Only admins can delete datasets.";
  if (role === "viewer") return "Your role is Viewer. Ask an admin for Editor access to do this.";
  return "You don't have permission to do this.";
}

export const ROLE_LABELS: Record<Role, string> = {
  admin: "Admin",
  editor: "Editor",
  viewer: "Viewer",
};

export const ROLE_DESCRIPTIONS: Record<Role, string> = {
  admin: "Full access, including users and alert channels.",
  editor: "Train, promote, predict, label and change policies.",
  viewer: "Read-only access to every page.",
};
