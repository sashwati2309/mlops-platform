#!/usr/bin/env node
/**
 * Regenerates the documentation screenshots (`npm run screenshots`):
 *   1. runs e2e/screenshots.spec.ts with SCREENSHOTS=1 (mock mode; Playwright starts `dev:mock`
 *      unless PW_BASE_URL points at a running server),
 *   2. optimises the PNGs it wrote (those git reports as changed under ../docs/assets) with
 *      scripts/optimize-images.mjs --changed; `--all` re-optimises every image instead.
 *
 *   npm run screenshots                 # capture + optimise
 *   npm run screenshots -- --optimize-only
 *   npm run screenshots -- -g overview  # extra args go to Playwright
 */
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const optimizeOnly = args.includes("--optimize-only");
const optimizeAll = args.includes("--all");
const passthrough = args.filter((a) => a !== "--optimize-only" && a !== "--all");

function run(cmd, cmdArgs, env = {}) {
  const res = spawnSync(cmd, cmdArgs, {
    cwd: root,
    stdio: "inherit",
    env: { ...process.env, ...env },
    shell: process.platform === "win32",
  });
  if (res.status !== 0) process.exit(res.status ?? 1);
}

if (!optimizeOnly) {
  run(
    "npx",
    ["playwright", "test", "e2e/screenshots.spec.ts", "--project=chromium", ...passthrough],
    {
      SCREENSHOTS: "1",
    },
  );
}
run(process.execPath, [
  path.join("scripts", "optimize-images.mjs"),
  ...(optimizeAll ? [] : ["--changed"]),
]);
