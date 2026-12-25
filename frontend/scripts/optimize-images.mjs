#!/usr/bin/env node
/**
 * Shrinks the documentation images in place with sharp (libvips + libimagequant palette PNGs).
 *
 *   node scripts/optimize-images.mjs [dir-or-file …]   (default: ../docs/assets)
 *   node scripts/optimize-images.mjs --changed          only PNGs under ../docs/assets that git
 *                                                       reports as modified or untracked
 *
 * `--changed` is what `npm run screenshots` uses, so re-capturing one page (`-g settings-system`)
 * re-encodes just the files that were written instead of touching every committed image.
 *
 * Every PNG is re-encoded as a quantised palette PNG and only replaced when that is smaller.
 * Files with a budget (hero-dark.png ≤ 900 KB) are re-encoded with fewer colours until they fit.
 * Cross-platform: plain Node, no shell tools.
 */
import { execFileSync } from "node:child_process";
import { readdir, readFile, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const here = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT = path.resolve(here, "../../docs/assets");
const BUDGETS = { "hero-dark.png": 900 * 1024 };
const LADDER = [
  { quality: 92, colours: 256 },
  { quality: 85, colours: 192 },
  { quality: 75, colours: 128 },
  { quality: 65, colours: 96 },
];

async function* pngs(target) {
  const info = await stat(target);
  if (info.isFile()) {
    if (target.endsWith(".png")) yield target;
    return;
  }
  for (const entry of await readdir(target, { withFileTypes: true })) {
    yield* pngs(path.join(target, entry.name));
  }
}

async function encode(input, { quality, colours }) {
  return sharp(input)
    .png({ palette: true, quality, colours, effort: 10, compressionLevel: 9, dither: 0.8 })
    .toBuffer();
}

async function optimise(file) {
  const input = await readFile(file);
  const budget = BUDGETS[path.basename(file)];
  let best = input;
  for (const step of LADDER) {
    const out = await encode(input, step);
    if (out.length < best.length) best = out;
    if (!budget || best.length <= budget) break;
  }
  if (best !== input) await writeFile(file, best);
  const kb = (n) => `${(n / 1024).toFixed(0)} KB`;
  const over = budget && best.length > budget ? "  ⚠ over budget" : "";
  console.log(
    `${path.relative(process.cwd(), file)}: ${kb(input.length)} → ${kb(best.length)}${over}`,
  );
  return { before: input.length, after: best.length, over: !!over };
}

/** PNGs under `dir` that git reports as modified or untracked (absolute paths). */
function changedPngs(dir) {
  const out = execFileSync(
    "git",
    ["ls-files", "--modified", "--others", "--exclude-standard", "-z", "--", "."],
    {
      cwd: dir,
      encoding: "utf8",
    },
  );
  const files = out.split("\0").filter((f) => f.endsWith(".png"));
  return [...new Set(files)].map((f) => path.resolve(dir, f));
}

const args = process.argv.slice(2);
const changedOnly = args.includes("--changed");
const targets = changedOnly ? changedPngs(DEFAULT) : args;
if (changedOnly && targets.length === 0) {
  console.log("no changed PNGs under docs/assets");
  process.exit(0);
}
let before = 0;
let after = 0;
let failed = false;
for (const target of targets.length ? targets : [DEFAULT]) {
  for await (const file of pngs(path.resolve(target))) {
    const r = await optimise(file);
    before += r.before;
    after += r.after;
    failed ||= r.over;
  }
}
console.log(`total: ${(before / 1048576).toFixed(2)} MB → ${(after / 1048576).toFixed(2)} MB`);
process.exit(failed ? 1 : 0);
