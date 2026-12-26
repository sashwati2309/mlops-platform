#!/usr/bin/env node
/**
 * Checks the contents of `dist/` after a build (run by `npm run build` and `npm run build:demo`).
 *
 * Production (`node scripts/check-dist.mjs`) must not ship anything the real console doesn't use:
 * no MSW worker or mock chunk, no `/__ui` gallery, no source maps, and no JavaScript chunk over
 * Vite's 500 kB warning limit. The demo build (`--demo`) must contain the MSW worker and mock chunk,
 * because it runs with no backend at all.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, process.env.DIST_DIR ?? "dist");
const demo = process.argv.includes("--demo");
const MAX_CHUNK_BYTES = 500 * 1000;

function walk(dir) {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

if (!existsSync(path.join(dist, "index.html"))) {
  console.error(`check-dist: ${path.relative(root, dist)}/index.html is missing — build first.`);
  process.exit(1);
}

const files = walk(dist).map((f) => path.relative(dist, f).split(path.sep).join("/"));
const js = files.filter((f) => f.endsWith(".js"));
const problems = [];
const has = (re) => files.some((f) => re.test(f));

if (demo) {
  if (!files.includes("mockServiceWorker.js")) problems.push("mockServiceWorker.js is missing");
  if (!has(/^assets\/msw-[\w-]+\.js$/)) problems.push("the MSW chunk is missing");
  for (const f of ["404.html", ".nojekyll"])
    if (!files.includes(f)) problems.push(`${f} is missing (static hosts need it)`);
} else {
  if (files.includes("mockServiceWorker.js")) problems.push("mockServiceWorker.js is shipped");
  if (has(/^assets\/msw-[\w-]+\.js$/)) problems.push("an MSW chunk is shipped");
  if (has(/^assets\/ui-gallery-[\w-]+\.js$/)) problems.push("the /__ui gallery chunk is shipped");
  const maps = files.filter((f) => f.endsWith(".map"));
  if (maps.length) problems.push(`${maps.length} source map(s) are shipped`);
  const mentions = js.filter((f) =>
    readFileSync(path.join(dist, f), "utf8").includes("mockServiceWorker"),
  );
  if (mentions.length) problems.push(`mock worker referenced from ${mentions.join(", ")}`);
}

const largest = js
  .map((f) => ({ f, size: statSync(path.join(dist, f)).size }))
  .sort((a, b) => b.size - a.size);
for (const { f, size } of largest)
  if (size > MAX_CHUNK_BYTES) problems.push(`${f} is ${(size / 1000).toFixed(0)} kB (> 500 kB)`);

if (problems.length) {
  console.error(`check-dist (${demo ? "demo" : "production"}) failed:`);
  for (const p of problems) console.error(`  - ${p}`);
  process.exit(1);
}
const top = largest[0];
console.log(
  `check-dist (${demo ? "demo" : "production"}): OK — ${files.length} files, ${js.length} JS chunks, largest ${top ? `${top.f} ${(top.size / 1000).toFixed(0)} kB` : "n/a"}`,
);
