#!/usr/bin/env node
/**
 * Records the README demo tour (`npm run demo:record`):
 *   1. runs e2e/demo-tour.spec.ts with DEMO_TOUR=1 → test-results/demo-tour.webm (1280×800),
 *   2. converts it with ffmpeg (sped up 1.55×, 960 px wide) to an animated WebP and a GIF and keeps
 *      the smaller one as ../docs/assets/demo.webp or demo.gif.
 *
 *   npm run demo:record
 *   npm run demo:record -- --convert-only      # reuse an existing recording
 *
 * Needs ffmpeg on PATH (or FFMPEG=/path/to/ffmpeg) built with libwebp for the WebP output.
 */
import { spawnSync } from "node:child_process";
import { existsSync, rmSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const assets = path.resolve(root, "../docs/assets");
const video = path.join(root, "test-results", "demo-tour.webm");
const ffmpeg = process.env.FFMPEG ?? "ffmpeg";
const SPEED = 1.55;
const WIDTH = 960;

function run(cmd, args, env = {}) {
  const res = spawnSync(cmd, args, {
    cwd: root,
    stdio: "inherit",
    env: { ...process.env, ...env },
    shell: process.platform === "win32",
  });
  return res.status === 0;
}

if (!process.argv.includes("--convert-only")) {
  if (
    !run("npx", ["playwright", "test", "e2e/demo-tour.spec.ts", "--project=chromium"], {
      DEMO_TOUR: "1",
    })
  )
    process.exit(1);
}
if (!existsSync(video)) {
  console.error(`No recording at ${video}`);
  process.exit(1);
}

const base = `setpts=PTS/${SPEED},scale=${WIDTH}:-1:flags=lanczos`;
const webp = path.join(assets, "demo.webp");
const gif = path.join(assets, "demo.gif");
const outputs = [];

if (
  run(ffmpeg, [
    "-v",
    "error",
    "-y",
    "-ss",
    "0.4",
    "-i",
    video,
    "-vf",
    `${base},fps=12`,
    "-c:v",
    "libwebp_anim",
    "-quality",
    "70",
    "-compression_level",
    "6",
    "-loop",
    "0",
    "-an",
    webp,
  ])
)
  outputs.push(webp);
if (
  run(ffmpeg, [
    "-v",
    "error",
    "-y",
    "-ss",
    "0.4",
    "-i",
    video,
    "-filter_complex",
    `${base},fps=10,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];` +
      "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
    gif,
  ])
)
  outputs.push(gif);

if (!outputs.length) {
  console.error("ffmpeg failed to produce any output");
  process.exit(1);
}
outputs.sort((a, b) => statSync(a).size - statSync(b).size);
const [keep, ...drop] = outputs;
for (const f of drop) rmSync(f);
console.log(
  `demo: ${path.relative(process.cwd(), keep)} (${(statSync(keep).size / 1048576).toFixed(2)} MB)`,
);
