#!/usr/bin/env node
/**
 * Serves `dist/` the way static hosts such as GitHub Pages do: under a sub-path, with `404.html`
 * (and status 404) for unknown paths, and nothing outside the sub-path. Used by the static demo
 * tests; not meant for production.
 *
 *   node scripts/serve-static.mjs [--base /driftwise/] [--port 4174]
 */
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const option = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
};
const base = option("base", "/");
const port = Number(option("port", "4174"));
const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
  process.env.DIST_DIR ?? "dist",
);

const TYPES = {
  ".css": "text/css",
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".json": "application/json",
  ".map": "application/json",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".txt": "text/plain",
  ".webmanifest": "application/manifest+json",
  ".woff2": "font/woff2",
};

createServer((req, res) => {
  const { pathname } = new URL(req.url ?? "/", "http://localhost");
  if (`${pathname}/` === base) {
    res.writeHead(301, { Location: base }).end();
    return;
  }
  if (!pathname.startsWith(base)) {
    res.writeHead(404, { "Content-Type": "text/plain" }).end("outside the site\n");
    return;
  }
  let file = path.join(root, decodeURIComponent(pathname.slice(base.length)) || "index.html");
  let status = 200;
  const inside = file.startsWith(root + path.sep);
  if (!inside || !existsSync(file) || !statSync(file).isFile()) {
    file = path.join(root, "404.html");
    status = 404;
  }
  res.writeHead(status, {
    "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream",
  });
  createReadStream(file).pipe(res);
}).listen(port, () => console.log(`serving ${root} at http://localhost:${port}${base}`));
