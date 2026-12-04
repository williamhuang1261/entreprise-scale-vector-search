// Smoke test for the dashboard site: serves dashboard/, opens tools/ui_check.html in headless
// Chromium (Playwright) and fails unless every check passes: every results page renders its
// figures, tooltips, legend and tables work, and the playground builds an index in the browser
// with recall identical to the native reference.
//
//   npm install --no-save playwright && npx playwright install chromium
//   node dashboard/tools/smoke.mjs            # PW_CHANNEL=chrome to use an installed Chrome
//
// Needs the engine in dashboard/wasm/ (scripts/build_dashboard.sh).

import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".bin": "application/octet-stream", ".png": "image/png",
};

if (!existsSync(path.join(root, "wasm", "vs_engine.wasm"))) {
  console.error("dashboard/wasm/vs_engine.wasm is missing: run scripts/build_dashboard.sh first");
  process.exit(1);
}

const server = createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  if (req.method === "POST") {  // ui_check.html also reports to /result; not needed here
    res.writeHead(204).end();
    return;
  }
  const file = path.join(root, decodeURIComponent(url.pathname));
  if (!file.startsWith(root) || !existsSync(file) || statSync(file).isDirectory()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" });
  createReadStream(file).pipe(res);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || undefined });
let failed = true;
try {
  const page = await browser.newPage({ viewport: { width: 1300, height: 1000 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && !m.text().startsWith("Failed to load resource") && errors.push(m.text()));
  page.on("response", (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
  await page.goto(`http://127.0.0.1:${port}/tools/ui_check.html`);
  try {
    await page.waitForFunction(() => document.getElementById("out").textContent.trim().startsWith("{"), null, { timeout: 300_000 });
  } catch (e) {
    console.log(`ui_check did not finish; last step: ${await page.textContent("#step")}`);
    if (errors.length) console.log("browser errors:\n  " + errors.join("\n  "));
    throw e;
  }
  const report = JSON.parse(await page.textContent("#out"));
  console.log(JSON.stringify(report, null, 2));
  if (errors.length) console.log("browser errors:\n  " + errors.join("\n  "));
  failed = !report.ok || errors.length > 0;
} finally {
  await browser.close();
  server.close();
}
console.log(failed ? "SMOKE TEST FAILED" : "smoke test passed");
process.exit(failed ? 1 : 0);
