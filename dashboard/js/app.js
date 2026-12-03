// The results explorer: an overview of the phases and one page per phase with its figures (drawn
// from the same data as the write-ups) and its raw result tables.

import { fmt, renderFigure } from "./chart.js";
import { clusterPage, leaveCluster } from "./cluster.js";
import { playgroundPage } from "./playground.js";

const view = document.getElementById("view");
let bundle = null;

function html(tag, props = {}, parent = null) {
  const node = Object.assign(document.createElement(tag), props);
  if (parent) parent.appendChild(node);
  return node;
}

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

// ---- theme ------------------------------------------------------------------------------------------

const themes = ["system", "light", "dark"];
const themeButton = document.getElementById("theme");
function applyTheme(name) {
  if (name === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = name;
  themeButton.textContent = `Theme: ${name}`;
  try {
    if (name === "system") localStorage.removeItem("theme");
    else localStorage.setItem("theme", name);
  } catch (e) {
    // Storage can be unavailable (private windows); the theme still applies for this visit.
  }
}
themeButton.addEventListener("click", () => {
  const current = document.documentElement.dataset.theme ?? "system";
  applyTheme(themes[(themes.indexOf(current) + 1) % themes.length]);
});
applyTheme(document.documentElement.dataset.theme ?? "system");

// ---- pages ------------------------------------------------------------------------------------------

function overview() {
  document.title = "Vector search results";
  view.replaceChildren();
  html("h1", { textContent: "Results" }, view);
  html("p", {
    className: "lede",
    textContent: "A from-scratch study of the techniques that make vector search work at scale, in nine phases: from " +
      "brute force to compressed, SSD-resident, filtered, distributed and adaptive search. Each phase below has its " +
      "results as interactive charts, the same data as the published write-ups.",
  }, view);
  const cta = html("p", { className: "callout" }, view);
  html("span", { textContent: "The search engine also runs in this page, compiled to WebAssembly" }, cta);
  html("a", { href: "#/playground", textContent: "Build an index in the playground" }, cta);
  html("a", { href: "#/cluster", textContent: "Run a cluster of shard servers" }, cta);
  const grid = html("div", { className: "phase-grid" }, view);
  for (const p of bundle.phases) {
    const card = html("a", { className: "phase-card", href: `#/phase/${p.phase}` }, grid);
    html("span", { className: "num mono", textContent: `Phase ${p.phase}` }, card);
    html("h3", { textContent: p.title }, card);
    html("p", { textContent: firstSentence(p.summary) }, card);
    const n = p.figures.length;
    html("span", { className: "count mono", textContent: `${n} interactive figure${n === 1 ? "" : "s"}` }, card);
  }
}

/// The first sentence of a summary: whole, never cut mid-sentence.
function firstSentence(text) {
  const m = text.match(/^.*?[.!?](?=\s+[A-Z]|$)/);
  return m ? m[0] : text;
}

async function phasePage(n) {
  const p = bundle.phases.find((q) => q.phase === n);
  if (!p) return overview();
  document.title = `Phase ${n}: ${p.title} · Vector search results`;
  view.replaceChildren();
  html("a", { className: "back", href: "#/", textContent: "← All phases" }, view);
  html("h1", { textContent: `Phase ${n}: ${p.title}` }, view);
  html("p", { className: "lede", textContent: p.summary }, view);
  const more = html("p", { className: "muted" }, view);
  more.append("Hover a point for its values, click a legend entry to hide a series, or show the data as a table. ");
  html("a", { href: p.doc, target: "_blank", rel: "noopener", textContent: "Read the full write-up on GitHub." }, more);

  let section = null;
  const pending = [];
  for (const f of p.figures) {
    if (f.section && f.section !== section) {
      section = f.section;
      html("h2", { textContent: section }, view);
    }
    const box = html("div", { className: "figure" }, view);
    html("p", { className: "muted", textContent: "Loading figure…" }, box);
    pending.push(getJson(`data/figures/${f.name}.json`)
      .then((spec) => renderFigure(box, spec, { caption: f.caption, link: f.link }))
      .catch((e) => box.replaceChildren(html("p", { className: "error", textContent: `Could not load this figure (${e.message}).` }))));
  }
  rawTables(n);
  await Promise.all(pending);
}

/// The phase's result tables, shown on demand, each downloadable as CSV.
function rawTables(n) {
  const tables = bundle.tables.filter((t) => t.phase === n);
  if (!tables.length) return;
  html("h2", { textContent: "Raw results" }, view);
  html("p", { className: "muted", textContent: "Every measurement behind this phase, as recorded by the benchmark harness." }, view);
  for (const t of tables) {
    const details = html("details", { className: "raw" }, view);
    const summary = html("summary", {}, details);
    html("span", { className: "mono", textContent: `phase${t.phase}-${t.name}` }, summary);
    summary.append(` · ${t.rows.length} row${t.rows.length === 1 ? "" : "s"} · ${t.size}`);
    details.addEventListener("toggle", () => {
      if (!details.open || details.dataset.ready) return;
      details.dataset.ready = "1";
      const download = html("button", { type: "button", className: "theme-toggle", textContent: "Download CSV" }, details);
      download.style.margin = "8px 0";
      download.addEventListener("click", () => downloadCsv(`phase${t.phase}-${t.name}.csv`, t));
      const wrap = html("div", { className: "data-table" }, details);
      const table = html("table", {}, wrap);
      const head = html("tr", {}, html("thead", {}, table));
      for (const c of t.columns) html("th", { textContent: c }, head);
      const body = html("tbody", {}, table);
      const shown = t.rows.slice(0, 300);
      for (const r of shown) {
        const tr = html("tr", {}, body);
        for (const v of r) html("td", { textContent: typeof v === "number" ? fmt(v) : v }, tr);
      }
      if (t.rows.length > shown.length)
        html("p", { className: "muted", textContent: `First ${shown.length} of ${t.rows.length} rows; download the CSV for all of them.` }, details);
    });
  }
}

function downloadCsv(name, t) {
  const cell = (v) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const text = [t.columns.map(cell).join(","), ...t.rows.map((r) => r.map(cell).join(","))].join("\n") + "\n";
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = html("a", { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---- routing ----------------------------------------------------------------------------------------

function markNav(page) {
  for (const a of document.querySelectorAll("header nav a[data-nav]")) {
    if (a.dataset.nav === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
}

async function route() {
  const m = location.hash.match(/^#\/phase\/(\d+)$/);
  try {
    if (location.hash !== "#/cluster") leaveCluster();
    if (location.hash === "#/playground") {
      markNav("playground");
      await playgroundPage(view);
    } else if (location.hash === "#/cluster") {
      markNav("cluster");
      await clusterPage(view);
    } else if (m) {
      markNav("results");
      await phasePage(Number(m[1]));
    } else {
      markNav("results");
      overview();
    }
  } catch (e) {
    view.replaceChildren(html("p", { className: "error", textContent: `Something went wrong: ${e.message}` }));
  }
  window.scrollTo(0, 0);
  view.focus({ preventScroll: true });
}

try {
  bundle = await getJson("data/results.json");
  window.addEventListener("hashchange", route);
  await route();
} catch (e) {
  view.replaceChildren(html("p", { className: "error", textContent: `Could not load the results (${e.message}).` }));
}
