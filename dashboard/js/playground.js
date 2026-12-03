// The playground: build an index in the browser (the C++ core compiled to WebAssembly, in a Web
// Worker), search it with one knob, and compare against the native M4 build on the same data.

import { INDEXES, buildFields, buildLabel, buildSpec, knobValues, searchSpec } from "./catalog.js";
import { LIGHT_SERIES, fmt, renderFigure } from "./chart.js";
import { engine } from "./engine.js";

const K = 10;
const MAX_CONFIGS = LIGHT_SERIES.length;  // one color per build on the chart, never reused at once
const MAX_INDEXES = 6;                    // built indexes kept in the engine

// Survives navigating away and back.
const state = {
  manifest: null,
  native: null,
  dataset: "sift",
  type: "hnsw",
  choice: {},
  current: null,  // {config, index}
  configs: [],    // {key, label, slot, dataset, type, entry, build, choice, points: Map(knob -> result), index}
  busy: false,
  knob: null,
};

function html(tag, props = {}, parent = null) {
  const node = Object.assign(document.createElement(tag), props);
  if (parent) parent.appendChild(node);
  return node;
}

const entryOf = (type) => INDEXES.find((e) => e.type === type);
/// Milliseconds for people: microseconds below 1 ms.
const ms = (v) => (v < 1 ? `${fmt(v * 1000)} µs` : `${fmt(v)} ms`);
const seconds = (v) => (v < 1 ? `${Math.max(1, Math.round(v * 1000))} ms` : `${v < 10 ? v.toFixed(2) : v.toFixed(1)} s`);
const datasetOf = (name) => state.manifest.datasets.find((d) => d.name === name);
const sameParams = (a, b) => Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([k, v]) => String(b[k]) === String(v));
const parse = (spec) => Object.fromEntries(spec.split(",").filter(Boolean).map((p) => p.split("=")));

/// The native M4 measurement for this exact dataset, build and search setting, if there is one.
function nativeFor(config, search) {
  if (!state.native) return null;
  const build = parse(config.build), s = parse(search);
  return state.native.rows.find((r) => r.dataset === config.dataset && r.type === config.type &&
    sameParams(r.build, build) && sameParams(r.search, s)) ?? null;
}

function freeSlot() {
  const used = new Set(state.configs.map((c) => c.slot));
  for (let i = 0; i < MAX_CONFIGS; i++) if (!used.has(i)) return i;
  return 0;
}

export async function playgroundPage(view) {
  document.title = "Playground · Vector search results";
  view.replaceChildren();
  html("h1", { textContent: "Playground" }, view);
  html("p", {
    className: "lede",
    textContent: "Build a vector index and search it, live in your browser. The search engine is this project's C++ " +
      "code compiled to WebAssembly, running on one thread of your device. Recall and the work done per query match " +
      "the native build exactly; speed depends on your device and browser, so every result is shown next to the same " +
      "measurement on an Apple M4.",
  }, view);
  const status = html("p", { className: "muted", textContent: "Starting the search engine…" }, view);

  try {
    if (!state.manifest) {
      const [{ manifest }, native] = await Promise.all([
        engine("init"),
        fetch("data/native.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      state.manifest = manifest;
      state.native = native;
    }
  } catch (e) {
    status.className = "error";
    status.textContent = `The search engine could not start in this browser (${e.message}). It needs a recent ` +
      "browser with WebAssembly SIMD: Chrome or Edge 95+, Firefox 114+, or Safari 16.4+. The results pages still work.";
    return;
  }
  status.remove();
  const ui = buildUi(view);
  renderSetup(ui);
  renderSearch(ui);
  renderChart(ui);
  renderInspector(ui);
}

// ---- layout ---------------------------------------------------------------------------------------

function card(view, step, title) {
  const box = html("section", { className: "card" }, view);
  const head = html("h2", {}, box);
  html("span", { className: "step", textContent: step }, head);
  head.append(title);
  return box;
}

function buildUi(view) {
  const grid = html("div", { className: "playground" }, view);
  const left = html("div", { className: "pg-left" }, grid);
  const right = html("div", { className: "pg-right" }, grid);
  return {
    setup: card(left, "1", "Data and index"),
    search: card(left, "2", "Search"),
    chart: card(right, "3", "Recall vs. speed"),
    inspect: card(right, "4", "Inspect one query"),
  };
}

// ---- 1. data and index ------------------------------------------------------------------------------

function renderSetup(ui) {
  const box = ui.setup;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());

  const fieldset = html("fieldset", { className: "choices" }, box);
  html("legend", { textContent: "Dataset" }, fieldset);
  for (const d of state.manifest.datasets) {
    const label = html("label", { className: "choice" }, fieldset);
    const input = html("input", { type: "radio", name: "dataset", value: d.name, checked: d.name === state.dataset }, label);
    const text = html("span", {}, label);
    html("strong", { textContent: d.title }, text);
    html("span", { className: "muted", textContent: ` · ${d.vectors.toLocaleString("en-US")} vectors, ${d.dim}-d, ${d.metric}` }, text);
    input.addEventListener("change", () => {
      state.dataset = d.name;
      state.choice = {};
      renderSetup(ui);
    });
  }
  const d = datasetOf(state.dataset);
  html("p", { className: "muted small", textContent: `${d.description}. Source: ${d.source}. ${d.license}.` }, box);

  const row = html("label", { className: "field" }, box);
  html("span", { textContent: "Index" }, row);
  const select = html("select", {}, row);
  for (const e of INDEXES) html("option", { value: e.type, textContent: e.name, selected: e.type === state.type }, select);
  select.addEventListener("change", () => {
    state.type = select.value;
    state.choice = {};
    renderSetup(ui);
  });
  const entry = entryOf(state.type);
  html("p", { className: "muted small", textContent: entry.blurb }, box);

  for (const f of buildFields(entry, state.choice, d.dim)) {
    const r = html("label", { className: "field" }, box);
    html("span", { textContent: f.label }, r);
    const s = html("select", {}, r);
    const current = state.choice[f.key] ?? f.default;
    for (const v of f.values)
      html("option", { value: String(v), textContent: f.names?.[v] ?? String(v), selected: String(v) === String(current) }, s);
    s.addEventListener("change", () => {
      state.choice[f.key] = s.value;
      renderSetup(ui);  // some fields depend on others (code size only for product quantization)
    });
  }

  const actions = html("div", { className: "actions" }, box);
  const build = html("button", { type: "button", className: "primary", textContent: "Build index" }, actions);
  const note = html("p", { className: "muted small", role: "status" }, box);
  if (state.current) describeIndex(note, state.current.config);
  build.addEventListener("click", async () => {
    if (state.busy) return;
    state.busy = true;
    build.disabled = true;
    note.className = "muted small";
    note.textContent = `Building ${buildLabel(entry, state.choice, d.dim)} over ${d.vectors.toLocaleString("en-US")} vectors…`;
    try {
      await buildIndex(entry, d);
      describeIndex(note, state.current.config);
      renderSearch(ui);
      renderChart(ui);
      renderInspector(ui);
      await runKnob(ui);  // a first measurement at the default setting
    } catch (e) {
      note.className = "error small";
      note.textContent = `Could not build this index: ${e.message}`;
    } finally {
      state.busy = false;
      build.disabled = false;
    }
  });
}

async function buildIndex(entry, d) {
  const build = buildSpec(entry, state.choice, d.dim);
  const key = `${d.name}|${entry.type}|${build}`;
  let config = state.configs.find((c) => c.key === key);
  const { index, info } = await engine("build", { dataset: d.name, type: entry.type, build });
  if (config) {
    if (config.index) await engine("free", { index: config.index });
    config.index = index;
    config.info = info;
    // Now the most recent build: move it last so the cleanup below never frees it.
    state.configs = [...state.configs.filter((c) => c !== config), config];
  } else {
    if (state.configs.length >= MAX_CONFIGS) await dropConfig(state.configs[0]);
    config = { key, dataset: d.name, type: entry.type, entry, build, choice: { ...state.choice },
               label: `${buildLabel(entry, state.choice, d.dim)} · ${d.title}`, slot: freeSlot(), points: new Map(), index, info };
    state.configs.push(config);
  }
  // Keep only the most recent builds in the engine; older ones stay on the chart.
  const live = state.configs.filter((c) => c.index);
  for (const c of live.slice(0, Math.max(0, live.length - MAX_INDEXES))) {
    await engine("free", { index: c.index });
    c.index = null;
  }
  state.current = { config };
  state.knob = entry.knob ? knobValues(entry, state.choice).indexOf(entry.knob.default) : null;
  if (state.knob !== null && state.knob < 0) state.knob = 0;
}

async function dropConfig(config) {
  if (config.index) await engine("free", { index: config.index });
  state.configs = state.configs.filter((c) => c !== config);
}

function describeIndex(note, config) {
  const native = state.native?.rows.find((r) => r.dataset === config.dataset && r.type === config.type &&
    sameParams(r.build, parse(config.build)));
  note.replaceChildren();
  note.append(`Built ${config.label}: ${seconds(config.info.build_s)} in your browser`);
  if (native) note.append(` (M4 native: ${seconds(native.build_s)})`);
  note.append(`, ${(config.info.memory_bytes / 2 ** 20).toFixed(1)} MB in memory`);
}

// ---- 2. search ----------------------------------------------------------------------------------------

function tile(parent, label) {
  const box = html("div", { className: "tile" }, parent);
  html("div", { className: "tile-label", textContent: label }, box);
  const value = html("div", { className: "tile-value", textContent: "–" }, box);
  const ref = html("div", { className: "tile-ref muted", textContent: "" }, box);
  return { value, ref };
}

function renderSearch(ui) {
  const box = ui.search;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const cur = state.current?.config;
  if (!cur) {
    html("p", { className: "muted", textContent: "Build an index first" }, box);
    return;
  }
  const entry = cur.entry;
  const values = knobValues(entry, cur.choice);
  if (entry.knob) {
    const field = html("label", { className: "field slider" }, box);
    const top = html("span", {}, field);
    top.append(`${entry.knob.label}: `);
    const out = html("strong", { textContent: String(values[state.knob]) }, top);
    const range = html("input", { type: "range", min: 0, max: values.length - 1, step: 1, value: state.knob }, field);
    range.setAttribute("aria-valuetext", `${entry.knob.key} ${values[state.knob]}`);
    range.addEventListener("input", () => {
      state.knob = Number(range.value);
      out.textContent = String(values[state.knob]);
      range.setAttribute("aria-valuetext", `${entry.knob.key} ${values[state.knob]}`);
      scheduleKnob(ui);
    });
  } else {
    html("p", { className: "muted small", textContent: "Brute force has no setting to tune: it always compares every vector" }, box);
  }
  const tiles = html("div", { className: "tiles" }, box);
  ui.tiles = {
    recall: tile(tiles, "Recall@10"),
    qps: tile(tiles, "Queries per second, 1 thread"),
    latency: tile(tiles, "Latency per query"),
    dist: tile(tiles, "Distance computations per query"),
  };
  ui.latencyNote = html("p", { className: "muted small" }, box);
  const actions = html("div", { className: "actions" }, box);
  const sweep = html("button", { type: "button", textContent: "Sweep every setting" }, actions);
  const clear = html("button", { type: "button", textContent: "Clear the chart" }, actions);
  ui.searchStatus = html("span", { className: "muted small", role: "status" }, actions);
  sweep.disabled = !entry.knob;
  sweep.addEventListener("click", () => runSweep(ui));
  clear.addEventListener("click", async () => {
    for (const c of state.configs) if (c !== cur) await dropConfig(c);
    cur.points.clear();
    renderChart(ui);
    showResult(ui, null);
  });
  const last = cur.points.get(entry.knob ? values[state.knob] : "-");
  if (last) showResult(ui, last);
}

let pendingKnob = false;
function scheduleKnob(ui) {
  if (state.busy) {
    pendingKnob = true;
    return;
  }
  runKnob(ui);
}

async function runKnob(ui) {
  const cur = state.current?.config;
  if (!cur || !cur.index) return;
  state.busy = true;
  try {
    do {
      pendingKnob = false;
      const values = knobValues(cur.entry, cur.choice);
      const value = cur.entry.knob ? values[state.knob] : "-";
      ui.searchStatus.textContent = "Measuring…";
      const result = await measure(cur, value, 300);
      showResult(ui, result);
      renderChart(ui);
    } while (pendingKnob);
    ui.searchStatus.textContent = "";
  } catch (e) {
    ui.searchStatus.textContent = `Search failed: ${e.message}`;
  } finally {
    state.busy = false;
  }
}

async function runSweep(ui) {
  const cur = state.current?.config;
  if (!cur || !cur.index || state.busy) return;
  state.busy = true;
  try {
    const values = knobValues(cur.entry, cur.choice);
    for (let i = 0; i < values.length; i++) {
      ui.searchStatus.textContent = `Measuring ${cur.entry.knob.key}=${values[i]} (${i + 1} of ${values.length})…`;
      await measure(cur, values[i], 200);
      renderChart(ui);
    }
    ui.searchStatus.textContent = "";
  } catch (e) {
    ui.searchStatus.textContent = `Search failed: ${e.message}`;
  } finally {
    state.busy = false;
  }
  if (pendingKnob) runKnob(ui);  // the slider moved during the sweep: measure where it stopped
}

async function measure(cur, value, minMs) {
  const d = datasetOf(cur.dataset);
  const search = searchSpec(cur.entry, value);
  const result = await engine("bench", { index: cur.index, search, k: K, queries: d.queries, minMs });
  result.value = value;
  result.search = search;
  result.native = nativeFor(cur, search);
  cur.points.set(value, result);
  return result;
}

function showResult(ui, r) {
  const t = ui.tiles;
  if (!t) return;
  if (!r) {
    for (const x of Object.values(t)) {
      x.value.textContent = "–";
      x.ref.textContent = "";
    }
    ui.latencyNote.textContent = "";
    return;
  }
  const n = r.native;
  // The signature: each measured value paired with the same build's value on the Apple M4.
  const ref = (text) => (n ? `M4 ${text}` : "No M4 reference for this build");
  t.recall.value.textContent = r.recall_at_k.toFixed(3);
  t.recall.ref.textContent = ref(n ? n.recall_at_10.toFixed(3) : "");
  t.qps.value.textContent = fmt(r.qps);
  t.qps.ref.textContent = ref(n ? fmt(n.qps) : "");
  const mean = 1000 / r.qps;
  t.latency.value.textContent = ms(mean);
  t.latency.ref.textContent = ref(n ? ms(1000 / n.qps) : "");
  t.dist.value.textContent = fmt(r.dist_per_query);
  t.dist.ref.textContent = ref(n ? fmt(n.dist_per_query) : "");
  const clock = fmt(r.clock_resolution_us);
  ui.latencyNote.textContent = r.latency_reliable && r.latency_group <= 4
    ? `Median ${ms(r.lat_p50_ms)}, 99th percentile ${ms(r.lat_p99_ms)} (queries timed one at a time).`
    : `Latency is the average over ${r.queries} queries (1 / throughput). Single queries take less than your ` +
      `browser's clock step (${clock} µs), so per-query percentiles cannot be measured here.`;
}

// ---- 3. chart -------------------------------------------------------------------------------------------

function renderChart(ui) {
  const box = ui.chart;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const withPoints = state.configs.filter((c) => c.points.size);
  if (!withPoints.length) {
    html("p", { className: "muted", textContent: "Each measurement adds a point here. Sweep every setting to draw a build's full curve." }, box);
    return;
  }
  const series = { qps: [], dist: [] };
  const all = { qps: [], dist: [], recall: [] };
  for (const c of withPoints) {
    const pts = [...c.points.values()].sort((a, b) => a.recall_at_k - b.recall_at_k);
    const color = LIGHT_SERIES[c.slot];
    const mine = (get) => ({ kind: "line", marker: true, label: c.label, color, dash: false,
                                  points: pts.map((r) => [get(r), r.recall_at_k]) });
    series.qps.push(mine((r) => r.qps));
    series.dist.push(mine((r) => r.dist_per_query));
    for (const r of pts) {
      all.qps.push(r.qps);
      all.dist.push(r.dist_per_query);
      all.recall.push(r.recall_at_k);
    }
    const nat = pts.filter((r) => r.native).map((r) => r.native);
    if (nat.length) {
      series.qps.push({ kind: "line", marker: true, dash: true, color, label: `${c.label} (M4 native)`,
                        points: nat.map((n) => [n.qps, n.recall_at_10]) });
      for (const n of nat) all.qps.push(n.qps);
    }
  }
  const lim = (vs, log) => {
    const lo = Math.min(...vs), hi = Math.max(...vs);
    return log ? [lo / 1.4, hi * 1.4] : [lo, hi];
  };
  const rlo = Math.min(...all.recall);
  const y = { scale: "linear", lim: [Math.max(0, Math.min(rlo - 0.03, 0.9)), 1.005] };
  const spec = {
    title: "",
    grid: [1, 2],
    legend: [],
    panels: [
      { title: "Speed (dashed: the same build on an Apple M4)", xlabel: "Queries per second, 1 thread (log)", ylabel: "Recall@10",
        x: { scale: "log", base: 10, lim: lim(all.qps, true) }, y, series: series.qps, texts: [], row: 0, col: 0 },
      { title: "Work (identical in every browser)", xlabel: "Distance computations per query (log)", ylabel: "Recall@10",
        x: { scale: "log", base: 10, lim: lim(all.dist, true) }, y, series: series.dist, texts: [], row: 0, col: 1 },
    ],
  };
  renderFigure(html("div", {}, box), spec, { caption: "Your measurements" });
}

// ---- 4. inspect a query -------------------------------------------------------------------------------

function renderInspector(ui) {
  const box = ui.inspect;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const cur = state.current?.config;
  if (!cur) {
    html("p", { className: "muted", textContent: "Build an index to see which neighbors one query finds" }, box);
    return;
  }
  const d = datasetOf(cur.dataset);
  const row = html("div", { className: "actions" }, box);
  const field = html("label", { className: "field inline" }, row);
  html("span", { textContent: "Query" }, field);
  const input = html("input", { type: "number", min: 0, max: d.queries - 1, value: 0 }, field);
  const go = html("button", { type: "button", textContent: "Search" }, row);
  const random = html("button", { type: "button", textContent: "Random query" }, row);
  const out = html("div", { role: "status" }, box);
  const run = async () => {
    const q = Math.max(0, Math.min(d.queries - 1, Number(input.value) || 0));
    input.value = q;
    if (!cur.index) {
      out.textContent = "This index was freed to save memory: build it again to inspect it";
      return;
    }
    const values = knobValues(cur.entry, cur.choice);
    const search = searchSpec(cur.entry, cur.entry.knob ? values[state.knob] : null);
    try {
      const r = await engine("query", { index: cur.index, search, k: K, query: q });
      showQuery(out, r, search, q, d.metric);
    } catch (e) {
      out.textContent = `Search failed: ${e.message}`;
    }
  };
  go.addEventListener("click", run);
  random.addEventListener("click", () => {
    input.value = Math.floor(Math.random() * d.queries);
    run();
  });
  input.addEventListener("change", run);
  run();
}

function showQuery(out, r, search, q, metric) {
  out.replaceChildren();
  const found = new Set(r.labels.filter((l) => l >= 0));
  const truth = new Set(r.truth);
  html("p", {
    className: "small",
    textContent: `Query ${q}${search ? ` with ${search}` : ""}: found ${[...found].filter((l) => truth.has(l)).length} of the ` +
      `${r.truth.length} true nearest neighbors, after ${fmt(r.distance_computations)} distance computations`,
  }, out);
  const wrap = html("div", { className: "data-table" }, out);
  const table = html("table", {}, wrap);
  const head = html("tr", {}, html("thead", {}, table));
  // The engine reports squared L2 distance, or the negated cosine similarity for cosine data.
  const cosine = metric === "cosine";
  const closeness = cosine ? "Cosine similarity" : "Squared distance";
  for (const h of ["Rank", "Index returned", closeness, "True neighbor", "Returned?"]) html("th", { textContent: h }, head);
  const body = html("tbody", {}, table);
  for (let i = 0; i < r.truth.length; i++) {
    const tr = html("tr", {}, body);
    const label = r.labels[i];
    html("td", { textContent: String(i + 1) }, tr);
    html("td", { textContent: label >= 0 ? `#${label}${truth.has(label) ? "" : " (not a true neighbor)"}` : "–" }, tr);
    html("td", { textContent: label >= 0 ? (cosine ? (-r.distances[i]).toFixed(4) : fmt(r.distances[i])) : "" }, tr);
    html("td", { textContent: `#${r.truth[i]}` }, tr);
    html("td", { textContent: found.has(r.truth[i]) ? "✓ found" : "✗ missed", className: found.has(r.truth[i]) ? "" : "miss" }, tr);
  }
}
