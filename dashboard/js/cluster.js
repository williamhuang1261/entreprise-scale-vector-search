// The live cluster: shard servers are Web Workers, each running the search engine (WebAssembly)
// over one slice of the data, and messages between threads play the network. The coordinator here
// is the Phase 7 one in JavaScript: routing, results per shard, replica rotation, hedged requests,
// failover and partial results, all matched per request.

import { fmt, renderFigure } from "./chart.js";
import { loadDataset, loadManifest } from "./data.js";
import { EngineWorker, engine } from "./engine.js";

const K = 10;
const WINDOW_MS = 1000;   // one point on the live charts per second
const HISTORY_S = 60;     // seconds of history on the charts
const TIMEOUT_MS = 2000;  // a shard that has not answered by then counts as failed
const GREY = "#52514e";   // event markers (the secondary ink)

const INDEX_CHOICES = {
  hnsw: { name: "HNSW graph", build: "", search: "ef=64" },
  flat: { name: "Brute force", build: "", search: "" },
};

// Survives navigating away and back (the cluster keeps its workers; the load stops).
const state = {
  manifest: null,
  data: new Map(),  // dataset name -> {base, queries, groundtruth}
  settings: {
    dataset: "sift", index: "hnsw", shards: 4, replicas: 2, sharding: "random", probe: 2,
    clients: 4, shardK: 10, stragglerProb: 0, stragglerMs: 10, hedgeMs: 0,
  },
  cluster: null,
  running: false,
  building: false,  // a cluster is being built: no load, no second build
  session: 0,   // each start of the load; loops from an earlier start see a newer value and exit
  series: [],   // one entry per window
  events: [],   // {t, label}
  t0: 0,
  ui: null,
};

function html(tag, props = {}, parent = null) {
  const node = Object.assign(document.createElement(tag), props);
  if (parent) parent.appendChild(node);
  return node;
}

const read = async (path) => {
  const response = await fetch(`data/${path}`);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.arrayBuffer();
};

/// Recall of one answer against the first k true neighbors (missing results never count).
function recallOf(labels, truth) {
  let hit = 0;
  for (let j = 0; j < K; j++) if (labels.includes(truth[j])) hit++;
  return hit / K;
}

/// Expected recall when each of S random shards returns its top k' (the Phase 7 model): the i-th
/// true neighbor is found if fewer than k' of the i - 1 closer ones landed on its shard.
export function predictedRecall(k, shardK, shards) {
  const p = 1 / shards;
  let total = 0;
  for (let i = 1; i <= k; i++) {
    let prob = 0;
    for (let j = 0; j < Math.min(shardK, i); j++) {
      let c = 1;
      for (let t = 0; t < j; t++) c = (c * (i - 1 - t)) / (t + 1);
      prob += c * p ** j * (1 - p) ** (i - 1 - j);
    }
    total += prob;
  }
  return total / k;
}

function quantile(sorted, q) {
  if (!sorted.length) return null;
  const pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function seconds() {
  return (performance.now() - state.t0) / 1000;
}

function addEvent(label) {
  if (state.running) state.events.push({ t: seconds(), label });
}

// ---- building the cluster ---------------------------------------------------------------------------

async function datasetArrays(name) {
  if (!state.data.has(name)) {
    const d = state.manifest.datasets.find((x) => x.name === name);
    state.data.set(name, await loadDataset(read, d));
  }
  return state.data.get(name);
}

/// Which shard owns each vector: a seeded shuffle dealt round robin (random), or k-means regions.
async function partition(d, shards, sharding) {
  if (sharding === "cluster" && shards > 1) {
    await engine("init");
    const { owner, centroids } = await engine("partition", { name: d.name, parts: shards, seed: 1 });
    return { owner, centroids };
  }
  const perm = Array.from({ length: d.vectors }, (_, i) => i);
  let seed = 12345;
  for (let i = perm.length - 1; i > 0; i--) {
    seed = (seed * 1103515245 + 12345) >>> 0;
    const j = seed % (i + 1);
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const owner = new Array(d.vectors);
  perm.forEach((v, i) => (owner[v] = i % shards));
  return { owner, centroids: null };
}

async function startReplica(cluster, s, r) {
  const shard = cluster.shards[s];
  const replica = cluster.replicas[s][r];
  replica.status = "starting";
  const worker = new EngineWorker();
  replica.worker = worker;
  const name = `${cluster.dataset.name}-shard${s}`;
  await worker.call("init");
  await worker.call("loadShard", { name, metric: cluster.dataset.metric, base: shard.base.slice(), dim: cluster.dataset.dim, ids: shard.ids });
  const { index } = await worker.call("build", { dataset: name, type: cluster.index, build: INDEX_CHOICES[cluster.index].build });
  replica.index = index;
  await worker.call("faults", faultArgs(s, r));
  if (replica.worker === worker) replica.status = "up";
}

function faultArgs(s, r) {
  const f = state.settings;
  return { delayMs: 0, stragglerProb: f.stragglerProb, stragglerMs: f.stragglerMs, seed: 1 + s * 16 + r };
}

function teardown() {
  state.running = false;
  if (!state.cluster) return;
  for (const row of state.cluster.replicas) for (const r of row) r.worker?.terminate();
  state.cluster = null;
}

async function buildCluster(status) {
  if (state.building) throw new Error("a cluster is already being built");
  state.building = true;
  try {
    return await buildClusterNow(status);
  } finally {
    state.building = false;
    state.ui?.updateRun?.();
    document.querySelectorAll(".try button").forEach((b) => (b.disabled = false));
  }
}

async function buildClusterNow(status) {
  const f = state.settings;
  teardown();
  state.ui?.updateRun?.();
  document.querySelectorAll(".try button").forEach((b) => (b.disabled = true));
  const d = state.manifest.datasets.find((x) => x.name === f.dataset);
  status(`Loading ${d.title}…`);
  const data = await datasetArrays(d.name);
  status(`Splitting ${d.vectors.toLocaleString("en-US")} vectors into ${f.shards} shard${f.shards > 1 ? "s" : ""}…`);
  const { owner, centroids } = await partition(d, f.shards, f.sharding);
  const shards = [];
  for (let s = 0; s < f.shards; s++) {
    const members = [];
    owner.forEach((o, i) => o === s && members.push(i));
    const base = new Float32Array(members.length * d.dim);
    members.forEach((v, i) => base.set(data.base.subarray(v * d.dim, (v + 1) * d.dim), i * d.dim));
    shards.push({ ids: Int32Array.from(members), base, size: members.length });
  }
  const cluster = {
    dataset: d, data, index: f.index, search: INDEX_CHOICES[f.index].search, sharding: f.sharding,
    centroids: centroids?.map((c) => Float32Array.from(c)) ?? null, shards,
    replicas: shards.map((_, s) => Array.from({ length: f.replicas }, (_, r) => ({ shard: s, replica: r, status: "starting" }))),
    rotate: shards.map(() => 0),
    load: shards.map(() => 0),
  };
  state.cluster = cluster;
  status(`Starting ${f.shards * f.replicas} shard servers (one Web Worker each) and building their indexes…`);
  await Promise.all(cluster.replicas.flat().map((r) => startReplica(cluster, r.shard, r.replica)));
  return cluster;
}

// ---- the coordinator ---------------------------------------------------------------------------------

/// Shards a query is sent to: all of them, or with cluster sharding the `probe` nearest regions.
function route(cluster, query) {
  const all = cluster.shards.map((_, s) => s);
  if (!cluster.centroids || state.settings.probe >= cluster.shards.length) return all;
  let q = query;
  if (cluster.dataset.metric === "cosine") {
    const n = Math.hypot(...query) || 1;
    q = query.map((v) => v / n);
  }
  const dist = cluster.centroids.map((c, s) => {
    let d = 0;
    for (let i = 0; i < c.length; i++) d += (q[i] - c[i]) ** 2;
    return [d, s];
  });
  dist.sort((a, b) => a[0] - b[0]);
  return dist.slice(0, state.settings.probe).map(([, s]) => s);
}

/// One shard's answer: the next live replica in rotation; a backup request to another replica
/// after the hedge delay; a retry elsewhere when a replica dies; failure after the timeout.
function askShard(cluster, s, query) {
  const f = state.settings;
  return new Promise((resolve) => {
    const replicas = cluster.replicas[s];
    const tried = new Set();
    const stats = { requests: 0, hedges: 0, retries: 0 };
    let outstanding = 0, done = false, hedgeTimer = null, timeout = null;
    const finish = (result) => {
      if (done) return;
      done = true;
      clearTimeout(hedgeTimer);
      clearTimeout(timeout);
      resolve({ ...result, ...stats });
    };
    const dispatch = () => {
      for (let a = 0; a < replicas.length; a++) {
        const r = replicas[cluster.rotate[s]++ % replicas.length];
        if (tried.has(r) || r.status !== "up") continue;
        tried.add(r);
        outstanding++;
        stats.requests++;
        cluster.load[s]++;
        r.worker.call("searchVector", { index: r.index, search: cluster.search, k: f.shardK, query }).then(
          (answer) => finish({ ok: true, answer }),
          () => {
            outstanding--;
            if (!done && outstanding === 0) {
              if (dispatch()) stats.retries++;
              else finish({ ok: false });
            }
          },
        );
        return true;
      }
      return false;
    };
    timeout = setTimeout(() => finish({ ok: false }), TIMEOUT_MS);
    if (!dispatch()) {
      finish({ ok: false });
      return;
    }
    if (f.hedgeMs > 0)
      hedgeTimer = setTimeout(() => {
        if (!done && dispatch()) stats.hedges++;
      }, f.hedgeMs);
  });
}

async function search(cluster, query) {
  const shards = route(cluster, query);
  const answers = await Promise.all(shards.map((s) => askShard(cluster, s, query)));
  const merged = [];
  let requests = 0, hedges = 0, retries = 0, failed = 0;
  for (const a of answers) {
    requests += a.requests;
    hedges += a.hedges;
    retries += a.retries;
    if (!a.ok) {
      failed++;
      continue;
    }
    for (let j = 0; j < a.answer.labels.length; j++)
      if (a.answer.labels[j] >= 0) merged.push([a.answer.distances[j], a.answer.labels[j]]);
  }
  merged.sort((x, y) => x[0] - y[0]);
  return { labels: merged.slice(0, K).map((m) => m[1]), shards: shards.length, requests, hedges, retries, failed };
}

// ---- load ----------------------------------------------------------------------------------------------

function startLoad() {
  const cluster = state.cluster;
  if (!cluster || state.running || state.building) return;
  state.running = true;
  const session = ++state.session;
  const live = () => state.running && state.session === session && state.cluster === cluster;
  state.series = [];
  state.events = [];
  state.t0 = performance.now();
  cluster.load.fill(0);
  let acc = freshWindow();
  let last = performance.now();
  const d = cluster.dataset, data = cluster.data;
  const client = async (c) => {
    let i = c * 97;
    while (live() && c < state.settings.clients) {
      const qi = i++ % d.queries;
      // A copy, not a view: posting a view would copy the whole query set to every shard.
      const query = data.queries.slice(qi * d.dim, (qi + 1) * d.dim);
      const t = performance.now();
      const r = await search(cluster, query);
      if (!live()) break;
      acc.latency.push(performance.now() - t);
      acc.recall += recallOf(r.labels, data.groundtruth.subarray(qi * d.groundtruth_k, qi * d.groundtruth_k + K));
      acc.asked += r.shards;
      acc.hedges += r.hedges;
      acc.partial += r.failed > 0 ? 1 : 0;
      // With no live replica the answer comes back at once; wait so the page stays responsive.
      if (r.failed === r.shards) await new Promise((resolve) => setTimeout(resolve, 20));
    }
  };
  const clients = new Set();
  const ensureClients = () => {
    if (!live()) return;
    for (let c = 0; c < state.settings.clients; c++)
      if (!clients.has(c)) {
        clients.add(c);
        client(c).finally(() => clients.delete(c));
      }
  };
  ensureClients();
  const tick = () => {
    if (!live()) return;
    const now = performance.now();
    const n = acc.latency.length;
    const sorted = acc.latency.sort((a, b) => a - b);
    state.series.push({
      t: seconds(),
      qps: (n * 1000) / (now - last),
      p50: quantile(sorted, 0.5),
      p99: quantile(sorted, 0.99),
      recall: n ? acc.recall / n : null,
      extra: acc.asked ? (100 * acc.hedges) / acc.asked : 0,
      partial: n ? (100 * acc.partial) / n : 0,
      load: [...cluster.load],
    });
    if (state.series.length > HISTORY_S + 1) state.series.shift();
    cluster.load.fill(0);
    acc = freshWindow();
    last = now;
    ensureClients();
    render();
    setTimeout(tick, WINDOW_MS);
  };
  setTimeout(tick, WINDOW_MS);
}

function freshWindow() {
  return { latency: [], recall: 0, asked: 0, hedges: 0, partial: 0 };
}

/// For the browser smoke test: every one-second window of the current run.
export function clusterSeries() {
  return state.series;
}

/// Leaving the page stops the load (the workers stay, ready to resume).
export function leaveCluster() {
  if (state.running) {
    state.running = false;
    render();
  }
}

// ---- page -----------------------------------------------------------------------------------------------

export async function clusterPage(view) {
  document.title = "Live cluster · Vector search results";
  view.replaceChildren();
  html("h1", { textContent: "Live cluster" }, view);
  html("p", {
    className: "lede",
    textContent: "A distributed vector search running in your browser. Each shard server is a Web Worker running " +
      "the search engine over its slice of the data, messages between threads play the network, and the coordinator " +
      "routes every query, gathers the shards' answers and merges them. Inject slow servers, kill replicas, and watch " +
      "throughput, tail latency and recall react.",
  }, view);
  const cores = navigator.hardwareConcurrency || "a few";
  html("p", {
    className: "muted",
    textContent: `All the shard servers share your device's ${cores} cores, so adding servers here cannot add ` +
      "throughput the way separate machines would. The behaviours to watch are about latency, recall and failures, " +
      "which this setup shows faithfully. The Phase 7 write-up measures throughput on separate processes",
  }, view);
  if (!state.manifest) {
    try {
      state.manifest = await loadManifest(read);
    } catch (e) {
      html("p", { className: "error", textContent: `Could not load the data (${e.message})` }, view);
      return;
    }
  }
  const grid = html("div", { className: "playground" }, view);
  const left = html("div", { className: "pg-left" }, grid);
  const right = html("div", { className: "pg-right" }, grid);
  // No step numbers here: unlike the playground, these cards are not a sequence, and on narrow
  // screens they are reordered.
  const card = (parent, title, order) => {
    const box = html("section", { className: `card order-${order}` }, parent);
    html("h2", { textContent: title }, box);
    return box;
  };
  state.ui = {
    // On narrow screens the cards stack in this order, so the live view follows the controls
    // directly instead of coming after every shard server.
    setup: card(left, "Cluster", 1),
    load: card(left, "Load and faults", 2),
    servers: card(left, "Shard servers", 4),
    live: card(right, "Live", 3),
    tries: card(right, "Try these", 5),
  };
  renderSetup();
  renderLoad();
  renderTries();
  render();
}

function select(parent, label, value, options, onChange) {
  const field = html("label", { className: "field" }, parent);
  html("span", { textContent: label }, field);
  const s = html("select", {}, field);
  for (const [v, text] of options) html("option", { value: String(v), textContent: text, selected: String(v) === String(value) }, s);
  s.addEventListener("change", () => onChange(s.value));
  return s;
}

function renderSetup() {
  const box = state.ui.setup;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const f = state.settings;
  select(box, "Dataset", f.dataset, state.manifest.datasets.map((d) => [d.name, `${d.title} · ${d.vectors.toLocaleString("en-US")} vectors`]),
         (v) => (f.dataset = v));
  select(box, "Index on each shard", f.index, Object.entries(INDEX_CHOICES).map(([k, v]) => [k, v.name]), (v) => (f.index = v));
  select(box, "Shards", f.shards, [1, 2, 4, 8].map((n) => [n, String(n)]), (v) => {
    f.shards = Number(v);
    f.probe = Math.min(f.probe, f.shards);
    renderSetup();
  });
  select(box, "Replicas per shard", f.replicas, [1, 2, 3].map((n) => [n, String(n)]), (v) => (f.replicas = Number(v)));
  select(box, "Sharding", f.sharding, [["random", "Random (every query asks every shard)"], ["cluster", "By region (k-means; ask the nearest)"]],
         (v) => {
           f.sharding = v;
           renderSetup();
         });
  if (f.sharding === "cluster")
    select(box, "Regions asked per query (probe)", f.probe, Array.from({ length: f.shards }, (_, i) => [i + 1, String(i + 1)]),
           (v) => (f.probe = Number(v)));
  const actions = html("div", { className: "actions" }, box);
  const go = html("button", { type: "button", className: "primary", textContent: state.cluster ? "Rebuild the cluster" : "Start the cluster" }, actions);
  const note = html("p", { className: "muted small", role: "status" }, box);
  if (state.cluster) note.textContent = describeCluster(state.cluster);
  go.disabled = state.building;
  go.addEventListener("click", async () => {
    go.disabled = true;
    try {
      await buildCluster((text) => (note.textContent = text));
      note.textContent = describeCluster(state.cluster);
      go.textContent = "Rebuild the cluster";
      render();
    } catch (e) {
      note.className = "error small";
      note.textContent = `Could not start the cluster: ${e.message}`;
    } finally {
      go.disabled = false;
    }
  });
}

function describeCluster(c) {
  const sizes = c.shards.map((s) => s.size.toLocaleString("en-US")).join(", ");
  return `${c.shards.length} shard${c.shards.length > 1 ? "s" : ""} × ${c.replicas[0].length} replica${c.replicas[0].length > 1 ? "s" : ""} of ` +
    `${INDEX_CHOICES[c.index].name} on ${c.dataset.title}, ${c.sharding === "cluster" ? "by region" : "random"} sharding. ` +
    `Vectors per shard: ${sizes}`;
}

function renderLoad() {
  const box = state.ui.load;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const f = state.settings;
  select(box, "Concurrent clients", f.clients, [1, 2, 4, 8, 16].map((n) => [n, String(n)]), (v) => {
    f.clients = Number(v);
    addEvent(`${f.clients} clients`);
  });
  select(box, "Results fetched from each shard (k′)", f.shardK, [1, 2, 3, 4, 5, 6, 8, 10].map((n) => [n, String(n)]), (v) => {
    f.shardK = Number(v);
    addEvent(`k′=${f.shardK}`);
  });
  const faults = () => {
    if (!state.cluster) return;
    for (const row of state.cluster.replicas)
      for (const r of row) if (r.status === "up") r.worker.call("faults", faultArgs(r.shard, r.replica)).catch(() => {});
  };
  select(box, "Slow requests (stragglers)", f.stragglerProb,
         [[0, "None"], [0.005, "0.5% of requests"], [0.01, "1% of requests"], [0.02, "2% of requests"], [0.05, "5% of requests"]], (v) => {
           f.stragglerProb = Number(v);
           faults();
           addEvent(f.stragglerProb ? `stragglers ${fmt(f.stragglerProb * 100)}%` : "no stragglers");
         });
  select(box, "Straggler delay", f.stragglerMs, [5, 10, 20, 50].map((n) => [n, `${n} ms`]), (v) => {
    f.stragglerMs = Number(v);
    faults();
  });
  select(box, "Hedged request after", f.hedgeMs, [[0, "Off"], [1, "1 ms"], [2, "2 ms"], [5, "5 ms"]], (v) => {
    f.hedgeMs = Number(v);
    addEvent(f.hedgeMs ? `hedge ${f.hedgeMs} ms` : "hedging off");
  });
  const actions = html("div", { className: "actions" }, box);
  const run = html("button", { type: "button", className: "primary" }, actions);
  const update = () => {
    run.textContent = state.running ? "Stop the load" : "Start the load";
    run.disabled = !state.cluster || state.building;
  };
  update();
  run.addEventListener("click", () => {
    if (state.running) state.running = false;
    else startLoad();
    update();
    render();
  });
  state.ui.updateRun = update;
}

function renderServers() {
  const box = state.ui.servers;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  const c = state.cluster;
  if (!c) {
    html("p", { className: "muted", textContent: "Start the cluster to see its servers" }, box);
    return;
  }
  const last = state.series.at(-1);
  const total = last ? last.load.reduce((a, b) => a + b, 0) : 0;
  html("p", { className: "muted small", textContent: "Click a replica to stop it (a crash) or start it again" }, box);
  const list = html("div", { className: "servers" }, box);
  c.shards.forEach((shard, s) => {
    const row = html("div", { className: "server-row" }, list);
    const head = html("div", { className: "server-head" }, row);
    html("span", { textContent: `Shard ${s + 1}` }, head);
    const share = total ? last.load[s] / total : 0;
    html("span", { className: "mono share", textContent: last ? `${(100 * share).toFixed(1)}% of requests` : `${shard.size.toLocaleString("en-US")} vectors` }, head);
    const bar = html("div", { className: "load-bar" }, row);
    html("div", { className: "load-fill" }, bar).style.width = `${Math.round(100 * share)}%`;
    const reps = html("div", { className: "replicas" }, row);
    for (const r of c.replicas[s]) {
      const b = html("button", { type: "button", className: `replica ${r.status}` }, reps);
      html("span", { className: "dot", "aria-hidden": "true" }, b);
      b.append(`Replica ${r.replica + 1} · ${r.status === "up" ? "up" : r.status === "down" ? "down" : "starting"}`);
      b.disabled = r.status === "starting";
      b.addEventListener("click", async () => {
        if (r.status === "up") {
          r.status = "down";
          r.worker.terminate();
          addEvent(`shard ${s + 1} replica ${r.replica + 1} down`);
          renderServers();
        } else if (r.status === "down") {
          renderServers();
          const p = startReplica(c, s, r.replica);
          renderServers();
          try {
            await p;
            addEvent(`shard ${s + 1} replica ${r.replica + 1} up`);
          } catch {
            if (state.cluster === c) {
              r.worker?.terminate();
              r.status = "down";
            }
          }
          if (state.cluster === c) renderServers();
        }
      });
    }
  });
}

/// Each shard's share of the requests in the last second, updated in place.
function updateLoads() {
  const last = state.series.at(-1);
  if (!last || !state.cluster) return;
  const total = last.load.reduce((a, b) => a + b, 0);
  state.ui.servers.querySelectorAll(".server-row").forEach((row, s) => {
    const share = total ? last.load[s] / total : 0;
    row.querySelector(".share").textContent = `${(100 * share).toFixed(1)}% of requests`;
    row.querySelector(".load-fill").style.width = `${Math.round(100 * share)}%`;
  });
}

function tile(parent, label, value, ref = "") {
  const box = html("div", { className: "tile" }, parent);
  html("div", { className: "tile-label", textContent: label }, box);
  html("div", { className: "tile-value", textContent: value }, box);
  html("div", { className: "tile-ref", textContent: ref }, box);
}

function render() {
  if (!state.ui || !document.body.contains(state.ui.live)) return;
  state.ui.updateRun?.();
  // Redraw the server grid only when a replica changed state, so a click is never lost to a
  // redraw; the load shares update in place every second.
  const shape = state.cluster ? state.cluster.replicas.flat().map((r) => r.status).join() + state.cluster.shards.length : "";
  if (shape !== state.ui.serversShape) {
    state.ui.serversShape = shape;
    renderServers();
  } else {
    updateLoads();
  }
  const box = state.ui.live;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  if (!state.cluster) {
    html("p", { className: "muted", textContent: "Start the cluster, then start the load" }, box);
    return;
  }
  const last = state.series.at(-1);
  const f = state.settings;
  const tiles = html("div", { className: "tiles three" }, box);
  const ms = (v) => (v === null || v === undefined ? "–" : v < 1 ? `${fmt(v * 1000)} µs` : `${fmt(v)} ms`);
  tile(tiles, "Queries per second", last ? fmt(last.qps) : "–");
  tile(tiles, "Latency, median", last ? ms(last.p50) : "–");
  tile(tiles, "Latency, 99th percentile", last ? ms(last.p99) : "–");
  const modelApplies = state.cluster.sharding === "random" && state.cluster.shards.length > 1;
  tile(tiles, "Recall@10", last?.recall != null ? last.recall.toFixed(3) : "–",
       modelApplies ? `model ${predictedRecall(K, f.shardK, state.cluster.shards.length).toFixed(3)}` : "");
  tile(tiles, "Extra requests (hedges)", last ? `${last.extra.toFixed(1)}%` : "–");
  tile(tiles, "Answers missing a shard", last ? `${last.partial.toFixed(1)}%` : "–");
  if (!state.running && !state.series.length) {
    html("p", { className: "muted", textContent: "Start the load to see the cluster at work" }, box);
    return;
  }
  if (state.series.length > 1) renderFigure(html("div", {}, box), liveSpec(), { caption: "The last minute", minPanelWidth: 200 });
}

/// The live charts as a figure description (the same renderer as the results pages).
function liveSpec() {
  const pts = state.series;
  const t1 = Math.max(HISTORY_S, pts.at(-1).t), t0 = t1 - HISTORY_S;
  const x = { scale: "linear", lim: [t0, t1] };
  const line = (label, color, get) => ({ kind: "line", marker: false, label, color, dash: false,
                                          points: pts.filter((p) => get(p) != null).map((p) => [p.t, get(p)]) });
  const events = state.events.filter((e) => e.t >= t0);
  const marks = events.map((e) => ({ kind: "vline", value: e.t, label: "", color: GREY, dash: true, width: 1 }));
  const notes = events.map((e) => ({ text: e.label, x: (e.t - t0) / (t1 - t0), y: 1, coords: "axes" }));
  const maxQps = Math.max(1, ...pts.map((p) => p.qps));
  const lat = pts.flatMap((p) => [p.p50, p.p99]).filter((v) => v > 0);
  const rec = pts.map((p) => p.recall).filter((v) => v != null);
  return {
    title: "",
    grid: [1, 3],
    legend: [],
    panels: [
      { title: "Throughput", xlabel: "Seconds", ylabel: "Queries per second", x, y: { scale: "linear", lim: [0, maxQps * 1.2] },
        series: [line("", "#2a78d6", (p) => p.qps), ...marks], texts: notes, row: 0, col: 0 },
      { title: "Latency", xlabel: "Seconds", ylabel: "Milliseconds (log)",
        x, y: { scale: "log", base: 10, lim: [Math.min(...lat) / 1.5, Math.max(...lat) * 1.5] },
        series: [line("Median", "#2a78d6", (p) => p.p50), line("99th percentile", "#eb6834", (p) => p.p99), ...marks], texts: [], row: 0, col: 1 },
      { title: "Recall@10", xlabel: "Seconds", ylabel: "Recall@10",
        x, y: { scale: "linear", lim: [Math.max(0, Math.min(0.5, ...rec) - 0.05), 1.02] },
        series: [line("", "#2a78d6", (p) => p.recall), ...marks], texts: [], row: 0, col: 2 },
    ],
  };
}

// ---- guided experiments ---------------------------------------------------------------------------------

const TRIES = [
  {
    title: "Fan-out turns rare slow requests into common slow queries",
    text: "With 0.5% of requests delayed 10 ms, a query that asks 8 shards meets at least one slow one 3.9% of the " +
      "time (1 − 0.995⁸), so its 99th percentile becomes the full 10 ms. Set Shards to 1 and rebuild: with the " +
      "same faults, the 99th percentile stays far below it",
    settings: { shards: 8, replicas: 2, sharding: "random", stragglerProb: 0.005, stragglerMs: 10, hedgeMs: 0, shardK: 10, clients: 4 },
  },
  {
    title: "Hedged requests cut the tail",
    text: "Same cluster and faults, with a backup request to the other replica after 1 ms. The 99th percentile drops " +
      "to a few milliseconds, for about 1% extra requests",
    settings: { shards: 8, replicas: 2, sharding: "random", stragglerProb: 0.005, stragglerMs: 10, hedgeMs: 1, shardK: 10, clients: 4 },
  },
  {
    title: "A replica makes a crash invisible",
    text: "Stop one replica in the server list: the coordinator retries on the other replica and recall does not move. " +
      "With 1 replica per shard, stopping a server loses a quarter of the data and recall falls to about 0.75",
    settings: { shards: 4, replicas: 2, sharding: "random", stragglerProb: 0, hedgeMs: 0, shardK: 10, clients: 4 },
  },
  {
    title: "How many results to fetch per shard",
    text: "With 8 random shards, fetching the top 4 from each already gives about 0.995 recall. Change k′ in Load " +
      "and faults and compare the measured recall with the model under it",
    settings: { shards: 8, replicas: 1, sharding: "random", stragglerProb: 0, hedgeMs: 0, shardK: 4, clients: 4 },
  },
];

function renderTries() {
  const box = state.ui.tries;
  box.querySelectorAll(":scope > :not(h2)").forEach((n) => n.remove());
  html("p", { className: "muted small", textContent: "Each one sets up the cluster and starts the load. What you should see comes from the Phase 7 measurements" }, box);
  for (const t of TRIES) {
    const item = html("div", { className: "try" }, box);
    html("h3", { textContent: t.title }, item);
    html("p", { className: "small", textContent: t.text }, item);
    const go = html("button", { type: "button", textContent: "Set it up and run" }, html("div", { className: "actions" }, item));
    go.addEventListener("click", async () => {
      if (state.building) return;
      const f = state.settings;
      Object.assign(f, t.settings);
      // Rebuild unless the cluster that is running already has the shape this setup needs.
      const c = state.cluster;
      const fits = c && c.dataset.name === f.dataset && c.index === f.index && c.shards.length === f.shards &&
        c.replicas[0].length === f.replicas && c.sharding === f.sharding &&
        c.replicas.flat().every((r) => r.status === "up");
      renderSetup();
      renderLoad();
      const note = state.ui.setup.querySelector("[role=status]");
      try {
        state.running = false;
        if (!fits) {
          await buildCluster((text) => (note.textContent = text));
          note.textContent = describeCluster(state.cluster);
        } else {
          await Promise.all(c.replicas.flat().map((r) => r.worker.call("faults", faultArgs(r.shard, r.replica))));
        }
        startLoad();
      } catch (e) {
        note.className = "error small";
        note.textContent = `Could not set it up: ${e.message}`;
      }
      renderSetup();
      render();
    });
  }
}
