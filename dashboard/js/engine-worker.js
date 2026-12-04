// Web Worker hosting the search engine (the C++ core compiled to WebAssembly), so builds and
// benchmarks never block the page. Messages: {id, op, args} in, {id, result | error} out.

import createEngine from "../wasm/vs_engine.js";
import { loadDataset, loadManifest } from "./data.js";

let E = null;
let manifest = null;
const datasets = new Map();  // name -> engine dataset id
let globalIds = null;        // as a shard server: global id of each local vector
let faults = { delayMs: 0, stragglerProb: 0, stragglerMs: 0 };
let rng = 1;                 // xorshift state for straggler draws
let queryPtr = 0, queryBytes = 0;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function random() {
  rng ^= rng << 13;
  rng ^= rng >>> 17;
  rng ^= rng << 5;
  return (rng >>> 0) / 4294967296;
}

const read = async (path) => {
  const response = await fetch(new URL(`../data/${path}`, import.meta.url));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.arrayBuffer();
};

/// Call an engine function with string arguments, freeing them afterwards.
function call(fn, ...args) {
  const owned = [];
  const converted = args.map((a) => {
    if (typeof a !== "string") return a;
    const p = E.stringToNewUTF8(a);
    owned.push(p);
    return p;
  });
  try {
    return fn(...converted);
  } finally {
    for (const p of owned) E._free(p);
  }
}

function json(ptr) {
  const value = JSON.parse(E.UTF8ToString(ptr));
  if (value && value.error) throw new Error(value.error);
  return value;
}

function lastError() {
  return E.UTF8ToString(E._vs_last_error());
}

const handlers = {
  async init() {
    if (!E) {
      E = await createEngine({ locateFile: (file) => new URL(`../wasm/${file}`, import.meta.url).href });
      manifest = await loadManifest(read);
    }
    return { manifest, types: json(E._vs_index_types()) };
  },

  async load({ name }) {
    if (datasets.has(name)) return datasets.get(name);
    const d = manifest.datasets.find((x) => x.name === name);
    if (!d) throw new Error(`unknown dataset ${name}`);
    const data = await loadDataset(read, d);
    const copy = (typed, heap) => {
      const ptr = E._malloc(typed.byteLength);
      heap.set(typed, ptr / typed.BYTES_PER_ELEMENT);
      return ptr;
    };
    const pb = copy(data.base, E.HEAPF32), pq = copy(data.queries, E.HEAPF32), pg = copy(data.groundtruth, E.HEAP32);
    try {
      const id = call(E._vs_dataset_load, d.name, d.metric, pb, d.vectors, pq, d.queries, d.dim, pg, d.groundtruth_k);
      if (id < 0) throw new Error(lastError());
      datasets.set(name, id);
      return id;
    } finally {
      // The engine keeps its own copy.
      E._free(pb);
      E._free(pq);
      E._free(pg);
    }
  },

  async build({ dataset, type, build }) {
    const ds = await handlers.load({ name: dataset });
    const index = call(E._vs_index_build, ds, type, build);
    if (index < 0) throw new Error(lastError());
    return { index, info: json(E._vs_index_info(index)) };
  },

  async partition({ name, parts, seed }) {
    const ds = await handlers.load({ name });
    return json(E._vs_partition(ds, parts, seed));
  },

  // ---- as a shard server (the live cluster) ----

  /// This worker's slice of the data: its vectors and their global ids.
  async loadShard({ name, metric, base, dim, ids }) {
    const n = ids.length;
    const pb = E._malloc(base.byteLength);
    E.HEAPF32.set(base, pb / 4);
    try {
      const id = call(E._vs_dataset_load, name, metric, pb, n, 0, 0, dim, 0, 0);
      if (id < 0) throw new Error(lastError());
      datasets.set(name, id);
      globalIds = ids;
      return id;
    } finally {
      E._free(pb);
    }
  },

  /// Injected misbehavior: every request waits delayMs, and with probability stragglerProb an
  /// extra stragglerMs. Waiting is a timer, so other requests are served meanwhile (a slow
  /// network, not a busy core).
  async faults(args) {
    faults = { ...faults, ...args };
    rng = (args.seed ?? 1) * 2654435761 >>> 0 || 1;
    return true;
  },

  /// One query from the coordinator: the k nearest of this shard, as global ids.
  async searchVector({ index, search, k, query }) {
    let delay = faults.delayMs;
    if (faults.stragglerProb > 0 && random() < faults.stragglerProb) delay += faults.stragglerMs;
    if (delay > 0) await sleep(delay);
    if (queryBytes < query.byteLength) {
      if (queryPtr) E._free(queryPtr);
      queryPtr = E._malloc(query.byteLength);
      queryBytes = query.byteLength;
    }
    E.HEAPF32.set(query, queryPtr / 4);
    const r = json(call(E._vs_search_vector, index, search, k, queryPtr));
    const labels = Int32Array.from(r.labels, (l) => (l >= 0 ? globalIds[l] : -1));
    return { labels, distances: Float32Array.from(r.distances), work: r.distance_computations, seconds: r.seconds };
  },

  async bench({ index, search, k, queries, minMs }) {
    return json(call(E._vs_search_bench, index, search, k, queries, minMs));
  },

  async query({ index, search, k, query }) {
    return json(call(E._vs_search_query, index, search, k, query));
  },

  async free({ index }) {
    E._vs_index_free(index);
    return true;
  },
};

self.onmessage = async ({ data: { id, op, args } }) => {
  try {
    self.postMessage({ id, result: await handlers[op](args ?? {}) });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
