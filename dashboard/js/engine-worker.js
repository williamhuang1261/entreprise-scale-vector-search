// Web Worker hosting the search engine (the C++ core compiled to WebAssembly), so builds and
// benchmarks never block the page. Messages: {id, op, args} in, {id, result | error} out.

import createEngine from "../wasm/vs_engine.js";
import { loadDataset, loadManifest } from "./data.js";

let E = null;
let manifest = null;
const datasets = new Map();  // name -> engine dataset id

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
