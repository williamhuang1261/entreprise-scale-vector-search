// Checks the exported web data with the WebAssembly engine, loading it exactly as the site does:
// brute force must find every true neighbor (recall 1, so the encoding and ground truth are
// right), and HNSW must give the native build's recall on the same queries.
//
//   node dashboard/tools/data_check.mjs [search=ef=64]
//
// Needs the WebAssembly build in build-wasm/ and the export in dashboard/data/.

import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadDataset, loadManifest } from "../js/data.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = async (p) => {
  const b = await readFile(path.join(root, "dashboard/data", p));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const search = process.argv[2] ?? "ef=64";

const { default: createEngine } = await import(path.join(root, "build-wasm/vs_engine.js"));
const E = await createEngine();
const str = (s) => E.stringToNewUTF8(s);
const copy = (typed, heap) => {
  const ptr = E._malloc(typed.byteLength);
  heap.set(typed, ptr / typed.BYTES_PER_ELEMENT);
  return ptr;
};
const json = (ptr) => {
  const v = JSON.parse(E.UTF8ToString(ptr));
  if (v.error) throw new Error(v.error);
  return v;
};

let failed = false;
const manifest = await loadManifest(read);
for (const d of manifest.datasets) {
  const data = await loadDataset(read, d);
  const ds = E._vs_dataset_load(str(d.name), str(d.metric), copy(data.base, E.HEAPF32), d.vectors,
                                copy(data.queries, E.HEAPF32), d.queries, d.dim, copy(data.groundtruth, E.HEAP32), d.groundtruth_k);
  for (const [type, spec] of [["flat", ""], ["hnsw", search]]) {
    const id = E._vs_index_build(ds, str(type), str(""));
    if (id < 0) throw new Error(E.UTF8ToString(E._vs_last_error()));
    const r = json(E._vs_search_bench(id, str(spec), 10, d.queries, 200));
    console.log(`${d.name.padEnd(10)} ${type.padEnd(5)} ${(spec || "-").padEnd(6)} recall@10 ${r.recall_at_k.toFixed(4)}  ` +
                `dist/q ${r.dist_per_query.toFixed(0).padStart(6)}  qps ${r.qps.toFixed(0)}`);
    if (type === "flat" && r.recall_at_k !== 1) failed = true;
    E._vs_index_free(id);
  }
}
if (failed) {
  console.error("brute force did not find every true neighbor: the export is wrong");
  process.exit(1);
}
