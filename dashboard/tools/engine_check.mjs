// Runs the WebAssembly engine under Node on a capped dataset and prints the same numbers as
// `vsearch bench`, so browser and native results can be compared directly.
//
//   node dashboard/tools/engine_check.mjs [dataset=sift] [index=hnsw] [build=] [search=ef=16|ef=32|ef=64]
//
// Reads data/<dataset>/ (.fvecs or .fbin base and queries, cached ground truth
// gt.n10000.q1000.k100.<metric>.ibin). Needs the WebAssembly build in build-wasm/.

import { readFileSync, openSync, readSync, closeSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const [dataset = "sift", type = "hnsw", build = "", searches = "ef=16|ef=32|ef=64"] = process.argv.slice(2);
const N = 10000, NQ = 1000, K = 10;

function manifest(dir) {
  const kv = {};
  for (const line of readFileSync(path.join(dir, "dataset.ini"), "utf8").split("\n")) {
    const eq = line.indexOf("=");
    if (eq > 0 && !line.startsWith("#")) kv[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
  }
  return kv;
}

/// First `rows` vectors of an .fvecs file (each row: int32 dim, then dim floats).
function readFvecs(file, rows) {
  const fd = openSync(file, "r");
  const head = Buffer.alloc(4);
  readSync(fd, head, 0, 4, 0);
  const dim = head.readInt32LE(0);
  const rowBytes = 4 + 4 * dim;
  const buf = Buffer.alloc(rowBytes * rows);
  const got = readSync(fd, buf, 0, buf.length, 0);
  closeSync(fd);
  const n = Math.floor(got / rowBytes);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < n; i++) out.set(new Float32Array(buf.buffer, buf.byteOffset + i * rowBytes + 4, dim), i * dim);
  return { data: out, rows: n, dim };
}

/// First `rows` vectors of an .fbin file (uint32 rows, uint32 dim, then rows*dim floats).
function readFbin(file, rows) {
  const fd = openSync(file, "r");
  const head = Buffer.alloc(8);
  readSync(fd, head, 0, 8, 0);
  const n = Math.min(rows, head.readUInt32LE(0)), dim = head.readUInt32LE(4);
  const buf = Buffer.alloc(n * dim * 4);
  readSync(fd, buf, 0, buf.length, 8);
  closeSync(fd);
  return { data: new Float32Array(buf.buffer, buf.byteOffset, n * dim), rows: n, dim };
}

const readVectors = (file, rows) => (file.endsWith(".fbin") ? readFbin(file, rows) : readFvecs(file, rows));

/// .ibin ground truth: uint32 rows, uint32 k, then rows*k int32.
function readIbin(file) {
  const buf = readFileSync(file);
  const rows = buf.readUInt32LE(0), k = buf.readUInt32LE(4);
  return { data: new Int32Array(buf.buffer.slice(buf.byteOffset + 8, buf.byteOffset + 8 + rows * k * 4)), rows, k };
}

const dir = path.join(root, "data", dataset);
const m = manifest(dir);
const base = readVectors(path.join(dir, m.base), N);
const queries = readVectors(path.join(dir, m.queries), NQ);
const gt = readIbin(path.join(dir, `gt.n${N}.q${NQ}.k100.${m.metric}.ibin`));

const { default: createEngine } = await import(path.join(root, "build-wasm/vs_engine.js"));
const E = await createEngine();
const copy = (typed, heap) => {
  const ptr = E._malloc(typed.byteLength);
  heap.set(typed, ptr / typed.BYTES_PER_ELEMENT);
  return ptr;
};
const str = (s) => E.stringToNewUTF8(s);
const json = (ptr) => {
  const v = JSON.parse(E.UTF8ToString(ptr));
  if (v.error) throw new Error(v.error);
  return v;
};

const pb = copy(base.data, E.HEAPF32), pq = copy(queries.data, E.HEAPF32), pg = copy(gt.data, E.HEAP32);
const ds = E._vs_dataset_load(str(dataset), str(m.metric), pb, base.rows, pq, queries.rows, base.dim, pg, gt.k);
if (ds < 0) throw new Error(E.UTF8ToString(E._vs_last_error()));
const id = E._vs_index_build(ds, str(type), str(build));
if (id < 0) throw new Error(E.UTF8ToString(E._vs_last_error()));
const info = json(E._vs_index_info(id));
console.log(`${dataset} ${type} build=${build || "-"}: ${info.vectors} vectors, build ${info.build_s.toFixed(2)} s, ` +
            `${(info.memory_bytes / 2 ** 20).toFixed(1)} MiB`);
console.log("search        R@1     R@10    dist/q      QPS   p50 ms   p99 ms   clock us");
for (const spec of searches.split("|")) {
  const r = json(E._vs_search_bench(id, str(spec), K, queries.rows, 300));
  console.log(`${spec.padEnd(10)} ${r.recall_at_1.toFixed(4)}  ${r.recall_at_k.toFixed(4)}  ${r.dist_per_query.toFixed(0).padStart(7)}` +
              `  ${r.qps.toFixed(0).padStart(7)}  ${r.lat_p50_ms.toFixed(4)}  ${r.lat_p99_ms.toFixed(4)}  ${r.clock_resolution_us.toFixed(3)}`);
}
