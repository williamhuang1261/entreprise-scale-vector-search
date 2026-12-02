// Browser check for the WebAssembly engine: builds HNSW on siftsmall in a Web Worker and reports
// recall, throughput and latency, plus the browser's clock resolution and whether the page is
// cross-origin isolated (which decides how finely queries can be timed).
//
//   emcmake cmake -S . -B build-wasm -G Ninja && cmake --build build-wasm
//   python3 -m http.server 8000      (from the repository root)
//   open http://localhost:8000/dashboard/tools/browser_check/
import createEngine from "../../../build-wasm/vs_engine.js";

/// .fvecs / .ivecs: each row is an int32 dimension followed by that many 4-byte values.
function parseVecs(buffer, Typed) {
  const view = new DataView(buffer);
  const dim = view.getInt32(0, true);
  const rows = buffer.byteLength / (4 + 4 * dim);
  const out = new Typed(rows * dim);
  for (let i = 0; i < rows; i++) out.set(new Typed(buffer, i * (4 + 4 * dim) + 4, dim), i * dim);
  return { data: out, rows, dim };
}

async function fetchVecs(url, Typed) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return parseVecs(await response.arrayBuffer(), Typed);
}

/// Smallest step of performance.now(), in microseconds.
function jsClockResolution() {
  let best = Infinity;
  for (let i = 0; i < 20; i++) {
    const a = performance.now();
    let b = performance.now();
    while (b === a) b = performance.now();
    best = Math.min(best, (b - a) * 1000);
  }
  return best;
}

self.onmessage = async () => {
  const report = { userAgent: navigator.userAgent, crossOriginIsolated: self.crossOriginIsolated,
                   cores: navigator.hardwareConcurrency, jsClockUs: jsClockResolution() };
  try {
    const t0 = performance.now();
    const E = await createEngine();
    report.engineLoadMs = performance.now() - t0;
    const dir = "../../../data/siftsmall/";
    const [base, queries, gt] = await Promise.all([
      fetchVecs(dir + "siftsmall_base.fvecs", Float32Array),
      fetchVecs(dir + "siftsmall_query.fvecs", Float32Array),
      fetchVecs(dir + "siftsmall_groundtruth.ivecs", Int32Array),
    ]);
    const copy = (typed, heap) => {
      const ptr = E._malloc(typed.byteLength);
      heap.set(typed, ptr / typed.BYTES_PER_ELEMENT);
      return ptr;
    };
    const str = (s) => E.stringToNewUTF8(s);
    const json = (ptr) => JSON.parse(E.UTF8ToString(ptr));
    const ds = E._vs_dataset_load(str("siftsmall"), str("l2"), copy(base.data, E.HEAPF32), base.rows,
                                  copy(queries.data, E.HEAPF32), queries.rows, base.dim, copy(gt.data, E.HEAP32), gt.dim);
    const id = E._vs_index_build(ds, str("hnsw"), str(""));
    if (id < 0) throw new Error(E.UTF8ToString(E._vs_last_error()));
    report.index = json(E._vs_index_info(id));
    report.searches = {};
    for (const spec of ["ef=16", "ef=32", "ef=64"]) report.searches[spec] = json(E._vs_search_bench(id, str(spec), 10, queries.rows, 300));
  } catch (e) {
    report.error = String(e);
  }
  self.postMessage(report);
};
