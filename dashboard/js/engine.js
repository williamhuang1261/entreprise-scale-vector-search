// The page's side of the engine worker: one worker per page, calls queued in order.

let worker = null;
let next = 1;
const pending = new Map();

function start() {
  worker = new Worker(new URL("./engine-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data: { id, result, error } }) => {
    const p = pending.get(id);
    pending.delete(id);
    if (error !== undefined) p.reject(new Error(error));
    else p.resolve(result);
  };
  worker.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || "the search engine failed to start"));
    pending.clear();
  };
}

/// Run one engine operation in the worker: init, load, build, bench, query, free.
export function engine(op, args = {}) {
  if (!worker) start();
  const id = next++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, op, args });
  });
}
