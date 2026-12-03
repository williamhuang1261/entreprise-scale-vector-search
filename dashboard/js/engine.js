// The page's side of the engine worker. `engine(op, args)` talks to one shared worker (the
// playground); `EngineWorker` is a separate worker each (a shard server in the live cluster).

export class EngineWorker {
  constructor() {
    this.worker = new Worker(new URL("./engine-worker.js", import.meta.url), { type: "module" });
    this.next = 1;
    this.pending = new Map();
    this.closed = false;
    this.worker.onmessage = ({ data: { id, result, error } }) => {
      const p = this.pending.get(id);
      if (!p) return;
      this.pending.delete(id);
      if (error !== undefined) p.reject(new Error(error));
      else p.resolve(result);
    };
    this.worker.onerror = (e) => this.fail(e.message || "the search engine failed to start");
  }

  /// Run one engine operation in this worker: init, load, build, bench, query, free, ...
  call(op, args = {}, transfer = []) {
    if (this.closed) return Promise.reject(new Error("connection reset"));
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, op, args }, transfer);
    });
  }

  fail(message) {
    for (const p of this.pending.values()) p.reject(new Error(message));
    this.pending.clear();
  }

  /// Stop the worker at once, like a crashed machine: its pending requests fail immediately, as a
  /// dropped connection would make them.
  terminate() {
    this.closed = true;
    this.worker.terminate();
    this.fail("connection reset");
  }
}

let shared = null;

/// Run one operation on the shared engine worker (the playground and data preparation).
export function engine(op, args = {}) {
  shared ??= new EngineWorker();
  return shared.call(op, args);
}
