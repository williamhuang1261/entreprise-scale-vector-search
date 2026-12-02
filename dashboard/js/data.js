// Loading the exported datasets (dashboard/data/datasets.json and its raw arrays).
// Works in the browser and in Node: the caller supplies `read(path) -> Promise<ArrayBuffer>`.

/// Decode a raw little-endian array described in datasets.json into a Float32Array / Int32Array.
export function decode(buffer, file) {
  switch (file.dtype) {
    case "uint8":
      return Float32Array.from(new Uint8Array(buffer));
    case "float32":
      return new Float32Array(buffer);
    case "int32":
      return new Int32Array(buffer);
    default:
      throw new Error(`unsupported dtype ${file.dtype}`);
  }
}

/// The manifest: {cap, datasets: [{name, title, metric, dim, vectors, queries, files, ...}]}.
export async function loadManifest(read) {
  return JSON.parse(new TextDecoder().decode(await read("datasets.json")));
}

/// One dataset's arrays: {base: Float32Array, queries: Float32Array, groundtruth: Int32Array}.
export async function loadDataset(read, dataset) {
  const entries = await Promise.all(
    ["base", "queries", "groundtruth"].map(async (key) => {
      const file = dataset.files[key];
      const buffer = await read(file.path);
      if (buffer.byteLength !== file.bytes) throw new Error(`${file.path}: expected ${file.bytes} bytes, got ${buffer.byteLength}`);
      return [key, decode(buffer, file)];
    }),
  );
  return Object.fromEntries(entries);
}
