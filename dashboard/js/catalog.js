// The index types the playground offers, in plain words, with the build choices worth trying and
// the one search setting ("knob") that trades recall for speed. Values match the native reference
// runs (scripts/export_native_reference.py), so default builds can be compared with the M4 build.
//
// A build field has either fixed `values` or `valuesFor(dim)` (product-quantization code sizes must
// divide the dimension), and may apply only `when(choice)` holds.

/// Divisors of the dimension from 8 to 64: the product-quantization code sizes (bytes) that fit.
function codeSizes(dim) {
  const out = [];
  for (let m = 8; m <= 64; m++) if (dim % m === 0) out.push(m);
  return out;
}
const closest = (values, target) => values.reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));

export const INDEXES = [
  {
    type: "flat",
    name: "Brute force",
    blurb: "Compares the query with every vector. Always exact: the baseline every other index is measured against.",
    build: [],
    knob: null,
  },
  {
    type: "hnsw",
    name: "HNSW graph",
    blurb: "A layered graph of nearest neighbors. A query walks the graph greedily; ef is how many candidates it keeps while walking.",
    build: [
      { key: "M", label: "Edges per node (M)", values: [8, 16, 32], default: 16 },
      { key: "ef_construction", label: "Build effort (ef_construction)", values: [64, 200], default: 200 },
    ],
    knob: { key: "ef", label: "Candidates kept (ef)", values: [10, 16, 24, 32, 48, 64, 96, 128, 192, 256], default: 32 },
  },
  {
    type: "vamana",
    name: "Vamana graph",
    blurb: "The single-layer graph behind DiskANN, pruned to keep long-range edges (alpha). Searched like HNSW.",
    build: [
      { key: "R", label: "Edges per node (R)", values: [16, 32, 64], default: 32 },
      { key: "alpha", label: "Pruning (alpha)", values: [1, 1.2], default: 1.2 },
    ],
    knob: { key: "ef", label: "Candidates kept (ef)", values: [10, 16, 24, 32, 48, 64, 96, 128, 192, 256], default: 32 },
  },
  {
    type: "ivf",
    name: "IVF (inverted file)",
    blurb: "k-means splits the vectors into lists. A query scans only the lists whose centers are nearest to it.",
    build: [{ key: "nlist", label: "Lists (nlist)", values: [25, 100, 400], default: 100 }],
    knob: { key: "nprobe", label: "Lists scanned (nprobe)", values: [1, 2, 4, 8, 16, 32, 64, 128], default: 8 },
  },
  {
    type: "quant",
    name: "Compressed codes",
    blurb: "Each vector is compressed to a few bytes and the codes are scanned; the best candidates can then be re-ranked with the full vectors.",
    build: [
      { key: "q", label: "Code", values: ["pq", "sq8", "sq4", "bin", "rabitq"], default: "pq",
        names: { pq: "product quantization", sq8: "8-bit scalar", sq4: "4-bit scalar", bin: "binary (1 bit)", rabitq: "RaBitQ" } },
      { key: "M", label: "Code bytes (M)", valuesFor: codeSizes, defaultFor: (dim) => closest(codeSizes(dim), dim / 4),
        when: (choice) => (choice.q ?? "pq") === "pq" },
    ],
    knob: { key: "rerank", label: "Re-ranked candidates (× k)", values: [0, 1, 2, 5, 10, 20], default: 0 },
  },
  {
    type: "ivfpq",
    name: "IVF-PQ",
    blurb: "IVF lists of product-quantized codes: how billion-scale indexes fit in memory. Full vectors are kept for re-ranking 10 × k candidates.",
    build: [
      { key: "nlist", label: "Lists (nlist)", values: [25, 100], default: 100 },
      { key: "M", label: "Code bytes (M)", valuesFor: codeSizes, defaultFor: (dim) => closest(codeSizes(dim), dim / 8) },
    ],
    fixed: { build: "keep_raw=1", search: "rerank=10" },
    knob: { key: "nprobe", label: "Lists scanned (nprobe)", values: [1, 2, 4, 8, 16, 32, 64], default: 8 },
  },
  {
    type: "kdtree",
    name: "k-d tree",
    blurb: "Splits space along one axis at a time. Exact with no leaf budget, but in high dimensions it must visit most leaves anyway.",
    build: [],
    knob: { key: "max_leaves", label: "Leaves visited (max_leaves)", values: [1, 4, 16, 64, 256], default: 16 },
  },
  {
    type: "lsh",
    name: "LSH",
    blurb: "Random hash functions put nearby vectors in the same buckets. More probed buckets find more neighbors.",
    build: [],
    knob: { key: "probes", label: "Buckets probed per table", values: [1, 2, 4, 8, 16, 32, 64], default: 8 },
  },
];

/// The build fields that apply to a choice, with their values and default for this dimension.
export function buildFields(entry, choice, dim) {
  return entry.build
    .filter((b) => !b.when || b.when(choice))
    .map((b) => ({ ...b, values: b.valuesFor ? b.valuesFor(dim) : b.values, default: b.defaultFor ? b.defaultFor(dim) : b.default }));
}

/// "key=value,..." for a build, in catalog order (the same string the reference runs use).
export function buildSpec(entry, choice, dim) {
  const parts = buildFields(entry, choice, dim).map((b) => `${b.key}=${choice[b.key] ?? b.default}`);
  if (entry.fixed?.build) parts.push(entry.fixed.build);
  return parts.join(",");
}

/// "key=value,..." for one search setting of the knob.
export function searchSpec(entry, value) {
  const parts = [];
  if (entry.knob) parts.push(`${entry.knob.key}=${value}`);
  if (entry.fixed?.search) parts.push(entry.fixed.search);
  return parts.join(",");
}

/// Knob values that make sense for a build (nprobe cannot exceed the number of lists).
export function knobValues(entry, choice) {
  if (!entry.knob) return [];
  const nlist = choice.nlist ?? entry.build.find((b) => b.key === "nlist")?.default;
  return entry.knob.values.filter((v) => !(entry.knob.key === "nprobe" && nlist && v > nlist));
}

/// A short human label for a build: "HNSW graph · M=16 · ef_construction=200".
export function buildLabel(entry, choice, dim) {
  const parts = buildFields(entry, choice, dim).map((b) => {
    const v = choice[b.key] ?? b.default;
    return b.key === "q" ? (b.names?.[v] ?? v) : `${b.key}=${v}`;
  });
  return [entry.name, ...parts].join(" · ");
}
