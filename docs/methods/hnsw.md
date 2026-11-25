# HNSW (hierarchical navigable small world)

`--index=hnsw`. This is a proximity graph. Each vector links to up to 2·M neighbors in the bottom
layer and M in each sparser upper layer. A query descends greedily through the upper layers,
then runs a beam search of width `ef` in the bottom layer. Neighbors are chosen with a
diversity heuristic.

Machine: Apple M4 (4P + 6E), 16 GB. k=10, 1000 queries. Batch uses 10 threads. Latency is 1 thread.

> **Correction (2026-11-26, after code review).** Neighbor pruning compared distances with `<=`
> instead of a strict `<`. With exact duplicates, which SIFT1M has, a node's kept twin then pruned
> every other candidate. The fix slightly raises HNSW recall on SIFT1M at the same ef and speed:
> ef=32 0.888 → 0.894, ef=64 0.956 → 0.961 (70,287 QPS, 0.057 ms), ef=128 0.985 → 0.989.
> Vamana (R=64, α=1.2) is unchanged within noise. The tables below were measured before the fix.
> No conclusion changes.

## Results at recall@10 ≥ 0.95

| Dataset | Build | ef | Recall | Batch QPS | Latency p50 | Build time | Memory |
|---|---|---|---|---|---|---|---|
| SIFT1M | M=16, efC=200 | 64 | 0.956 | 72,558 | 0.055 ms | 32 s | 619 MiB |
| SIFT1M (≥0.99) | M=32, efC=200 | 128 | 0.993 | 29,626 | 0.133 ms | 40 s | 741 MiB |
| GloVe-100 | M=48, efC=400 | 256 | 0.966 | 6,476 | 0.60 ms | 250 s | |
| GloVe-100 (≥0.99) | M=48, efC=400 | 1024 | 0.995 | 1,696 | 1.76 ms | 250 s | |
| DBpedia 1536-d | M=16, efC=200 | 48 | 0.951 | 8,191 | 0.37 ms | 36 s | |

Against other methods at ≥0.95 recall:

- **Latency:** 4x lower than IVF on SIFT, 1.9x on GloVe and 5.5x on DBpedia.
- **Batch throughput:** 1.8x grouped IVF on SIFT. Grouped IVF wins on GloVe (1.7x) and DBpedia (1.4x) because it batches on the matrix units.
- **Against the libraries** (SIFT, M=16, ef=64): 1.5x FAISS and 2.2x hnswlib on batch QPS, 2.1x and 3.0x on latency.

## Parameters

| Parameter | Guidance |
|---|---|
| `M` | 16 for SIFT-like data. Use 32 for ≥0.99 recall and 48 for hard data (GloVe plateaus at 0.930 with M=16). Graph memory is about 8.6·M bytes per vector |
| `ef_construction` | 200 is enough. 100 builds 1.9x faster for about 30% lower QPS at 0.95. 400 brings no gain on SIFT |
| `ef` | The recall knob, raised to k if smaller. On SIFT, 64 gives 0.956 and 128 gives 0.986 |
| `heuristic=0` | Ablation only. It needs 4.7x the work on SIFT and fragments the bottom layer |
| `hierarchy=0` | A single layer, +2–6% work in high dimensions, +34% at 8-d. A valid choice for embeddings |

## Cost

- **Build:** 1.7 s (100K), 31 s (1M). Build time grows about n^1.1. Parallel insertion speeds up 5.4x on 10 threads.
- **Memory:** vectors plus about 138 bytes per vector at M=16. Adds are supported. Deletes are not yet supported.
- **Hard queries:** recall falls with the query's local intrinsic dimensionality. On GloVe at ef=64,
  the easiest 10% of queries reach 1.00 recall and the hardest 10% reach 0.29.

## When to use it

Use HNSW when single-query latency matters, or on easy-to-medium data at high recall. Prefer
grouped IVF for large offline batches of high-dimensional queries, and for indexes rebuilt often,
since IVF builds 40x faster.

Details are in [Phase 3](../phase3.md). The data is in `results/phase3-{hnsw,ablation,glove,libs}.csv`.
