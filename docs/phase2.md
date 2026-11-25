# Phase 2: Classic approximate search

Phase 2 adds four classic approximate methods: a k-d tree, locality-sensitive hashing (LSH),
k-means, and an inverted-file index (IVF) built on k-means. **IVF is the clear winner.** At 95%+
recall@10 it beats the strongest exact baseline from Phase 1 on every dataset. That baseline is
GEMM brute force at about 4,200 QPS.

| Dataset | IVF batch QPS | vs exact batch | IVF latency, 1 thread | vs exact, 1 thread |
|---|---|---|---|---|
| SIFT1M | 39,880 (recall 0.983) | **9.3x** | 0.22 ms (0.971) | **37x** |
| GloVe-100 | 11,051 (0.964) | **2.6x** | 1.11 ms (0.964) | **6.7x** |
| DBpedia OpenAI 1536-d | 11,135 (0.976) | **3.0x** | 2.04 ms (0.976) | **4.5x** |

The batch numbers depend on a new **grouped** strategy. It applies Phase 1's lesson to IVF:
queries that probe the same list share one matrix multiply. Classic per-query IVF beats exact
batch search only on SIFT. The k-d tree and LSH lose to exact search at high recall on every
dataset. The per-method performance reports are in [methods/](methods/README.md).

Machine: Apple M4 (4P + 6E), 16 GB. All runs use k=10 and 1000 queries. Batch QPS uses 10
threads. Latency is one query at a time on one thread.

![Batch throughput vs recall](figures/phase2-pareto-qps.png)

![Single-query latency vs recall](figures/phase2-pareto-latency.png)

## What was built

| Component | File | Notes |
|---|---|---|
| k-means | `include/vs/kmeans.hpp` | Lloyd or mini-batch. Random or k-means++ init. Empty clusters are split. Each iteration's assignment is a GEMM flat search over the centroids |
| IVF-Flat | `include/vs/ivf_index.hpp` | Lists stored contiguously. The coarse quantizer is a flat index. `strategy=query\|grouped`. fp16 storage |
| k-d tree | `include/vs/kdtree_index.hpp` | Median split on the widest dimension. Best-bin-first with a valid lower bound, so it is exact unless `max_leaves` is set |
| LSH | `include/vs/lsh_index.hpp` | SimHash (cosine) or p-stable (L2). Query-directed multi-probe. Sorted bucket arrays. Base hashed by GEMM |
| Harness | `bench.hpp` | New `dist_per_query` (the work an index does) and `index_stats` (e.g. list imbalance) columns |

## The k-d tree and the curse of dimensionality

![k-d tree vs dimension](figures/phase2-kdtree-dims.png)

The test uses exact search over 100K vectors, one thread, against single-threaded NEON brute force.

| Dimensions | Gaussian: % compared | Gaussian: speedup | Clustered: % compared | Clustered: speedup |
|---|---|---|---|---|
| 2 | 0.05% | 306x | 0.05% | 309x |
| 8 | 10% | 2.8x | 1.4% | 21x |
| 16 | 97% | 0.30x | 4% | 6.5x |
| 32 | 100% | 0.32x | 16% | 1.8x |
| 128 | 100% | 0.36x | 89% | 0.39x |

- **On uniform Gaussian data the tree collapses between 8 and 16 dimensions.** Past that point it compares
  every vector and runs 3x slower than brute force, because of the heap, the tree walk and
  scattered leaves.
- **Clustered data keeps the tree useful until about 50 dimensions.** What matters is the intrinsic
  dimension of the data, not the nominal one.
- **Real SIFT (128-d) behaves like Gaussian data.** The tree compares 99% of vectors and runs at 0.4x brute force.
- **A leaf budget does not rescue it.** On SIFT1M, `max_leaves=8192` reaches 0.90 recall at 1,132 QPS,
  where IVF reaches 0.98 recall at 40K. On GloVe it never passes 0.51.

## IVF: how many lists?

![IVF nlist sweep](figures/phase2-ivf-nlist.png)

These are the best configurations at recall@10 ≥ 0.95 on SIFT1M (√N = 1000):

| nlist | Build | Per-query QPS | Grouped QPS | Latency, 1 thread | Distances per query |
|---|---|---|---|---|---|
| 256 | 0.3 s | 3,165 | **39,880** | 0.55 ms | 69,730 |
| 1024 | 0.8 s | 6,014 | 39,781 | 0.31 ms | 36,027 |
| 4096 | 5.5 s | 11,360 | 33,361 | **0.22 ms** | 21,871 |
| 16384 | 65 s | **15,764** | 21,739 | 0.30 ms | 25,534 |

The "nlist ≈ √N" rule is a compromise, and the right value depends on the workload:

- **Grouped batch search prefers few, large lists.** More queries share each list, so each
  matrix multiply is bigger. 256 to 1024 lists is best.
- **Per-query work prefers many small lists**, since each probe scans less. Latency is lowest
  at 4096 (≈4√N). At 16384 the coarse step, 16,384 centroid distances per query, starts to
  dominate, and the build takes 65 s.

## IVF: list balance and tail latency

| Dataset | nlist | Imbalance | Largest list / mean | p99 / p50 latency (nprobe=16) |
|---|---|---|---|---|
| SIFT1M | 1024 | 1.19 | 4.1x | 2.2 |
| GloVe-100 | 1024 | 1.44 | 4.7x | 1.5 |
| DBpedia | 316 | 1.26 | 3.1x | 1.3 |

The imbalance factor is n·Σ|list|² / (Σ|list|)², the expected scan cost relative to equal lists.
GloVe is the most skewed. Its frequent words crowd into dense regions, so queries land in big
lists, and that adds to its difficulty: it needs `nprobe=128` (12.5% of lists) for 0.96 recall,
where SIFT needs 32. Tail-latency ratios stay modest at 1.3–2.2.

## k-means training: what matters

SIFT1M, nlist=1024:

| Training | Train time | Imbalance | Distances per query (nprobe=8) | Recall@10 (8 / 32) |
|---|---|---|---|---|
| 2,048 points (2 per list) | 0.03 s | **2.71** | **20,664** | 0.838 / 0.979 |
| 8,192 | 0.1 s | 1.71 | 13,572 | 0.822 / 0.976 |
| 65,536 (default, 64 per list) | 0.5 s | 1.19 | 10,128 | 0.816 / 0.975 |
| 1M (all) | 6.6 s | **1.08** | 9,542 | 0.827 / 0.979 |
| k-means++ init | 0.9 s | 1.23 | 10,430 | 0.819 / 0.975 |
| mini-batch, 1000 steps | 4.2 s | 1.17 | 9,992 | 0.830 / 0.979 |
| 1 Lloyd iteration | 0.1 s | 1.42 | 11,299 | 0.802 / 0.969 |

- **Recall at a fixed nprobe hardly depends on training.** It spans 0.80 to 0.84 across every row.
- **Poor training shows up as imbalance.** Training on 2 points per list leaves lists so uneven
  that each query does 2.2x the distance computations for the same recall. That is slower search
  and a worse tail.
- **About 64 training points per list is enough.** Training on all 1M points takes 8x longer and
  cuts per-query work by a further 6%. Neither k-means++ nor mini-batch beats plain random-init Lloyd.

## LSH: random access is the bottleneck

On SIFT1M, the best LSH configurations are:

| Build | Probes | Recall@10 | QPS | Distances per query | Memory |
|---|---|---|---|---|---|
| 32 tables × 16 bits | 2 | 0.912 | 2,399 | 46,073 | 642 MiB |
| 32 tables × 16 bits | 8 | 0.977 | 1,233 | 88,243 | 642 MiB |
| 16 tables × 12 bits | 32 | 0.993 | 443 | 257,509 | 553 MiB |

- **LSH needs 2.5x more distances than IVF for the same recall,** 88K against 36K at 0.975.
- **Each of those distances is a cache miss.** Candidates are scattered across memory, where
  IVF lists are contiguous, so each LSH distance also costs about twice as much. Overall LSH is 5x
  slower than per-query IVF, 32x slower than grouped IVF, and 3.5x slower than exact GEMM search.
- **Prefetching candidate rows 16 ahead gives 1.8x** (1,137 to 2,061 QPS). Sorting the
  candidates first to sweep memory forwards was slower.
- **Multi-probe beats more tables for memory.** 16 tables with 8 probes (0.910) matches 32 tables
  with 2 probes (0.912) using 77 MiB less, though it costs more time.
- **Fewer bits means bigger buckets, which raises recall and work.** At 12 bits LSH reaches 0.99 recall, at
  257K distances per query.
- **On the cosine datasets SimHash tops out early.** GloVe reaches 0.82 and DBpedia 0.77 with 32 tables
  and 12–14 probes. Neither reaches 0.9 in the tested range.

## Takeaways

1. **The baseline matters.** Against Phase 0's brute force (170 QPS) every method here looks great.
   Against Phase 1's GEMM search (4,200 QPS), only IVF wins at high recall, and per-query IVF
   wins only on easy data.
2. **Memory access patterns decide as much as algorithmic work.** At 0.975 recall, IVF computes
   28x fewer distances than brute force and LSH 11x fewer. LSH's distances are also scattered
   across memory rather than contiguous, so it ends up 5x slower than per-query IVF.
3. **Batching is IVF's biggest lever.** Grouping queries by list turns IVF into many small GEMMs.
   At the same configuration that is worth 6x–13x over per-query IVF with few large lists, and only
   1.4x with 16,384 small ones.
4. **Hard datasets are hard for every method.** GloVe needs 4x the nprobe of SIFT. Real
   embeddings at 1536 dimensions make every distance 12x more expensive than SIFT.

## Leads for Phase 3+

- **Graph indexes (HNSW, Vamana)** should beat IVF on single-query latency at high recall. GloVe
  is the dataset to watch, since IVF needs 12.5% of its lists there.
- **fp16 storage on IVF halves memory** (512 to 256 MiB) at equal recall, but does not speed
  up grouped search, which is compute-bound. Compression proper (PQ) belongs to Phase 4, where
  IVF's lists are the natural container for codes.
- **IVF build at 16384 lists (65 s)** is dominated by assigning 1M points to 16K centroids. A
  hierarchical coarse quantizer would fix it.
- **Inserts rebuild the list layout (O(n)).** Phase 6 needs appendable lists.

## Reproduce

```sh
scripts/phase2_experiments.sh all            # ~6 min; writes results/phase2-*.csv
.venv/bin/python scripts/phase2_figures.py > results/phase2-tables.md
```
