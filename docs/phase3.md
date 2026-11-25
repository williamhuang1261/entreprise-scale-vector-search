# Phase 3: Graph indexes

Phase 3 adds HNSW, its single-layer variant (an NSW-style graph), and Vamana, the graph behind
DiskANN. **Graphs win single-query latency on every dataset. IVF still wins batch throughput on
two of the three,** because grouped IVF runs on the matrix units and graph traversal cannot be
batched. The HNSW implementation beats both reference libraries on this machine.

| At recall@10 ≥ 0.95 | SIFT1M | GloVe-100 | DBpedia 1536-d |
|---|---|---|---|
| Graph latency, 1 thread | **0.055 ms** (HNSW) | **0.60 ms** (HNSW M=48) | **0.37 ms** (HNSW) |
| IVF latency, 1 thread | 0.22 ms | 1.11 ms | 2.04 ms |
| Graph batch QPS | **72,558** | 6,476 | 8,191 |
| Grouped IVF batch QPS | 39,880 | **11,051** | **11,135** |
| Exact (GEMM) batch QPS | 4,289 | 4,199 | 3,757 |

> **Correction (2026-11-26, after code review).** Neighbor pruning compared distances with `<=`
> instead of a strict `<`. With exact duplicates, which SIFT1M has, a node's kept twin then pruned
> every other candidate. The fix slightly raises HNSW recall on SIFT1M at the same ef and speed:
> ef=32 0.888 → 0.894, ef=64 0.956 → 0.961 (70,287 QPS, 0.057 ms), ef=128 0.985 → 0.989.
> Vamana (R=64, α=1.2) is unchanged within noise. The tables below were measured before the fix.
> No conclusion changes.

Machine: Apple M4 (4P + 6E), 16 GB. All runs use k=10 and 1000 queries. Batch uses 10 threads.
Latency is one query at a time on one thread. Per-method reports are
[hnsw.md](methods/hnsw.md) and [vamana.md](methods/vamana.md).

![Batch throughput vs recall](figures/phase3-pareto-qps.png)

![Latency vs recall](figures/phase3-pareto-latency.png)

## What was built

| Component | Notes |
|---|---|
| `graph_common.hpp` | Beam search with a reusable visited-set pool. Neighbor vectors are prefetched before distances are computed (the lesson from LSH). One pruning routine covers HNSW's diversity heuristic (α=1) and Vamana's RobustPrune (α>1) |
| `hnsw` | Parallel insertion with striped locks. `heuristic=0` keeps plain k-NN edges. `hierarchy=0` gives a single layer. Both exist for the ablation |
| `vamana` | Random R/2-regular start graph, two refinement passes from the medoid (α=1, then α). Parallel, locked reverse edges |
| Harness | `--per-query=FILE` writes each query's recall and distance count |
| Experiments | `scripts/phase3_experiments.sh`. Dataset size is adjustable with `VS_MAX_BASE` and `VS_MAX_QUERIES` (see `scripts/common.sh`) |
| Library comparison | `scripts/compare_libs.py` runs hnswlib and FAISS on the same files, queries and timing method |

## Against hnswlib and FAISS

![Library comparison](figures/phase3-libs.png)

SIFT1M, M=16, ef_construction=200:

| Library | ef | Recall@10 | Batch QPS | Latency p50 | Build |
|---|---|---|---|---|---|
| **vsearch** | 64 | 0.956 | **72,558** | **0.055 ms** | **32 s** |
| FAISS HNSW | 64 | 0.964 | 49,382 | 0.115 ms | 54 s |
| hnswlib | 64 | 0.958 | 32,374 | 0.166 ms | 69 s |

The goal for this phase was to come within 1.5–2x of these established libraries. Instead vsearch is 1.5x FAISS on
batch throughput and 2.1x on latency. Recall at the same ef is nearly identical, so the graphs
are of equal quality and the difference is speed per step. Two caveats:

- **hnswlib's SIMD distances are x86-only (SSE/AVX).** The arm64 wheel runs scalar loops, which
  explains most of its gap.
- **Python call overhead was estimated, not measured,** at a few microseconds per binding call.
  That is small next to the 115–170 µs latencies of the two libraries.

The same script checks earlier phases. FAISS IVF (nlist=1024, nprobe=32) gives 0.975 recall at
5,901 QPS, against vsearch's per-query IVF at 0.975 and 6,014 QPS, so they are equal. Grouped IVF
is 6.7x faster than both. FAISS exact search runs at 2,481 QPS against vsearch's GEMM search at
4,289. On GloVe at ef=64 the order of the three libraries is the same: vsearch at 54,864 QPS and
0.063 ms, FAISS at 44,037 and 0.123 ms, hnswlib at 32,738 and 0.158 ms, all at 0.76–0.77 recall.

## Does the hierarchy matter? Does the heuristic?

![Ablation](figures/phase3-ablation.png)

The test uses four graphs with identical M=16 and ef_construction=200, measured by the work each
does: distance computations per query at a given recall.

| Dataset | Full HNSW | One layer | k-NN edges + layers | k-NN edges, one layer |
|---|---|---|---|---|
| SIFT1M (0.95 recall) | 1,252 | 1,321 (+6%) | 5,920 (+373%) | 1,718 (+37%) |
| DBpedia (0.95) | 986 | 1,005 (+2%) | 1,410 (+43%) | 1,441 (+46%) |
| Clustered 8-d, 1M (0.95) | 234 | 313 (+34%) | 366 (+56%) | 747 (+219%) |
| GloVe (best recall, ef=512) | 0.930 | 0.927 | 0.886 | 0.887 |

- **The hierarchy barely matters in high dimensions**: +2% to +6% on SIFT, DBpedia and GloVe. It
  matters in low dimensions (+34% on 8-d clustered data), where the bottom layer has long
  "highway-less" paths. This matches recent findings that flat graphs suffice for embeddings.
  Dropping the layers saves 3.3% of graph memory (133 against 138 bytes per vector).
- **The diversity heuristic is what makes HNSW work.** Without it, SIFT needs 4.7x the work and
  GloVe loses 4 points of recall. Plain k-NN edges cluster inside dense regions and leave few
  long links.
- **Without the heuristic, the bottom layer even fragments.** On SIFT only 42% of nodes are
  reachable from the entry point along bottom-layer edges, and the upper layers hide the damage by
  routing into the separate pieces. With the heuristic, more than 99.9% are reachable.
- **On inner-product data, about 8% of nodes are unreachable even with the heuristic** (the unit
  test fixture). Low-norm vectors are rarely anyone's neighbor under IP. They are also rarely the
  answer, so recall survives.

## HNSW parameters (SIFT1M)

| Build | Build | Memory | Graph bytes/vector | Best at ≥ 0.95: ef, recall, QPS, p50 |
|---|---|---|---|---|
| M=8 | 23 s | 559 MiB | 74 | 192, 0.967, 43,172, 0.112 ms |
| **M=16** | 32 s | 619 MiB | 138 | **64, 0.956, 72,558, 0.055 ms** |
| M=32 | 40 s | 741 MiB | 265 | 48, 0.963, 62,603, 0.061 ms |
| M=16, efC=100 | 17 s | 619 MiB | 138 | 96, 0.970, 52,397, 0.078 ms |
| M=16, efC=400 | 60 s | 619 MiB | 138 | 64, 0.960, 68,736, 0.059 ms |

M=16 is the sweet spot for SIFT. For 0.99 recall, M=32 wins (29,626 QPS at ef=128). Graph
memory is 27% on top of SIFT's 512-byte vectors, but only 2% on top of DBpedia's 6 KB vectors.

**GloVe needs a denser graph.** With M=16 it plateaus at 0.930, even at ef=512. With M=48 and
efC=400 it reaches 0.966 at ef=256, 0.995 at ef=1024 and 0.999 at ef=2048. No IVF setting
reached 0.99 there. The price is a 250 s build.

## Vamana and α

| Build (SIFT1M) | Build | Best at ≥ 0.95: ef, QPS, p50, distances per query |
|---|---|---|
| R=32, α=1.0 | 43 s | 64, 67,736, 0.061 ms, 1,246 |
| R=32, α=1.2 | 52 s | 96, 49,502, 0.089 ms, 1,819 |
| R=32, α=1.4 | 52 s | 128, 41,527, 0.110 ms, 2,125 |
| R=64, α=1.0 | 51 s | 64, 62,606, 0.064 ms, 1,372 |
| **R=64, α=1.2** | 96 s | **24, 72,235, 0.051 ms, 1,272** |

- **α>1 costs distance computations at R=32,** about 46% more at α=1.2.
- **At R=64, α=1.2 is the best Vamana result:** 72,235 QPS, matching HNSW, and it needs a beam of only 24.
- **α buys shorter search paths, not fewer distances.** That matters most when every hop is a disk
  read, which is DiskANN's setting and Phase 5's topic.
- **Vamana builds 1.6x slower than HNSW** at the same size, with no other advantage in memory.

## Build scaling

| Vectors (SIFT) | HNSW build | Vamana build |
|---|---|---|
| 100K | 1.7 s | 3.4 s |
| 250K | 6.9 s | 11.6 s |
| 500K | 13.6 s | 23.0 s |
| 1M | 31.4 s | 51.2 s |

Build time grows slightly faster than n: 18.5x for 10x the data, because deeper searches
are needed during insertion. That extrapolates to about 6 minutes for 10M. Parallel insertion
scales 3.8x on the 4 performance cores and 5.4x on all 10 threads (250K vectors: 30.8 s to
5.7 s). Striped locks are enough at this scale. IVF builds 40x faster (0.8 s), which matters
for frequently rebuilt indexes.

## Which queries are hard?

![Hard queries](figures/phase3-hard-queries.png)

Each query's local intrinsic dimensionality (LID) is estimated from the distances to its 100
true neighbors (maximum likelihood). High LID means the neighbors are all at nearly the same
distance, so the neighborhood looks high-dimensional.

| Mean recall@10 by LID decile | Easiest 10% | Median | Hardest 10% | Correlation with LID |
|---|---|---|---|---|
| SIFT, HNSW ef=64 | 0.996 | 0.980 | 0.850 | −0.47 |
| SIFT, IVF nprobe=8 | 0.984 | 0.847 | 0.643 | −0.53 |
| GloVe, HNSW ef=64 | 1.000 | 0.892 | **0.292** | −0.77 |
| GloVe, HNSW ef=128 | 1.000 | 0.952 | 0.415 | −0.74 |
| GloVe, IVF nprobe=32 | 0.989 | 0.946 | 0.610 | −0.60 |

- **LID explains GloVe's difficulty.** Its LID distribution sits higher (median 31 against SIFT's 20)
  and has a long tail up to 82. The hardest tenth of GloVe queries gets 0.29 recall at ef=64. They
  are the reason the average plateaus.
- **Relative contrast correlates too,** at +0.29 to +0.54, but less than LID.
- **Graphs and IVF fail differently.** HNSW is better on easy and medium queries. On the hardest
  GloVe decile, IVF at nprobe=32 (0.61) beats HNSW at ef=128 (0.42). A graph walk stalls in
  regions where every neighbor looks alike, while IVF's exhaustive list scans do not depend on
  navigation. This argues for adaptive per-query effort (planned for Phase 8): spend a larger ef only
  on high-LID queries, which can be predicted from the first distances the search sees.
- **Out-of-distribution queries were not tested directly.** None of the datasets has a separate
  query distribution. High-LID queries are the closest proxy.

## Quick runs

`VS_MAX_BASE=10000 scripts/phase3_experiments.sh glove` runs the dense-graph GloVe sweep on
10,000 vectors in about 7 seconds. Results go to `results/n10000-qall/`. At that size GloVe is
easy: HNSW M=16 plateaus at 0.9945, M=48 reaches 0.9987, and Vamana R=64 reaches 1.0. Small
subsets are good for smoke tests. They hide the high-LID tail that makes the full dataset hard.

## Next steps

- **Phase 4:** graph search on compressed vectors (PQ distances to navigate, re-rank with full
  vectors). Graph memory is small next to the vectors, so compressing the vectors is what
  moves 100M within reach.
- **Phase 5:** Vamana with α=1.2 and R=64 needs short paths (ef=24 at 0.95), the property that
  matters when each hop is an SSD read.
- **Phase 6:** HNSW supports inserts natively (`add`), and deletions are the open problem.
- **Phase 8:** adaptive ef per query, driven by an LID estimate from the first few distances.

## Reproduce

```sh
scripts/phase3_experiments.sh all            # ~45 min at full size; writes results/phase3-*.csv
.venv/bin/python scripts/phase3_figures.py > results/phase3-tables.md
```
