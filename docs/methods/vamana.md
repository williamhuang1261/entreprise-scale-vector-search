# Vamana (DiskANN graph)

`--index=vamana`. This is a single-layer graph with at most R edges per node, searched from the
dataset medoid. It is built by refining a random graph in two passes. Each node searches for
itself and keeps a RobustPrune'd subset of the nodes it visited. With α>1, some longer edges
are kept, which shortens search paths.

## Results, SIFT1M (at recall@10 ≥ 0.95)

| Build | Build time | ef | Recall | Batch QPS | Latency p50 | Distances per query |
|---|---|---|---|---|---|---|
| R=32, α=1.0 | 43 s | 64 | 0.959 | 67,736 | 0.061 ms | 1,246 |
| R=32, α=1.2 | 52 s | 96 | 0.958 | 49,502 | 0.089 ms | 1,819 |
| R=64, α=1.0 | 51 s | 64 | 0.966 | 62,606 | 0.064 ms | 1,372 |
| **R=64, α=1.2** | 96 s | **24** | 0.951 | **72,235** | **0.051 ms** | 1,272 |
| R=64, α=1.0 (≥0.99) | 51 s | 128 | 0.991 | 35,518 | 0.112 ms | |

On DBpedia (R=32, α=1.2, ef=64) it reaches 0.956 recall at 6,229 QPS and 0.45 ms. On full
GloVe, R=32 did not reach 0.95. On a 10,000-vector GloVe subset, R=64 with α=1.2 reaches
1.0 recall.

## Observations

- **Matches HNSW on SIFT** at its best setting (72K QPS at 0.95) and is slightly better at 0.99 recall.
- **α trades distance computations for path length.** At R=32, α=1.2 costs about 46% more
  distances. At R=64 it gives the shortest searches (ef=24 for 0.95). Short paths are the point
  when each hop is a disk read (Phase 5).
- **Builds 1.6x slower than HNSW** (51 s against 31 s at 1M). R=64 with α=1.2 takes 96 s.
- **Memory:** vectors plus (R+1)·4 bytes per vector, so 132 bytes at R=32.

## Connectivity repair and entry points (added in Phase 5)

On well-separated clusters in high dimensions, pruning can drop every edge between clusters, which
leaves islands. On 128-d data with 40 clusters, 3% of nodes were reachable and recall was 0.02.
`repair=1` (the default) reconnects unreachable parts. `entries=E` adds entry points near k-means
centroids, which brought recall to 0.94 on that data with E=64. On SIFT, 32 entry points give the same
recall with 21% fewer distance computations. See [Phase 5](../phase5.md#a-weakness-of-vamana-fixed).

## When to use it

Use it as the in-memory counterpart of a disk index, where short paths matter. In memory it is
a close alternative to HNSW with no clear advantage.

Details are in [Phase 3](../phase3.md#vamana-and-α). The data is in `results/phase3-vamana.csv`.
