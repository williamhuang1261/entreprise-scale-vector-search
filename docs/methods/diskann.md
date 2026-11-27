# DiskANN-style SSD graph

`--index=diskann`. A Vamana graph laid out on SSD. RAM holds only PQ codes, used to rank
candidates, and the node layout. Each node's full vector and neighbor list live together in 4 KB
sectors. A query reads the sectors of the `beam` best unexpanded candidates per round trip, ranks
their neighbors by PQ distance, and returns the visited nodes ranked by exact distance.

Results are at n=10,000, k=10, with the OS file cache bypassed so every read reaches the SSD.

| Dataset | ef | Recall@10 | Reads | Round trips | p50 | RAM / SSD bytes per vector |
|---|---|---|---|---|---|---|
| SIFT | 32 | 0.990 | 37 | 12.8 | 1.5 ms | 57 / 683 |
| SIFT | 64 | 0.998 | 56 | 20.3 | 2.5 ms | 57 / 683 |
| GloVe | 128 | 0.934 | 101 | 34.4 | 4.0 ms | 47 / 585 |
| DBpedia (1536-d) | 32 | 0.959 | 45 | 12.6 | 2.1 ms | 553 / 8,192 |

## Parameters

| Parameter | Guidance |
|---|---|
| `beam` | 4–8. Wider beams cut round trips, but each waits for its slowest read (SIFT p50: 3.0 / 2.5 / 2.6 / 4.0 ms at 1 / 4 / 8 / 16) |
| `layout` | `cluster` (k-means order) saves 29% of reads against original order. `pack` saves 24% and `bfs` 15%. It never changes the results |
| `cache_nodes` | Caching the 25% of nodes nearest the medoid in RAM saves 37% of reads |
| `entries` | 16–64 entry points cut latency by about 29% on SIFT. They are essential on well-separated clusters |
| `io` | `parallel` or `pool` (equal here). `sync` is 1.4–1.8x slower. `mmap` is for warm-cache use |
| `cache` | `nocache` (default) for real SSD behavior. `os` is about 30x faster when the file fits in RAM |
| `M` | PQ size for navigation. Default dim/4 bytes, so the RAM footprint is about M + 8 bytes per vector |

## When to use it

Use it when the vectors do not fit in RAM and recall must be high. Each query costs about
round trips × 120 µs on this SSD. If candidates can be found without reading the disk, IVF-PQ with
its vectors on SSD (`ivfpq raw=disk`) reaches the same recall in one round trip, at about half the
latency. The graph wins when the codes are too coarse to shortlist the right candidates.

Details are in [Phase 5](../phase5.md). The data is in `results/n10000-qall/phase5-*.csv`.
