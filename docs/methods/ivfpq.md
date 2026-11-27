# IVF-PQ

`--index=ivfpq`. An inverted file (k-means lists) that stores PQ codes of each vector's residual
from its list centroid, plus 4-byte ids. It supports 8-bit or 4-bit fast-scan codes, optional
re-ranking with kept float vectors, and **streaming builds**: train on a sample, then add batches,
so the base set never has to be in memory.

## 100M vectors on a 16 GB laptop (full size)

BIGANN first 100M, streamed from the server. nlist=16384, M=64 (64-byte codes).

| nprobe | Recall@10 | QPS (10 threads) | Latency p50 / p99 |
|---|---|---|---|
| 16 | 0.757 | 3,591 | 1.5 / 3.9 ms |
| 32 | 0.808 | 1,771 | 2.9 / 7.2 ms |
| 64 | 0.832 | 970 | 5.6 / 12.8 ms |

The index takes 6.3 GiB (68 B/vector), peak RSS was 6.6 GiB, and the build took 11 minutes, limited by the download.
The 10M run (nlist=4096) reached 0.834 recall at 4,381 QPS (nprobe=32), with 0.89 GiB and an 83 s build.

## At 10,000 vectors (default run size)

| Dataset | Code | Re-rank | nprobe | Recall@10 | QPS |
|---|---|---|---|---|---|
| SIFT | M=64, 8-bit | no | 16 | 0.905 | 82,879 |
| SIFT | M=16, 8-bit | 10·k | 8 | 0.932 | 232,494 |
| SIFT | M=16, 4-bit fast-scan | 10·k | 8 | 0.906 | 343,584 |
| GloVe | M=100, 8-bit | no | 32 | 0.929 | 31,266 |

At this size uncompressed IVF and HNSW are faster, because everything fits in cache. IVF-PQ's point is memory.

## Float vectors on SSD (`raw=disk`)

With `keep_raw=1,raw=disk`, the float vectors go to a file instead of RAM. Re-ranking reads the
candidates' 4 KB sectors in **one parallel batch**, so a query costs a single SSD round trip.
Results are at n=10,000, SIFT, nprobe=32, with the file cache bypassed.

| Re-rank | Recall@10 | Reads | p50, parallel | p50, one at a time |
|---|---|---|---|---|
| none | 0.696 | 0 | 0.03 ms | 0.03 ms |
| 2·k | 0.900 | 20 | 0.50 ms | 1.2 ms |
| 5·k | 0.991 | 50 | 0.67 ms | 2.9 ms |
| 10·k | 0.999 | 100 | 1.04 ms | 11.6 ms |

That is about half the latency of the SSD graph (DiskANN) at the same recall. Throughput is bounded by
the SSD: about 250,000 reads/s divided by the reads per query.

## Parameters

| Parameter | Guidance |
|---|---|
| `M`, `nbits` | Without re-ranking, recall is bounded by code size (0.84 at 100M with 64 B). Use 4-bit fast-scan with re-ranking for speed |
| `nlist` | About √n to 2√n. Coarse assignment is a GEMM, so 16384 lists stay affordable even at 100M |
| `keep_raw`, `rerank` | Re-ranking 5–10·k candidates recovers 0.93–0.999 recall. With `raw=disk` the vectors stay on SSD |
| `precompute_mb` | Caps the precomputed list tables. Beyond it, tables are built per list at search time (about 1.5x slower search) |

Details are in [Phase 4](../phase4.md) and [Phase 5](../phase5.md). The data is in `results/phase4-bigann.csv` (full size) and `results/n10000-qall/phase4-*.csv`.
