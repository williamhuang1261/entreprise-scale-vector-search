# IVF-Flat (inverted file)

`--index=ivf`. k-means splits the base set into `nlist` clusters, and each query scans only the `nprobe`
clusters with the nearest centroids. Vectors are stored contiguously by list. The coarse quantizer
is a flat index over the centroids.

Machine: Apple M4 (4P + 6E), 16 GB. k=10, 1000 queries. Batch uses 10 threads. Latency is 1 thread.

## Results at recall@10 ≥ 0.95

| Dataset | Config | Recall | Batch QPS | vs exact GEMM | Latency p50 | vs exact |
|---|---|---|---|---|---|---|
| SIFT1M | nlist=256, nprobe=16, grouped | 0.983 | 39,880 | 9.3x | | |
| SIFT1M | nlist=4096, nprobe=64, query | 0.971 | 11,360 | 2.6x | 0.22 ms | 37x |
| GloVe-100 | nlist=1024, nprobe=128, grouped | 0.964 | 11,051 | 2.6x | 1.11 ms | 6.7x |
| DBpedia 1536-d | nlist=316, nprobe=64, grouped | 0.976 | 11,135 | 3.0x | 2.04 ms | 4.5x |

## Parameters

| Parameter | Effect |
|---|---|
| `strategy=grouped` | Queries probing the same list share one GEMM. 6x–13x over `query` with large lists, only 1.4x with nlist=16384. Use it for batches |
| `nlist` | Grouped batch is best at 256–1024 (≈√N). Latency is best at 4096 (≈4√N). At 16384 the coarse step dominates and the build takes 65 s |
| `nprobe` | The recall knob. SIFT needs 32 of 1024 lists for 0.975, GloVe needs 128 for 0.964 |
| `train_size` | Default 64 per list is enough. 2 per list gives the same recall but 2.2x the work per query from list imbalance |
| `storage=fp16` | Halves memory (512 to 256 MiB on SIFT) with the same recall. No speedup for grouped, which is compute-bound |

## Cost

- **Build:** 0.3 s (nlist=256) to 5.5 s (4096) on SIFT1M. Training dominates beyond that.
- **Memory:** about 1.0x the vectors, plus 8 bytes per vector for ids, 4 for norms, and the centroids.
- **List imbalance** is 1.19 on SIFT, 1.26 on DBpedia and 1.44 on GloVe. p99/p50 latency stays at 1.3–2.2.
- **Inserts rebuild the list layout** in O(n) time.

## When to use it

Use IVF as the default approximate index from here on: it builds quickly, is predictable and batches well. It is
weakest on hard, skewed data like GloVe, where it needs a large `nprobe`. That is the case to
revisit with graph indexes in Phase 3.

Details are in [Phase 2](../phase2.md). The data is in `results/phase2-ivf_*.csv`.
