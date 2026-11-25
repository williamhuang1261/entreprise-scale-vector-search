# LSH (locality-sensitive hashing)

`--index=lsh`. It uses `tables` hash tables, each concatenating `bits` hash functions. The family
is SimHash for cosine (the sign of a random projection) or p-stable for L2 (`floor((a·x + b)/w)`).
Colliding vectors are re-ranked exactly. Query-directed multi-probe also visits the `probes`
nearest neighboring buckets in each table.

## Results, SIFT1M (p-stable)

| Build | Probes | Recall@10 | QPS (10 threads) | Latency (1 thread) | Distances per query | Memory |
|---|---|---|---|---|---|---|
| 8 × 16 bits | 0 | 0.330 | 16,582 | | 5,934 | 527 MiB |
| 32 × 16 bits | 2 | 0.912 | 2,399 | 0.94 ms | 46,073 | 642 MiB |
| 32 × 16 bits | 8 | 0.977 | 1,233 | 1.9 ms | 88,243 | 642 MiB |
| 16 × 12 bits | 32 | 0.993 | 443 | 5.3 ms | 257,509 | 553 MiB |

On the cosine datasets (SimHash) the best results were 0.82 recall on GloVe and 0.77 on DBpedia, with 32
tables and 12–14 probes.

## Observations

- **Random access dominates.** Candidates are scattered rows, so LSH is 5x slower than per-query IVF at
  the same recall and 3.5x slower than exact GEMM search, despite computing 11x fewer distances
  than brute force.
- **`prefetch=1`** (prefetch 16 rows ahead) gives **1.8x**. Sorting the candidates first was slower.
- **Multi-probe beats extra tables for memory.** 16 tables with 8 probes matches 32 tables with
  2 probes using 77 MiB less.
- **Build is fast,** 0.15–0.5 s, because all vectors are hashed with one GEMM per chunk.

## When to use it

It is not competitive on this hardware for dense embeddings at high recall. It remains useful when
a theoretical guarantee matters, for streaming inserts (hashing needs no training), or for set
similarity (MinHash). Those were not tested here.

Details are in [Phase 2](../phase2.md#lsh-random-access-is-the-bottleneck). The data is in `results/phase2-lsh.csv`.
