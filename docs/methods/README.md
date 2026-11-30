# Method performance reports

Each report gives one method's measured performance on this machine: Apple M4, 16 GB.
Phases 0–3 and the Phase 4 BIGANN runs are full size. Later results use the default cap of 10,000
base vectors per run, and each report says which.
It covers recall, throughput, latency, memory and build time, and when to use the method.

| Method | Index | Headline result | Report |
|---|---|---|---|
| Brute force | `flat` | Exact, 4,308 QPS batch, 7.9 ms (1 thread) | [flat.md](flat.md) |
| Inverted file | `ivf` | 39,880 QPS batch, 0.22 ms (1 thread) | [ivf.md](ivf.md) |
| k-means | (IVF training) | 1M × 1024 clusters in 6.6 s | [kmeans.md](kmeans.md) |
| k-d tree | `kdtree` | 316 QPS at 0.998, slower than brute force | [kdtree.md](kdtree.md) |
| LSH | `lsh` | 1,233 QPS at 0.977, 1.9 ms | [lsh.md](lsh.md) |
| HNSW | `hnsw` | 72,558 QPS batch, 0.055 ms (1 thread) | [hnsw.md](hnsw.md) |
| Vamana (DiskANN) | `vamana` | 72,235 QPS batch, 0.051 ms (R=64, α=1.2) | [vamana.md](vamana.md) |
| SQ 8-bit / 4-bit | `quant q=sq8\|sq4` | 0.992 recall from codes at 4x (SIFT, 10K) | [scalar-quantization.md](scalar-quantization.md) |
| Binary | `quant q=bin` | 0.995 with re-ranking at 32x (DBpedia 1536-d, 10K) | [binary-quantization.md](binary-quantization.md) |
| PQ / 4-bit fast-scan | `quant q=pq` | 0.999 with re-ranking at 32x; fast-scan 3x faster (SIFT, 10K) | [pq.md](pq.md) |
| OPQ | `quant q=opq` | +12 recall points over PQ at 32 B (DBpedia, 10K) | [opq.md](opq.md) |
| RaBitQ | `quant q=rabitq` | Matches 192-byte PQ at 1536-d, no codebook training (10K) | [rabitq.md](rabitq.md) |
| IVF-PQ | `ivfpq` | **100M vectors, 6.3 GiB, 0.808 recall at 1,771 QPS**; vectors on SSD: 0.991 recall in one round trip, 0.67 ms (10K) | [ivfpq.md](ivfpq.md) |
| DiskANN-style SSD graph | `diskann` | 0.990 recall at 1.5 ms from SSD, 12x less RAM than in memory (SIFT, 10K) | [diskann.md](diskann.md) |
| Filtered search | `filter_mode=in\|post` | In-filter traversal keeps 0.97+ recall where post-filtering falls to 0.26 (SIFT, 10K) | [filtered-search.md](filtered-search.md) |
| Updates and consolidation | `add`, `remove`, `consolidate` | No recall loss after replacing the index twice; consolidation keeps search cost flat (SIFT, 5K live) | [updates.md](updates.md) |
| BM25 and hybrid search | `vsearch hybrid` | nDCG@10 0.664 (BM25), 0.720 (vector), 0.741 (hybrid) on BEIR SciFact | [hybrid-search.md](hybrid-search.md) |
| Write-ahead log | `wal.hpp` | 251 power-safe writes/s, 18,600 with group commit of 100 | [wal.md](wal.md) |
| Sharding and scatter-gather | `vsearch cluster` | Fetching 4 of 10 from each of 8 shards keeps 0.995 recall, as a binomial model predicts; random sharding of a small graph costs 4.3x the work | [sharding.md](sharding.md) |
| Replication and hedging | `Coordinator` | 2.9x throughput with 4 replicas; hedging cuts p99 from 13 ms to 0.68 ms for 1% extra requests | [replication.md](replication.md) |
| Adaptive search effort | `search_adaptive`, `patience` | 13–18% less work at equal recall from a learned per-query beam; an oracle shows 4–5x headroom | [adaptive-effort.md](adaptive-effort.md) |
| Learned routing | `vsearch routing` | Calibrated stopping probes 4–22% fewer partitions than the best centroid rule | [learned-routing.md](learned-routing.md) |
