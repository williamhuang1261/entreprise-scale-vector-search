# Method performance reports

Each report gives one method's measured performance on this machine: Apple M4, 16 GB.
It covers recall, throughput, latency, memory and build time, and when to use the method.

| Method | Index | Best at recall ≥ 0.95, SIFT1M | Report |
|---|---|---|---|
| Brute force | `flat` | Exact, 4,308 QPS batch, 7.9 ms (1 thread) | [flat.md](flat.md) |
| Inverted file | `ivf` | 39,880 QPS batch, 0.22 ms (1 thread) | [ivf.md](ivf.md) |
| k-means | (IVF training) | 1M × 1024 clusters in 6.6 s | [kmeans.md](kmeans.md) |
| k-d tree | `kdtree` | 316 QPS at 0.998, slower than brute force | [kdtree.md](kdtree.md) |
| LSH | `lsh` | 1,233 QPS at 0.977, 1.9 ms | [lsh.md](lsh.md) |
| HNSW | `hnsw` | 72,558 QPS batch, 0.055 ms (1 thread) | [hnsw.md](hnsw.md) |
| Vamana (DiskANN) | `vamana` | 72,235 QPS batch, 0.051 ms (R=64, α=1.2) | [vamana.md](vamana.md) |
