# k-means (IVF training)

`include/vs/kmeans.hpp`. Squared-L2 k-means with Lloyd or mini-batch updates. Initialization is
random or k-means++. Empty clusters are repaired by splitting the largest one. Each Lloyd iteration's
assignment step is a GEMM flat search against the centroids, so an iteration costs about one
batched exact search.

Results are on SIFT1M with 1024 clusters, measured through the IVF index it trains.

| Training | Time | Imbalance | Distances per query (nprobe=8) | Recall@10 at nprobe 8 / 32 |
|---|---|---|---|---|
| 2,048 points | 0.03 s | 2.71 | 20,664 | 0.838 / 0.979 |
| 65,536 points (default) | 0.5 s | 1.19 | 10,128 | 0.816 / 0.975 |
| 1M points | 6.6 s | 1.08 | 9,542 | 0.827 / 0.979 |
| k-means++ init | 0.9 s | 1.23 | 10,430 | 0.819 / 0.975 |
| Mini-batch, 1000 × 8192 | 4.2 s | 1.17 | 9,992 | 0.830 / 0.979 |
| 1 Lloyd iteration | 0.1 s | 1.42 | 11,299 | 0.802 / 0.969 |

- **Clustering quality barely moves recall at a fixed nprobe.** It moves the balance of the lists,
  and through it the work and tail latency per query.
- **Random-init Lloyd with about 64 points per cluster and 20 iterations is the best trade-off.**
  k-means++ and mini-batch gave no gain here.
- **Speed:** 1M points × 1024 clusters × 20 iterations takes 6.6 s. 16384 clusters take about 60 s.

Details are in [Phase 2](../phase2.md#k-means-training-what-matters). The data is in `results/phase2-kmeans.csv`.
