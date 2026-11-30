# Learned routing to partitions

`vsearch routing`. The data is split into k-means partitions (shards or IVF lists). For each query
a router decides which partitions to probe:

| Router | Probes |
|---|---|
| Nearest centroids | a fixed number p |
| Distance ratio | every partition whose centroid is within (1+τ) of the nearest |
| Routing table | the same rule, with 16 centroids per partition |
| Learned | a two-layer network (256 hidden units) predicting the share of the query's 10 neighbors in each partition; probe in order until the predicted share covered reaches t |

The network is trained on the base vectors as pseudo-queries (soft labels from their exact
neighbors), with early stopping on a 10% validation split. That takes 1–3 seconds and 3–22 epochs
at n=10,000.

Results are the mean partitions probed at equal recall, assuming exact search inside each partition.

| Dataset | Partitions | Recall 0.95: best centroid rule → learned | Recall 0.99: best centroid rule → learned |
|---|---|---|---|
| SIFT | 8 | 1.46 → 1.36 (−7%) | 2.08 → 1.85 (−11%) |
| SIFT | 32 | 4.42 → 3.78 (−14%) | 6.88 → 5.60 (−19%) |
| GloVe | 8 | 4.38 → 4.05 (−8%) | 5.92 → 5.66 (−4%) |
| GloVe | 32 | 13.21 → 10.76 (−19%) | 22.05 → 18.27 (−17%) |
| DBpedia | 8 | 3.16 → 2.69 (−15%) | 5.14 → 4.66 (−9%) |
| DBpedia | 32 | 8.17 → 7.42 (−9%) | 19.08 → 14.94 (−22%) |

## Guidance

- Never probe a fixed number of partitions: a distance-ratio rule needs 8–77% fewer probes at the
  same recall.
- A learned router helps through calibration: its probabilities give a stopping rule ("until 95%
  covered") that adapts to each query. Its ranking alone is no better than centroid order.
- Train with early stopping. An overtrained router is overconfident and silently loses recall at the
  same threshold.
- Extra centroids per partition do not improve routing.

Details are in [Phase 8](../phase8.md). The data is in `results/n10000-qall/phase8-routing.csv`.
