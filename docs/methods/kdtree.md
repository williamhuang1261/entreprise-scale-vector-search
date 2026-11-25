# k-d tree

`--index=kdtree`. The tree splits at the median of the widest dimension, with 16 vectors per leaf
by default. Search visits leaves best-first by a valid lower bound, so it is exact unless
`max_leaves` caps the leaves visited. It supports L2 and cosine.

## Exact search vs dimension

These results use 100K vectors on one thread, against NEON brute force.

| Dimensions | Gaussian: compared / speedup | Clustered: compared / speedup |
|---|---|---|
| 2 | 0.05% / 306x | 0.05% / 309x |
| 8 | 10% / 2.8x | 1.4% / 21x |
| 16 | 97% / 0.30x | 4% / 6.5x |
| 32 | 100% / 0.32x | 16% / 1.8x |
| 128 (SIFT: 99% / 0.41x) | 100% / 0.36x | 89% / 0.39x |

## Approximate search with `max_leaves`, SIFT1M

| max_leaves | Recall@10 | QPS (10 threads) | Latency (1 thread) |
|---|---|---|---|
| 512 | 0.41 | 16,484 | 0.21 ms |
| 8,192 | 0.90 | 1,132 | 3.1 ms |
| 32,768 | 0.998 | 316 | 11.0 ms |

On GloVe-100 it never passes 0.51 recall. The build takes about 1 s for 1M vectors, and memory is
the vectors plus 8 bytes per vector.

## When to use it

Use it only below about 10 dimensions, or for data with low intrinsic dimension. On real embeddings it is slower
than brute force. It is kept as the reference demonstration of the curse of dimensionality.

Details are in [Phase 2](../phase2.md#the-k-d-tree-and-the-curse-of-dimensionality). The data is in `results/phase2-kd_*.csv`.
