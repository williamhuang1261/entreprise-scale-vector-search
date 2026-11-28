# Filtered search

`--search=filter_mode=in|post` on `hnsw` and `vamana`. Filters also work on `flat` (exact) and `ivf`.
Each vector has an integer attribute, and a query keeps only vectors with `lo ≤ attribute ≤ hi`.
Three strategies:

- **Pre-filter**: exact search over the matching vectors. It costs one distance per match, and its
  recall is always 1.
- **Post-filter** (`filter_mode=post`): a normal graph search with ef large enough to keep k
  matches, then non-matches are dropped.
- **In-filter** (`filter_mode=in`, the default): the traversal walks through every node, but only
  matches enter the result. The search stops when neither the matches nor the overall frontier can
  improve. `max_visits` caps the work.

Results are on HNSW (M=16, ef=64) at n=10,000, with k=10, latency on 1 thread. In the `far` mode, each
query asks for a random k-means region, usually far from itself.

| SIFT | Selectivity | Pre-filter p50 | In-filter recall / p50 | Post-filter recall / p50 |
|---|---|---|---|---|
| random | 50% | 0.084 ms | 0.993 / 0.044 ms | 0.990 / 0.023 ms |
| random | 1% | 0.032 ms | 0.993 / 0.94 ms | 0.982 / 0.33 ms |
| far | 10% | 0.033 ms | 0.988 / 0.43 ms | **0.260** / 0.047 ms |
| far | 1% | 0.032 ms | 0.995 / 0.93 ms | **0.350** / 0.33 ms |

IVF (nprobe=16 of 100) with random filters: 0.98 recall at 50%, 0.80 at 1% and 0.30 at 0.1% (SIFT).

## When to use which

| Situation | Use |
|---|---|
| Few matches (selectivity × n below a few thousand) | Pre-filter: exact and as fast as any index |
| Many matches, filter unrelated to the vectors | Post-filter: the cheapest, with recall close to in-filter |
| Many matches, filter that may disagree with similarity | In-filter: post-filter's recall collapses (0.26–0.50 on SIFT) and returns fewer than k results |
| IVF | Raise nprobe in proportion to 1 / selectivity, or recall falls with selectivity |

The `far` failure of post-filtering is invisible in benchmarks that assign attributes at random.
Test filters against data where attributes follow the embedding space.

Details are in [Phase 6](../phase6.md). The data is in `results/n10000-qall/phase6-filter.csv`.
