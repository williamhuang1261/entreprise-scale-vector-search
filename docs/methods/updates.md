# Updates: inserts, deletes and consolidation

`index.add(...)`, `index.remove(labels)` and `index.consolidate()`. Deletes are tombstones in
`flat`, `ivf`, `hnsw` and `vamana`: deleted vectors are never returned, but they still guide graph
traversal. On a built Vamana graph, `add` inserts each new vector with the build's own
search-and-RobustPrune step. `consolidate` (FreshDiskANN) re-prunes every live node that pointed to a
deleted node, using that node's live neighbors as candidates. It then cuts the deleted nodes out and
moves the entry points to live nodes.

The experiment starts with 5,000 SIFT vectors and runs 20 rounds, each deleting 10% of the live
vectors and inserting as many new ones, so the index is replaced twice over. Recall is against the
exact neighbors of the live set after each round.

| Index | Recall@10, round 0 → 20 (ef=16) | Rebuild at round 20 | Distances/query, round 0 → 20 (ef=64) | QPS, round 0 → 20 (ef=64) |
|---|---|---|---|---|
| Vamana, consolidate every round | 0.973 → 0.979 | 0.974 | 713 → 679 | 199K → 193K |
| Vamana, tombstones only | 0.972 → 0.984 | 0.973 | 714 → 1,267 | 193K → 116K |
| HNSW, tombstones only | 0.944 → 0.974 | 0.945 | 615 → 1,335 | 310K → 108K |

Per round of 500 deletions and 500 insertions: about 8 ms to insert, 2.5 ms to consolidate, against
110 ms for a full rebuild of the 5,000 vectors. Every node stays reachable after consolidation.

## Guidance

- Recall does not fall off a cliff with churn. Search cost does: tombstones stay in the graph, and
  every query walks through them (+78% work for Vamana and +117% for HNSW after 2x churn).
- Consolidate when tombstones reach about 10–20% of the index. It is cheap, and it restores the
  cost of a fresh graph.
- Incremental Vamana insertion gives a graph as accurate as a rebuild, so periodic rebuilds are not
  needed for quality.

Details are in [Phase 6](../phase6.md). The data is in `results/n10000-qall/phase6-churn.csv`.
