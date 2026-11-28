# Phase 6: Real-world features

A production vector index must do more than answer clean nearest-neighbor queries. Data changes
all the time, queries come with metadata conditions ("only in-stock items"), users type exact
keywords that embeddings blur, and a crash must not lose acknowledged writes. This phase adds
each of these features and measures what they cost:

- **Updates without a recall cliff.** After 20 rounds that replace 10% of the index each, so
  the whole index is replaced twice, Vamana's recall is **unchanged, and slightly better than a
  fresh rebuild** (0.979 vs. 0.974 at ef=16). Without consolidation, recall also holds, but the
  search work climbs by 78% because queries keep walking through deleted nodes. Consolidation keeps
  the work flat for 2.5 ms per round.
- **Filtered search depends on where the matches are.** Post-filtering (search, then drop
  non-matches) is fast and accurate when the matching vectors are spread randomly. When they sit in
  a region far from the query, its recall falls to **0.26–0.50**. Filter-aware graph traversal
  stays at **0.97 or higher** in every case. At 10,000 vectors, exact search over the matches is
  the fastest choice below about 20% selectivity.
- **Hybrid keyword + vector search helps.** On BEIR SciFact, scored against human relevance
  judgments, BM25 reaches nDCG@10 = 0.664, vector search 0.720, and a weighted blend of the two
  **0.741**.
- **Durability costs depend on what "durable" means.** On macOS, a plain `fsync` takes about 20 µs,
  but it does not flush the drive's cache. `F_FULLFSYNC` survives a power loss, but at **4 ms per
  write** (251 writes/s). Committing 100 writes together restores 18,600 writes/s.

Machine: Apple M4 (4P + 6E), 16 GB, internal SSD. Runs use the default cap of 10,000 base vectors
and all of each dataset's queries, with k=10. Latency is one query at a time on one thread.
The per-method reports are [filtered-search.md](methods/filtered-search.md),
[updates.md](methods/updates.md), [hybrid-search.md](methods/hybrid-search.md) and
[wal.md](methods/wal.md).

## What was built

| Component | Notes |
|---|---|
| Filters (`index.hpp`) | An integer attribute per vector and a range `lo ≤ attribute ≤ hi`, either per query or shared by all queries. Supported by `flat` (exact), `ivf`, `hnsw` and `vamana` |
| Filtered graph search | `filter_mode=in` (default) traverses every node but only keeps matches, and stops when neither matches nor the general frontier can improve. `filter_mode=post` searches normally and drops non-matches. `max_visits` caps the work |
| Deletes | Tombstones in `flat`, `ivf`, `hnsw` and `vamana`. Deleted vectors still guide graph traversal but are never returned |
| Vamana inserts | `add()` on a built graph now inserts each new vector with the same search-and-prune step as the build, instead of rebuilding |
| Vamana consolidation | `consolidate()` (FreshDiskANN): every live node that pointed to a deleted node gets that node's live neighbors as candidates and is re-pruned. Deleted nodes are then cut out, and the entry points move to live nodes |
| BM25 (`text.hpp`) | Tokenizer (lowercase, alphanumeric, stopwords), inverted index, Okapi BM25 (k1=1.2, b=0.75) |
| Fusion | Reciprocal rank fusion (RRF, c=60) and weighted sum of min-max normalized scores |
| Relevance metrics | nDCG@10 with graded judgments, Recall@100, MRR@10 |
| Write-ahead log (`wal.hpp`) | Records `[magic][op][length][payload][CRC-32]` for inserts and deletes. Replay stops at the first torn or corrupt record. Sync modes `none`, `fsync`, `fullfsync`, and group commit |
| CLI | `vsearch filter`, `vsearch churn`, `vsearch hybrid`, `vsearch walbench` |
| Data | `scripts/prepare_beir.py` downloads BEIR SciFact (5,183 abstracts, 300 test queries with relevance judgments) and embeds it with `BAAI/bge-small-en-v1.5` (384-d) |

## Filtered search

![Filtered search](figures/phase6-filter.png)

Each vector gets a category, and each query asks for one category. Three ways of assigning them
test different situations:

- **random**: categories are independent of the vectors, the easy case for post-filtering.
- **near**: categories are k-means regions, and each query asks for its own region. The filter
  agrees with similarity.
- **far**: categories are k-means regions, and each query asks for a random region, usually far
  away. A real example is "running shoes, but only from this brand". The filter fights similarity.

Three strategies are compared, all on the same HNSW graph (M=16, ef=64):

- **Pre-filter**: exact search over only the matching vectors. Its cost is proportional to the
  number of matches, and its recall is always 1.
- **Post-filter**: a normal graph search with ef raised to about 1.5·k / selectivity, keeping
  only the matches.
- **In-filter**: graph traversal that walks through all nodes but collects only matches.

SIFT, selected rows:

| Selectivity | Mode | Pre-filter p50 | In-filter recall / p50 | Post-filter recall / p50 |
|---|---|---|---|---|
| 50% | random | 0.084 ms | 0.993 / 0.044 ms | 0.990 / **0.023 ms** |
| 10% | random | **0.034 ms** | 0.993 / 0.143 ms | 0.981 / 0.048 ms |
| 1% | random | **0.032 ms** | 0.993 / 0.94 ms | 0.982 / 0.33 ms |
| 50% | far | 0.088 ms | **0.972** / 0.031 ms | 0.500 / 0.024 ms |
| 10% | far | **0.033 ms** | **0.988** / 0.43 ms | 0.260 / 0.047 ms |
| 1% | far | **0.032 ms** | **0.995** / 0.93 ms | 0.350 / 0.33 ms |
| 0.1% | any | **0.023 ms** | 0.995 / 1.26 ms | 0.995 / 1.72 ms |

Pre-filter has recall 1 by construction.

What the numbers show:

- **Post-filtering silently fails when the filter disagrees with similarity.** In the `far` mode, the
  graph search finds the query's neighborhood, but almost none of it matches. Raising ef in
  proportion to 1/selectivity assumes the matches are spread evenly, and here they are not. Recall
  falls to 0.26–0.50 on SIFT and 0.50–0.79 on GloVe, and it often returns fewer than k results. The
  failure shows up only in this skewed case, so a benchmark with random filters would never catch it.
- **In-filter traversal is robust but pays for it.** It reaches 0.97–0.997 recall in every mode on
  both datasets. Its work, however, grows as matches thin out: from 1,100 distance computations at 50%
  to the whole dataset at 0.5%. Below about 1% selectivity the graph cannot help, because most
  neighbors of every node are non-matches.
- **At 10,000 vectors, brute force over the matches wins below about 20% selectivity.** Exact
  search over 2,000 vectors takes 0.04 ms, about what a graph search costs. What matters is the
  number of matches, not the fraction: at 10 million vectors, 1% selectivity still leaves 100,000
  matches, and a filter-aware graph would win. The adaptive strategy in `vsearch filter` therefore
  switches to brute force when `selectivity × n` is small.
- **IVF with a filter degrades smoothly but steadily.** With nprobe=16 of 100 lists, a 1% filter
  leaves only about 16 matches in the scanned lists, and recall falls to 0.80 on SIFT (0.48 on
  GloVe). IVF would need nprobe raised in proportion to 1/selectivity.
- **Very selective filters sometimes cannot fill k.** At 0.1%, a category holds about 10 vectors,
  so some queries have fewer than 10 matches. That is why the returned fraction is 0.87.

## Updates: deletes, inserts and consolidation

![Churn](figures/phase6-churn.png)

The experiment starts with an index of 5,000 SIFT vectors, chosen at random from the 10,000. Each
round deletes 10% of the live vectors and inserts the same number from the unused pool, so the
index size stays at 5,000. Recall is measured against the exact neighbors of the current live set
after each round, and compared with a graph rebuilt from scratch on the same live set.

| Index, ef=16 | Recall after 0 → 10 → 20 rounds | Distance computations per query | Rebuild recall at round 20 |
|---|---|---|---|
| Vamana, consolidated every round | 0.973 → 0.979 → 0.979 | 398 → 358 → **342** | 0.974 |
| Vamana, tombstones only | 0.972 → 0.983 → 0.984 | 400 → 397 → 450 | 0.973 |
| HNSW, tombstones only | 0.944 → 0.969 → 0.974 | 268 → 420 → **516** | 0.945 |

| Index, ef=64 | Recall at round 20 | Distance computations, round 0 → 20 | QPS, round 0 → 20 |
|---|---|---|---|
| Vamana, consolidated | 0.999 | 713 → 679 | 199K → 193K |
| Vamana, tombstones only | 1.000 | 714 → **1,267 (+78%)** | 193K → **116K (−40%)** |
| HNSW, tombstones only | 0.998 | 615 → **1,335 (+117%)** | 310K → **108K (−65%)** |

On GloVe (ef=32), consolidated Vamana goes from 0.855 to 0.875, while the rebuild stays at 0.858.
Without consolidation, its work rises from 578 to 880 distance computations (+52%).

What the numbers show:

- **No recall cliff.** No strategy loses recall over twice its size in churn. The danger with deletes
  is cost, not accuracy: tombstoned nodes stay in the graph, and each query walks through more of them.
  The unconsolidated graphs' recall even rises, because the search does more work.
- **Consolidation turns that slow decay into a fixed cost.** Repairing 500 deletions takes 2.5 ms,
  against 8 ms for inserting 500 vectors. Search work stays flat, and the graph remains fully
  connected (reachability 1.0 in every round).
- **The updated graph is as good as a rebuild, slightly better here.** Incremental insertion with
  the same RobustPrune step as the build gives a graph whose recall matches or beats a fresh build on
  the same data. Each round's update and consolidation take about 10 ms together, against 110 ms
  to rebuild the 5,000-vector graph.

So rebuilding is not needed for quality. What matters is consolidating often enough that tombstones
do not pile up, for example when they reach 10–20% of the index.

## Hybrid keyword + vector search

![Hybrid](figures/phase6-hybrid.png)

BEIR SciFact holds 5,183 scientific abstracts and 300 claims, each with human judgments of which
abstracts support or refute it. Vector search uses the small open model `bge-small-en-v1.5`
(384 dimensions). Each retriever returns 100 candidates before fusion.

| Method | nDCG@10 | Recall@100 | MRR@10 | ms/query |
|---|---|---|---|---|
| BM25 | 0.664 | 0.876 | 0.630 | 0.02 |
| Vector (exact) | 0.720 | 0.953 | 0.685 | 0.13 |
| RRF | 0.709 | 0.968 | 0.676 | 0.16 |
| Weighted, 0.5 vector | 0.736 | 0.968 | 0.700 | 0.17 |
| **Weighted, 0.7 vector** | **0.741** | **0.972** | **0.708** | 0.17 |
| Weighted, 0.7 vector, HNSW instead of exact | 0.741 | 0.968 | 0.707 | 0.10 |

What the numbers show:

- **Both retrievers find relevant documents the other misses.** Fusing them raises Recall@100 from
  0.953 to 0.972. In a RAG pipeline, that is fewer questions for which the answer never reaches the model.
- **Weighting matters.** RRF ignores scores and treats both rankings as equal, so the weaker
  BM25 ranking pulls it slightly below vector search alone on nDCG@10. A weighted blend that favors
  vectors (0.5–0.8) beats both retrievers. The best weight depends on the dataset and should be tuned
  on held-out queries.
- **The keyword side is almost free.** BM25 over 5,183 documents takes 0.02 ms per query, and
  building its index takes 80 ms. Running HNSW instead of exact vector search changes nDCG@10 by
  less than 0.001.

`scripts/demo_veggies.py` runs the README's example on a toy collection. For the query `veggies`,
BM25 finds only the document with that literal word. Vector search also ranks the `vegetables`
documents highly, and the hybrid ranking keeps the exact match first while adding the vegetable
documents after it.

## Durability: the write-ahead log

Every insert and delete is appended to a log before it is applied. After a crash, the last saved
index is loaded and the log is replayed on top of it. Each record carries a CRC-32. A crash in the
middle of a write leaves a torn record at the end, and replay stops there. The tests cut the log at
every 37th byte and flip a byte inside a record: replay always recovers exactly the intact prefix.

1,000 single-vector inserts (128-d, 548-byte records):

| Durability | Group | Inserts/s | p50 | p99 | Survives |
|---|---|---|---|---|---|
| `none` (write only) | – | 396,000 | 2 µs | 5 µs | process crash |
| `fsync` | 1 | 48,000 | 19 µs | 34 µs | process crash, OS crash |
| `fsync` | 100 | 345,000 | 2 µs | 13 µs | process crash, OS crash |
| `fullfsync` | 1 | **251** | **4.0 ms** | 6.0 ms | power loss |
| `fullfsync` | 10 | 2,300 | 17 µs | 4.7 ms | power loss |
| `fullfsync` | 100 | 18,600 | 11 µs | 2.0 ms | power loss |

What the numbers show:

- **On macOS, `fsync` is not a durability guarantee.** It hands the data to the drive but does not
  flush the drive's own cache. That is why it costs only 19 µs. A true flush (`F_FULLFSYNC`) costs
  4 ms, 200 times more.
- **Group commit is the fix.** Committing writes in groups of 100 makes `fullfsync` 74 times
  faster. The cost is latency for the write that triggers the flush (p99 2 ms), and acknowledgments
  must wait for the group's flush.

## Reproduce

```sh
.venv/bin/python scripts/prepare_beir.py --dataset scifact   # about 6 minutes, once
scripts/phase6_experiments.sh all                            # about 4 minutes
.venv/bin/python scripts/phase6_figures.py
```

Results are written to `results/n10000-qall/phase6-*.csv`.
