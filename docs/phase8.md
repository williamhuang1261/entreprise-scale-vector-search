# Phase 8: Spending search effort where it is needed

Every index so far uses one setting for all queries: one beam width for a graph, one number of
lists or shards to probe. But queries are not equally hard. This phase measures how unequal they
are, and asks whether a search can tell from its own early progress how much more work a query
needs. It looks at two places where that decision is made:

- **How long to search a graph (HNSW).** A cheap first stage with a narrow beam produces features
  that predict how wide the beam must become.
- **How many partitions to probe (shards or IVF lists).** A small neural network predicts where a
  query's neighbors live, and probing stops once enough of them are predicted to be covered.

Findings:

- **Difficulty is very uneven.** On SIFT, 56% of queries find all 10 neighbors with a beam of 16,
  and 92% with 64. An oracle that gives each query exactly the beam it needs reaches the same recall
  as the widest fixed beam with **76–82% fewer distance computations** (4–5x).
- **Predicting it is much harder.** Features of the first stage explain only 15–49% of the variance
  in the beam each query needs. A model trained on them saves **up to 13–18% of the work at equal
  recall** (GloVe: 16–18% across the range, with a 25–29% lower median latency), a fraction of the
  oracle's headroom.
- **The common "stop when results stop improving" rule does not pay off.** It saves at most 11%
  of the work, and its bookkeeping makes queries 2–3x slower on 100–128-dimensional data.
- **For routing, a calibrated stopping rule beats a better ranking.** At a fixed number of probes,
  the learned router ranks partitions no better than nearest centroids. Its value is knowing when to
  stop: probing until the predicted coverage reaches a threshold needs **4–22% fewer partitions**
  than the best centroid rule at the same recall. A variable fan-out of any kind beats a fixed one
  by 8–77%.

Machine: Apple M4 (4P + 6E), 16 GB. Runs use the default cap of 10,000 base vectors, k=10, HNSW
with M=16. For the effort experiments, the first half of each dataset's queries trains the model
and the second half is measured (1,000 + 1,000 for SIFT and GloVe, 500 + 500 for DBpedia). The
per-method reports are [adaptive-effort.md](methods/adaptive-effort.md) and
[learned-routing.md](methods/learned-routing.md).

## What was built

| Component | Notes |
|---|---|
| Resumable beam search (`graph_common.hpp`) | A best-first search that keeps every node it evaluated. Widening the beam from ef to ef′ resumes the search: nodes outside the old beam re-enter without being recomputed. Optional early stop after `patience` expansions with no change in the top k |
| `HnswIndex::search_adaptive` (`adaptive.hpp`) | Stage 1 at `ef0`, then a policy picks how far to widen. *One-shot*: decide once from the stage-1 features. *Progressive*: re-decide at each checkpoint. A trace mode records the top k and the cost at each width, for training |
| Query features | Distance to the nearest result, spread of the top k and of the beam, local intrinsic dimensionality (maximum-likelihood estimate over the beam), work so far, share of late improvements, entry-point distance; and, for progressive stopping, the current width and how much the top k changed since the last checkpoint |
| `EffortModel` | Ridge least squares predicting log2 of the beam width a query needs. A *margin* added to the prediction trades work for recall |
| `patience=P` search parameter (HNSW) | Early termination when the top k has not changed for P expansions |
| Routing experiment (`vsearch routing`) | k-means partitions, then four routers: nearest centroids (fixed count), centroids within (1+τ) of the nearest, a routing table with 16 centroids per partition, and a two-layer network (256 hidden units, softmax over partitions). The network is trained on the base vectors as pseudo-queries, with no query log, and stops early on a 10% validation split |
| CLI | `vsearch adaptive` (experiments `effort`, `difficulty`) and `vsearch routing` |

## How unequal queries are

![Difficulty](figures/phase8-difficulty.png)

The y-axis is the share of held-out queries whose search finds all 10 true neighbors at each beam width.

| Dataset | All 10 found at ef=16 | at ef=64 | at ef=1024 | Never found with any width |
|---|---|---|---|---|
| SIFT | 56% | 92% | 94% | 6.4% |
| DBpedia | 38% | 84% | 97% | 3.2% |
| GloVe | 19% | 52% | 95% | 5.0% |

A fixed ef must be set for the hard tail, so most queries search far longer than they need to.
Some queries never find all 10 neighbors. In a 10,000-node graph a few nodes are hard to reach (see
[Phase 3](phase3.md)), and widening the beam does not help those queries. The training labels
account for that: a query that never reaches the target is labeled with the smallest width that
reaches its best recall, so the model does not learn to waste effort on it.

**What predicts difficulty.** Correlations with log2 of the beam width needed, on held-out queries:

| Feature after stage 1 | SIFT | GloVe | DBpedia |
|---|---|---|---|
| distance to the nearest result (log) | 0.34 | 0.59 | 0.28 |
| local intrinsic dimensionality | 0.33 | 0.57 | 0.41 |
| beam spread (log ratio, last / k-th) | −0.26 | −0.50 | −0.34 |
| work so far (log) | 0.25 | 0.50 | 0.24 |
| **model R² (all features)** | **0.15** | **0.49** | **0.22** |

Queries that sit far from the data, in regions of high local dimensionality, are the hard ones. The
signal is real but weak: two queries that look alike after 16 steps can need beams of 16 and 512.

## Adaptive search effort on HNSW

![Effort](figures/phase8-effort.png)

Each method is compared with fixed ef at the same recall. The fixed-ef cost at that recall is
interpolated between the measured beam widths.

| Dataset, recall | Fixed ef: distances / p50 | Learned ef: distances / p50 | Saved |
|---|---|---|---|
| SIFT, 0.992 | 824 / 0.028 ms | 718 / 0.025 ms | 13% work, 11% latency |
| GloVe, 0.972 | 2,308 / 0.064 ms | 1,915 / 0.047 ms | 17% work, 27% latency |
| GloVe, 0.985 | 2,988 / 0.087 ms | 2,459 / 0.062 ms | 18% work, 29% latency |
| DBpedia, 0.985 | 1,235 / 0.44 ms | 1,072 / 0.38 ms | 13% work, 14% latency |
| DBpedia, 0.995 | 2,156 / 0.80 ms | 1,794 / 0.66 ms | 17% work, 17% latency |

At recall 0.97 and above, compared with fixed ef at the same recall:

| Method | SIFT | GloVe | DBpedia |
|---|---|---|---|
| Learned ef (one-shot), work saved | 3–13% | 16–18% | 9–17% (one point −7%) |
| Learned stop (progressive), work saved | 8–15% (one point −3%) | 10–23% | 8–16% |
| Patience, work saved | −9 to 8% | 10–11% | 5–10% |
| Patience, latency | 2.3–2.6x **slower** | 1.9–2.3x **slower** | about equal |
| **Oracle**, work saved at its highest recall | **82%** | **76%** | **80%** |

What the numbers show:

- **A cheap first stage plus a linear model recovers a real but modest share of the headroom.**
  The model is trained per dataset on 500–1,000 queries in milliseconds, and the gains hold on
  held-out queries. Latency gains exceed work gains on GloVe because easy queries finish much
  earlier, and those make up the median.
- **Re-deciding at checkpoints saves a little more work but not more time.** Computing features at
  every checkpoint costs about as much as it saves on cheap distances. It only pays where a distance
  is expensive (DBpedia, 1536 dimensions).
- **Patience-based stopping is weak.** The top 10 often stops changing for a while and then improves
  again, so a short patience stops too early and a long one saves little. Its bookkeeping with a beam
  of 1,024 then dominates on cheap distances.
- **The oracle shows where the remaining gain is.** Most of it is in deciding that an easy query is
  done, which a model can only do confidently with better features. Candidates for future work are
  features from the graph's structure around the query, or a classifier trained on "is the top k
  final?" at each checkpoint.

## Learned routing to partitions

![Routing](figures/phase8-routing.png)

The data is split into 8 or 32 k-means partitions: 8 as shards, 32 as IVF-style lists. A query
probes some of them, and recall assumes an exact search inside each probed partition, so it
measures routing alone.

The table gives the mean number of partitions probed to reach each recall:

| Dataset | Partitions | Recall | Best centroid rule | Learned, until predicted coverage ≥ t | Saved |
|---|---|---|---|---|---|
| SIFT | 8 | 0.95 | 1.46 | 1.36 | 7% |
| SIFT | 8 | 0.99 | 2.08 | 1.85 | 11% |
| SIFT | 32 | 0.95 | 4.42 | 3.78 | 14% |
| SIFT | 32 | 0.99 | 6.88 | 5.60 | 19% |
| GloVe | 8 | 0.95 | 4.38 | 4.05 | 8% |
| GloVe | 32 | 0.95 | 13.21 | 10.76 | 19% |
| GloVe | 32 | 0.99 | 22.05 | 18.27 | 17% |
| DBpedia | 8 | 0.95 | 3.16 | 2.69 | 15% |
| DBpedia | 32 | 0.99 | 19.08 | 14.94 | 22% |

"Best centroid rule" is the better of a fixed number of nearest centroids and centroids within
(1+τ) of the nearest, interpolated at that recall.

What the numbers show:

- **The fan-out should vary per query.** Probing a fixed number of nearest centroids needs 8–77%
  more partitions than the (1+τ) rule at the same recall. A query that sits deep inside one
  partition needs only that one, while a query on a boundary needs several.
- **The learned router wins by being calibrated, not by ranking better.** At a fixed number of
  probes it is no better than centroid order (within ±3 recall points). Its advantage comes from its
  output being a probability: "probe until 95% of the neighbors are predicted to be covered" is a
  better stopping rule than any distance ratio. The gain grows with the number of partitions and the
  recall target: 7–15% at 8 partitions, up to 22% at 32.
- **It needs no query log and trains in 1–3 seconds.** Base vectors serve as training queries.
  Training must stop early: with 10,000 points the network overfits within a few dozen epochs. Run
  for 200 epochs, it became overconfident and lost up to 15 recall points at the same threshold.
- **A finer routing table does not help.** Describing each partition by 16 centroids instead of one
  was never better than the single centroid. The hard cases are queries near boundaries, and finer
  boundaries do not tell where a query's *neighbors* are.

This addresses the routing problems of [Phase 7](phase7.md): routing a query to only its nearest
shard lost too much recall (0.84 on SIFT, 0.59 on GloVe). A calibrated, variable fan-out reaches
0.95 recall with about 1.4 of 8 SIFT shards and 4 of 8 GloVe shards on average.

## Reproduce

```sh
scripts/phase8_experiments.sh all   # about 1 minute
.venv/bin/python scripts/phase8_figures.py
```

Results are written to `results/n10000-qall/phase8-*.csv`.
