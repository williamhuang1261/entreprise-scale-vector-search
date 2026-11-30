# Adaptive search effort (per-query beam width)

`HnswIndex::search_adaptive`, `vsearch adaptive`, and the search parameter `patience=P`. A query
first searches with a narrow beam (ef0 = 16). Features of that stage predict how wide the beam must
become, and a resumable beam search widens it without recomputing anything.

- **Learned ef (one-shot):** decide once, after stage 1.
- **Learned stop (progressive):** re-decide at checkpoints 16, 24, 32, … 1024.
- **Patience:** stop when the top 10 has not changed for P expansions.

The model is ridge least squares on log2 of the beam width needed, trained on half of the queries.

Results are at n=10,000 on HNSW (M=16), measured on held-out queries and compared with fixed ef at
equal recall.

| Dataset | Learned ef: work saved | Learned ef: p50 latency saved | Oracle: work saved | Model R² |
|---|---|---|---|---|
| SIFT | 11–13% at 0.990–0.992 | 5–11% | 82% | 0.15 |
| GloVe | 15–18% at 0.95–0.995 | 23–29% | 76% | 0.49 |
| DBpedia (1536-d) | 13–17% at 0.985–0.995 | 14–17% | 80% | 0.22 |

Patience saves 1–11% of the work and is 2–3x slower on 100–128-d data. Progressive stopping saves
slightly more work than one-shot (up to 23% on GloVe) but less time.

## Guidance

- Worth it when the hard tail forces a large fixed ef: GloVe-like data, or a high recall target.
  On easy data at modest recall, the first stage's overhead cancels the gain.
- Tune the margin on held-out queries like any other recall knob. It moves the whole recall/cost
  curve.
- Label queries that can never reach the target with the width at which they stop improving.
  Otherwise the model learns to search hardest exactly where searching cannot help.
- The oracle's 4–5x shows that better difficulty features would be very valuable. Early-stage
  distances alone explain under half of the variance.

Details are in [Phase 8](../phase8.md). The data is in `results/n10000-qall/phase8-{effort,difficulty}.csv`.
