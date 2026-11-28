# BM25 and hybrid search

`vsearch hybrid`. BM25 is an inverted index with Okapi scoring (k1=1.2, b=0.75). The tokenizer
lowercases, splits on non-alphanumeric characters and drops stopwords, with no stemming. Each
retriever returns 100 candidates, which are then fused:

- **RRF**: score = Σ 1 / (60 + rank). It uses only ranks.
- **Weighted**: w · vector score + (1 − w) · BM25 score, each min-max normalized per query.

Results are on BEIR SciFact (5,183 abstracts, 300 queries with human relevance judgments), with
vectors from `bge-small-en-v1.5` (384-d).

| Method | nDCG@10 | Recall@100 | MRR@10 | ms/query |
|---|---|---|---|---|
| BM25 | 0.664 | 0.876 | 0.630 | 0.02 |
| Vector | 0.720 | 0.953 | 0.685 | 0.13 |
| RRF | 0.709 | 0.968 | 0.676 | 0.16 |
| Weighted, w=0.5 | 0.736 | 0.968 | 0.700 | 0.17 |
| **Weighted, w=0.7** | **0.741** | **0.972** | **0.708** | 0.17 |

BM25 over the collection builds in 80 ms (35,653 terms). Swapping exact vector search for HNSW
changes nDCG@10 by less than 0.001.

## Guidance

- Hybrid search raises recall at depth, because each retriever finds relevant documents the other
  misses. That matters most when a reranker or an LLM reads the candidates.
- RRF needs no tuning, but it treats a weak retriever as equal to a strong one. A weighted blend
  tuned on held-out queries did better here (w = 0.5–0.8 toward the vector side).
- The keyword side is cheap: about a sixth of the vector side's latency on this collection.

Details are in [Phase 6](../phase6.md). The data is in `results/n10000-qall/phase6-hybrid.csv`.
