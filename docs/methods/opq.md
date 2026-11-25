# OPQ (optimized product quantization)

`--index=quant --build=q=opq,M=32`. PQ after a learned orthogonal rotation. Training alternates
between fitting PQ on the rotated sample and solving an orthogonal Procrustes problem (SVD via
Accelerate LAPACK) for the rotation that best maps the data onto its reconstruction. This spreads
variance evenly across the sub-vectors.

Results are at n=10,000, k=10.

| Dataset | Code | Recall@10, PQ | Recall@10, OPQ | OPQ train time |
|---|---|---|---|---|
| SIFT | 16 B | 0.697 | 0.703 | 2.2 s |
| SIFT | 32 B | 0.805 | 0.805 | 3.2 s |
| GloVe | 20 B | 0.553 | 0.564 | 2.4 s |
| DBpedia (1536-d) | 32 B | 0.486 | **0.607** | 80 s |
| DBpedia (1536-d) | 64 B | 0.647 | **0.713** | 87 s |

- **The gain is large only for high-dimensional embeddings** with correlated dimensions: +12 points at 32 bytes on
  DBpedia. On SIFT and GloVe it is within a point.
- **Training cost grows with d³** (the SVDs and rotations). At 1536 dimensions it is the slowest quantizer to train.
- **Search costs one d × d rotation per query,** which is negligible.

Details are in [Phase 4](../phase4.md). The data is in `results/n10000-qall/phase4-codes.csv`.
