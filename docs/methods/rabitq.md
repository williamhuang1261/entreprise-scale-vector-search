# RaBitQ

`--index=quant --build=q=rabitq`. The data is centered and randomly rotated, then each dimension is
stored as one bit, plus two floats per vector: the norm, and the alignment between the bits and the
vector. Together they give an **unbiased** estimate of the inner product, so the distance estimate
has no systematic error (Gao & Long, 2024). Scoring uses one 256-entry lookup per 8 dimensions, like
8-bit PQ.

Results are at n=10,000, k=10.

| Dataset | Bytes/vector | Recall@10 | Re-rank 10·k | QPS | Compare at similar bytes |
|---|---|---|---|---|---|
| SIFT (128-d) | 24 | 0.466 | 0.964 | 112,989 | PQ M=16 (16 B): 0.697 |
| GloVe (100-d) | 21 | 0.377 | 0.845 | 132,572 | PQ M=20 (20 B): 0.553 |
| DBpedia (1536-d) | 200 | **0.813** | 1.000 | 7,359 | PQ M=192 (192 B): 0.809 |

- **It gets better with dimension,** because the estimation error shrinks as 1/√d. At 1536 dimensions it matches PQ of
  the same size with no codebook training (2.3 s for the rotation, against 5.6 s for PQ).
- **The unit test confirms the estimator is unbiased:** the mean signed error is within 2% of the mean distance.
- **This is the flat version, with one global center.** RaBitQ is designed to work on residuals inside IVF lists,
  which is a lead for later.

Details are in [Phase 4](../phase4.md). The data is in `results/n10000-qall/phase4-codes.csv`.
