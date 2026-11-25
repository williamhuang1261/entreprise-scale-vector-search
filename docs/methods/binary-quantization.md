# Binary quantization (1 bit per dimension)

`--index=quant --build=q=bin`. Each dimension becomes the sign of (x − mean), and distance is the
Hamming distance (64-bit popcounts). It is the cheapest code to compute and compare.

Results are at n=10,000, k=10.

| Dataset | Bytes/vector | Compression | Recall@10 | Re-rank 2·k / 10·k / 50·k | QPS |
|---|---|---|---|---|---|
| SIFT (128-d) | 16 | 32x | 0.252 | 0.362 / 0.684 / 0.939 | 273,408 |
| GloVe (100-d) | 13 | 31x | 0.191 | — / 0.531 / — | 192,562 |
| DBpedia (1536-d) | 192 | 32x | 0.686 | — / **0.995** / — | 40,848 |

- **It only works in high dimensions.** On 1536-dimension embeddings, binary codes plus re-ranking 100
  candidates reach 0.995 recall. On SIFT and GloVe, one bit per dimension is too little.
- **Use it as a first-stage filter,** with re-ranking from SQ 8-bit or float vectors, for large embedding models.
  RaBitQ costs about the same and estimates distances rather than just ranking them.

Details are in [Phase 4](../phase4.md). The data is in `results/n10000-qall/phase4-codes.csv`.
