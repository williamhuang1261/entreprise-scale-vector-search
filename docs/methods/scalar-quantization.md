# Scalar quantization (SQ 8-bit / 4-bit)

`--index=quant --build=q=sq8` or `q=sq4`. Each dimension is mapped to 256 (or 16) evenly spaced
levels between its minimum and maximum in the training sample. Distances are computed directly on
the levels with per-dimension weights. The 8-bit path uses NEON.

Results are at n=10,000, k=10, brute force over codes on 10 threads.

| Dataset | Variant | Bytes/vector | Compression | Recall@10 | Re-rank 10·k | QPS |
|---|---|---|---|---|---|---|
| SIFT | SQ 8-bit | 128 | 4x | 0.992 | 1.000 | 49,292 |
| SIFT | SQ 4-bit | 64 | 8x | 0.907 | 1.000 | 8,872 |
| GloVe | SQ 8-bit | 100 | 4x | 0.985 | 1.000 | 57,407 |
| DBpedia | SQ 8-bit | 1536 | 4x | 0.997 | 1.000 | 4,360 |
| DBpedia | SQ 4-bit | 768 | 8x | 0.943 | 1.000 | 529 |

- **8-bit is nearly lossless.** It is the safe default when 4x is enough compression, and it needs no training
  beyond min/max.
- **8-bit on truncated Matryoshka dimensions is as good as float32 truncation** at a quarter of the bytes.
- **4-bit currently scans with a scalar loop** (5–8x slower than 8-bit). A NEON nibble path is a known improvement.

Details are in [Phase 4](../phase4.md). The data is in `results/n10000-qall/phase4-codes.csv`.
