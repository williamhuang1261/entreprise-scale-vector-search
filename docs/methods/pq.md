# Product quantization (PQ 8-bit, and 4-bit fast-scan)

`--index=quant --build=q=pq,M=16` (8-bit), or `q=pq,M=32,nbits=4` for fast-scan. The vector is cut
into M sub-vectors, and each is replaced by the nearest of 256 (or 16) centroids learned by k-means.
A query builds an M × 256 table of sub-distances once, and each code then costs M lookups.
**Fast-scan** packs 4-bit codes in blocks of 32 vectors so that a single NEON table lookup
(`vqtbl1q_u8`) scores 16 codes at once, using an 8-bit quantized table.

Results are at n=10,000, k=10.

| Dataset | Code | Bytes | Recall@10 | Re-rank 10·k | QPS | Train |
|---|---|---|---|---|---|---|
| SIFT | M=8, 8-bit | 8 | 0.543 | 0.979 | 215,152 | 0.4 s |
| SIFT | M=16, 8-bit | 16 | 0.697 | 0.999 | 143,773 | 0.5 s |
| SIFT | M=32, 4-bit fast-scan | 16 | 0.568 | 0.987 | **443,279** | 0.1 s |
| SIFT | M=64, 8-bit | 64 | 0.910 | 1.000 | 46,565 | 1.2 s |
| GloVe | M=25, 8-bit | 25 | 0.639 | 0.991 | 102,600 | 0.5 s |
| GloVe | M=50, 4-bit fast-scan | 25 | 0.582 | 0.982 | 365,091 | 0.1 s |
| DBpedia | M=64, 8-bit | 64 | 0.647 | 0.991 | 33,282 | 3.9 s |
| DBpedia | M=192, 8-bit | 192 | 0.809 | 1.000 | 8,640 | 5.6 s |

- **Re-ranking:** on SIFT, 16-byte PQ goes from 0.697 to 0.901, 0.989 and 0.999 with 20, 50 and 100 candidates.
- **Fast-scan is about 3x the throughput of 8-bit PQ at equal bytes,** for about 10 points less recall from codes
  alone. Re-ranking recovers it.
- **Against Matryoshka truncation at equal bytes,** PQ is 20–40 points better (DBpedia: 0.647 against 0.204 at 64 B).
- **Training is per sub-space k-means.** Small codebooks use a direct assignment loop: 4-bit training takes 0.1 s.

Details are in [Phase 4](../phase4.md). The data is in `results/n10000-qall/phase4-{codes,matryoshka}.csv`.
