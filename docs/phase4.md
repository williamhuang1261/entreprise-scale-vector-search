# Phase 4: Compression

**The Phase 4 goal is met: 100 million vectors searched in RAM on a 16 GB laptop.** BIGANN's first
100M vectors were streamed from the big-ann-benchmarks server straight into an IVF-PQ index. The
12.8 GB base set never touched the disk, and only 64-byte codes plus 4-byte ids stayed in memory.

| 100M BIGANN, IVF-PQ (nlist=16384, 64-byte codes) | Recall@10 | Batch QPS | Latency p50 | p99 |
|---|---|---|---|---|
| nprobe=16 | 0.757 | 3,591 | 1.5 ms | 3.9 ms |
| nprobe=32 | **0.808** | **1,771** | **2.9 ms** | 7.2 ms |
| nprobe=64 | 0.832 | 970 | 5.6 ms | 12.8 ms |
| nprobe=256 | 0.843 | 248 | 21.4 ms | 39.9 ms |

The index takes **6.3 GiB (68 bytes/vector)**, and the peak process memory was **6.6 GiB**. The build took
11 minutes, limited by the download (about 19 MB/s on average, including 2 minutes of training). As
float32 the same vectors would need 51 GB.

> **Scale of the remaining results.** After the BIGANN runs, the project switched to a default cap
> of **10,000 base vectors per run** (adjustable: `--max-base=N` or `VS_MAX_BASE=N`, with `all` for
> no cap). Everything below the BIGANN section is measured on the first 10,000 vectors of each
> dataset, against exact neighbors for that subset, unless a row says otherwise. Relative comparisons
> between quantizers hold at this size. Absolute speeds do not carry over to large collections,
> because 10,000 vectors fit in cache.

Machine: Apple M4 (4P + 6E), 16 GB. All runs use k=10 and 1000 queries. Batch uses 10 threads.
Latency is one query at a time on one thread. Per-method reports are linked from
[methods/](methods/README.md).

## What was built

| Component | Notes |
|---|---|
| Quantizers (`quantizers.hpp`) | SQ 8/4-bit, binary (sign), PQ 8/4-bit, OPQ (learned rotation, SVD-based Procrustes), RaBitQ (random rotation + 1 bit/dim + 2 floats). Every one encodes, decodes and scores codes from a per-query table |
| 4-bit fast-scan | PQ codes in blocks of 32 vectors, so one NEON table lookup (`vqtbl1q_u8`) scores 16 codes, with 8-bit quantized tables |
| `quant` index | Brute force over codes with any quantizer, optional re-ranking with the float vectors (`rerank=R` → R·k candidates) |
| `ivfpq` index | Inverted lists of residual PQ codes and 4-byte ids. Precomputed list terms when they fit (`precompute_mb`), per-list tables otherwise. Streaming builds |
| Streaming | `VectorStream` reads files or HTTP(S) URLs in chunks, with byte-range resume. The harness trains on the first chunk, pre-sizes lists (`reserve`), then adds chunks while the next one downloads |
| `--dims=N` | Matryoshka truncation, measured against the full-dimension ground truth |
| Default cap | `vsearch` and the experiment scripts use at most 10,000 base vectors unless told otherwise |

## How much does each byte buy?

![Bytes vs recall](figures/phase4-codes.png)

Brute force over codes, n=10,000, recall@10 from codes alone and after re-ranking 10·k = 100 candidates.

| Dataset | Quantizer | Bytes | Compression | Recall (codes) | Recall (re-rank 100) | QPS (codes) |
|---|---|---|---|---|---|---|
| SIFT | SQ 8-bit | 128 | 4x | 0.992 | 1.000 | 49,292 |
| SIFT | SQ 4-bit | 64 | 8x | 0.907 | 1.000 | 8,872 |
| SIFT | PQ 8-bit, M=16 | 16 | 32x | 0.697 | 0.999 | 143,773 |
| SIFT | PQ 4-bit fast-scan, M=32 | 16 | 32x | 0.568 | 0.987 | **443,279** |
| SIFT | OPQ, M=16 | 16 | 32x | 0.703 | 0.999 | 131,572 |
| SIFT | RaBitQ | 24 | 21x | 0.466 | 0.964 | 112,989 |
| SIFT | Binary | 16 | 32x | 0.252 | 0.684 | 273,408 |
| GloVe | PQ 8-bit, M=25 | 25 | 16x | 0.639 | 0.991 | 102,600 |
| GloVe | RaBitQ | 21 | 19x | 0.377 | 0.845 | 132,572 |
| DBpedia | PQ 8-bit, M=64 | 64 | 96x | 0.647 | 0.991 | 33,282 |
| DBpedia | OPQ, M=64 | 64 | 96x | **0.713** | 0.997 | 22,707 |
| DBpedia | PQ 8-bit, M=192 | 192 | 32x | 0.809 | 1.000 | 8,640 |
| DBpedia | RaBitQ | 200 | 31x | **0.813** | 1.000 | 7,359 |
| DBpedia | Binary | 192 | 32x | 0.686 | 0.995 | 40,848 |

- **8-bit scalar quantization is nearly free:** 0.985–0.997 recall from codes alone at 4x compression.
- **PQ is the best general trade-off.** 16 bytes (32x) with re-ranking of 100 candidates gives 0.999 on SIFT.
- **4-bit fast-scan is about 3x faster than 8-bit PQ** at the same bytes, because one NEON lookup scores 16
  codes. It is less accurate (0.568 against 0.697 at 16 B), and re-ranking closes most of the gap.
- **OPQ's rotation matters most for high-dimensional embeddings.** It adds 12 points at 32 B on DBpedia, and
  little on SIFT and GloVe. Training is slow at 1536 dimensions (80 s for 10K vectors, dominated by the SVDs).
- **RaBitQ improves with dimension.** It is weak on SIFT and GloVe (128 and 100 dims) and matches 192-byte PQ
  on DBpedia (1536 dims) with no codebook training. Its estimation error shrinks as 1/√d.
- **Binary codes are a cheap first stage on high-dimensional data.** At 1536 dims, 192 bytes and re-ranking
  100 candidates reach 0.995 recall at 40K QPS. On SIFT they are too coarse.

## Re-ranking

![Re-ranking](figures/phase4-rerank.png)

Re-ranking a few times k candidates with the float vectors recovers exact recall for any reasonable code.
On SIFT, 16-byte PQ goes from 0.697 to 0.901 with 20 candidates, 0.989 with 50, and 0.999 with 100.
The float vectors still have to be stored somewhere: in memory that removes the memory saving, and on
SSD it costs one read per candidate. That is the design of Phase 5's disk indexes, with codes in RAM
and vectors on disk.

## Truncating dimensions (Matryoshka) vs. quantizing them

![Matryoshka vs PQ](figures/phase4-matryoshka.png)

The OpenAI embeddings come from a Matryoshka-trained model, so a prefix of the vector is itself an
embedding. Recall@10 is measured against the exact neighbors of the **full 1536-dimension** vectors.

| Bytes/vector | Truncate (float32) | Truncate + SQ 8-bit | PQ on all 1536 dims | Truncate to 512 + PQ |
|---|---|---|---|---|
| 64 | 0.028 (16 dims) | 0.204 (64 dims) | **0.647** (M=64) | 0.636 |
| 256 | 0.204 (64 dims) | 0.556 (256 dims) | **0.844** (M=256) | |
| 512 | 0.376 (128 dims) | 0.741 (512 dims) | **0.922** (M=512) | |
| 1024 | 0.556 (256 dims) | 0.885 (1024 dims) | | |

- **At every budget, quantizing all dimensions beats keeping fewer dimensions,** usually by 20–40 points.
  Truncation discards information that no index can recover. PQ keeps every dimension, coarsely.
- **8-bit SQ on truncated vectors is exactly as good as float32 truncation** at a quarter of the bytes. If
  truncating, always quantize too.
- **Truncate-then-PQ is slightly worse than PQ alone at the same bytes.** Truncation helps only where it is
  free: fewer dimensions to compute in the full-precision re-ranking stage.

## IVF-PQ

![IVF-PQ](figures/phase4-ivfpq.png)

At 10,000 vectors (nlist ≈ 100):

| Dataset | Build | Re-rank | nprobe | Recall@10 | QPS |
|---|---|---|---|---|---|
| SIFT | M=64, 8-bit | no | 16 | 0.905 | 82,879 |
| SIFT | M=16, 8-bit | 10·k | 8 | 0.932 | 232,494 |
| SIFT | M=16, 4-bit fast-scan | 10·k | 8 | 0.906 | 343,584 |
| GloVe | M=100, 8-bit | no | 32 | 0.929 | 31,266 |
| GloVe | M=50, 4-bit fast-scan | 10·k | 32 | 0.938 | 91,274 |
| SIFT | IVF-Flat (reference) | | 8 | 0.925 | 479,418 |
| SIFT | HNSW (reference) | | ef=16 | 0.934 | 721,397 |

At this size everything fits in cache, so the uncompressed indexes are faster: compression buys only memory
here. The speed advantage of compact codes appears when the float vectors would not fit in cache or RAM.
The 1M SIFT development runs showed this (single repeats, not in the result CSVs): IVF-PQ with 32 × 4-bit
fast-scan codes and re-ranking reached 0.913 recall at 66,800 QPS. Uncompressed per-query IVF at the same
nlist reached 0.975 at 6,000.

## Streaming 100M vectors: what made it work

- **No base set on disk.** The disk had 11 GB free. `VectorStream` pulls byte ranges with `curl` and resumes an
  interrupted transfer at the last byte.
- **Train once, then append.** Training took 114 s for 16,384 coarse centroids and 64 PQ sub-quantizers on the first
  1M vectors. After that, each 1M-vector chunk is assigned (GEMM), encoded (GEMM per sub-quantizer) and
  appended, while the next chunk downloads.
- **No buffer doubling.** Lists are pre-sized from the training sample's distribution (+10%), so `std::vector`
  growth never needs twice the memory. Peak RSS was 6.6 GiB for a 6.3 GiB index.
- **Bounded per-list tables.** The precomputed |y|² + 2⟨c, y⟩ terms would take 1 GB at nlist=16384 with
  M=64, so tables are computed per list at search time instead (`precompute_mb=256`).
- **Recall at 100M is bounded by the 64-byte codes.** The curve flattens at 0.84 (0.861 at 10M). Re-ranking would
  need the float vectors on SSD (Phase 5).

## Leads for later phases

- **Phase 5:** keep the codes in RAM and put the float vectors on SSD for re-ranking. That lifts the 0.84 recall
  ceiling at 100M for about R·k random reads per query.
- **RaBitQ inside IVF** (residuals relative to each list centroid) is where it is designed to shine. The flat
  version here uses one global center.
- **SQ 4-bit scans with a scalar loop** (9K QPS against 49K for SQ 8-bit). A NEON nibble path would fix it.
- **Graph + compression:** HNSW navigation on PQ or SQ distances, re-ranked with float vectors.
  Graph memory (138 B/vector at M=16) then dominates and becomes the next target.

## Reproduce

```sh
scripts/phase4_experiments.sh all                          # 10,000-vector default, about 5 minutes
.venv/bin/python scripts/phase4_figures.py > results/n10000-qall/phase4-tables.md
# the full-size BIGANN runs (streams 1.3 GB and 12.8 GB):
VS_MAX_BASE=all scripts/phase4_experiments.sh bigann        # nlist=4096 (10M) and 16384 (100M), M=64
```
