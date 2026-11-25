# Phase 1: Brute force, but make it fast

Exact search on SIFT1M went from 34 queries per second (one thread, scalar code) to 4,308,
a **126x** speedup with identical recall. Against Phase 0's 10-thread baseline it is **25x**.
The fastest path is not faster arithmetic. It is making each byte loaded from memory do
more work, and then removing the top-k selection that becomes the new bottleneck.

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB, MacBook Pro 14" on AC power.
Unless stated otherwise, the results use SIFT1M, k=10, 1000 queries and 3 timed runs.

![Speedup ladder](figures/phase1-ladder.png)

## What was built

- **Distance kernels** (`include/vs/kernels.hpp`): `scalar` (strict order, the Phase 0 code),
  `autovec` (the same loop with `#pragma clang fp reassociate(on)`), and `neon` (hand-written,
  four accumulators). Each comes in L2 and inner-product forms, over fp32 or fp16 storage.
- **Flat index options**, all exact:
  - `storage=fp32|fp16` (build)
  - `strategy=query|database|blocked|gemm`
  - `kernel=...`
  - `topk=heap|buffer|select`
  - `qblock` and `dblock` (search)
- **Strategies:**
  - `query` gives each thread whole queries.
  - `database` splits the base set across threads for every query, then merges.
  - `blocked` scans a cache-sized block of base vectors for a block of queries.
  - `gemm` computes each block of dot products with one `cblas_sgemm` call from Accelerate, which
    runs on the M4's matrix units. L2 is then |q|² + |x|² − 2q·x.
- **Top-k collectors:**
  - `heap` is a bounded heap.
  - `buffer` appends anything under a threshold and compacts with `nth_element` when full.
  - `select` keeps everything and selects at the end.
- **`vsearch membw`** measures streaming read bandwidth, the roofline for any scan.
- **Harness additions:** `--latency-threads` sets the threads per latency query, and the
  benchmark now moves the base set into the index instead of copying it.
- **Two bugs fixed along the way.** A moved-from matrix still reported its old row count. The
  fp16 build also kept the fp32 input alive after converting it.

## The memory ceiling

| Threads | Read bandwidth |
|---|---|
| 1 | 67 GB/s |
| 2–4 | 73–75 GB/s |
| 6–10 | 112–115 GB/s |

One performance core can pull 67 GB/s. All four together reach only about 74 GB/s, which
looks like the performance cluster's limit. The full chip's ~115 GB/s needs the efficiency
cores too. This table explains most of what follows.

## Kernels: one thread

| Storage | scalar | autovec | neon | gemm |
|---|---|---|---|---|
| fp32 | 34 QPS | 112 | 122 | 369 |
| fp16 | 31 | 140 | 139 | 385 |

- **The compiler gets most of the way once it is allowed to.** Strict floating-point rules
  stop it from reordering the sum. One pragma unlocks a 4-wide, 4-accumulator loop, close to
  the hand-written NEON.
- **One NEON thread is already memory-bound.** 122 QPS × 512 MB = 62 GB/s, which is the single-core
  limit. This is why fp16, with half the bytes, is faster even single-threaded.
- **GEMM wins 3x even on one thread.** The matrix units do the arithmetic, and each loaded
  vector is reused for a whole block of queries.

## Threads and the memory wall

![Memory wall](figures/phase1-memory-wall.png)

The y-axis is base-set bytes compared per second, i.e. QPS × base-set size. A strategy that
streams every vector from DRAM for every query cannot exceed the dashed bandwidth line. A
strategy that reuses cached data can.

- **`query` stalls at 4 threads (280 QPS) and gets slower after that.** It sits near the
  bandwidth line. It slightly exceeds the line because threads scanning the same data in
  near-lockstep share lines in the system-level cache. The efficiency cores add contention,
  not throughput.
- **fp16 moves the ceiling.** `query` with fp16 reaches 462 QPS at 10 threads, 1.9x fp32. This
  proves the path is bandwidth-bound.
- **`blocked` reaches 627 QPS** by reusing each 256 KB block for up to 100 queries.
- **`gemm` reaches 2,054–2,177 QPS** and scales almost linearly to 8 threads. In "bytes compared"
  terms that is over 1 TB/s, about 9x the DRAM bandwidth. Here fp16 does not help: GEMM is
  compute-bound, and converting fp16 blocks to fp32 costs what the saved bandwidth gains.

## Top-k becomes the bottleneck

| Strategy | Collector | k=10 | k=100 |
|---|---|---|---|
| query | heap | 242 | 245 |
| query | buffer | 240 | 242 |
| query | select | 186 | 187 |
| gemm | heap | 2,088 | 2,061 |
| gemm | buffer | **4,308** | **4,293** |

With GEMM the distances are nearly free, and the heap's per-candidate compare-and-branch
takes half the time. The buffer collector compares each candidate against one float in a
register, which **doubles** throughput. With `query`, memory dominates, so the collector does
not matter. Keeping everything and selecting at the end (`select`) costs 23%. k barely
matters, because almost every candidate is rejected after the first few thousand.

## Block sizes

The best GEMM configuration was `qblock=256,dblock=256` at 2,314 QPS with the heap collector.
Larger query blocks matter most. At `dblock=256`, query blocks of 16, 64 and 256 gave 1,338, 1,969 and 2,314 QPS. The code caps a query
block at the per-thread share of the queries, so 256 means 100 here. For `blocked`, every size
from 256 to 1024 base vectors lands at 610–720 QPS. 4096 is worse, because 2 MB blocks
no longer stay in a core's share of L2.

## Single-query latency

![Latency](figures/phase1-latency.png)

A single query has no reuse, so its latency is the time to stream the base set once.

| Threads per query | SIFT1M p50 | Bandwidth this implies |
|---|---|---|
| 1 | 7.9 ms | 65 GB/s (one core) |
| 2–4 | 7.0 ms | 73 GB/s (performance cluster) |
| 6–10 | 4.75 ms | 108 GB/s (whole chip) |

The latency steps match the bandwidth table step for step. On the 10K set, splitting helps
up to 4 threads. Beyond that, creating threads costs more than the 0.08 ms search, so a
persistent thread pool is worth adding before latency work on small indexes. GEMM is the
wrong tool for one query: it is a matrix-vector product with no reuse, and it measured
10–12 ms.

## How far does exact search go?

![Scaling](figures/phase1-scale.png)

These runs use synthetic 128-d Gaussian vectors, since brute-force cost does not depend on the data.

| Base vectors | Batch QPS (gemm) | One query, fp32 | One query, fp16 | fp16 index size |
|---|---|---|---|---|
| 1M | 1,971 | 4.7 ms | 2.4 ms | 0.24 GiB |
| 2M | 984 | 9.5 ms | 4.8 ms | 0.48 GiB |
| 5M | 408 | 23.8 ms | 11.9 ms | 1.2 GiB |
| 10M | 201 | 47.7 ms | 23.1 ms | 2.4 GiB |

Everything is linear in n, as it must be. As rules of thumb for this laptop:

- **A 10 ms single-query budget allows about 2M fp32 or 4M fp16 vectors** at 128-d. At 1536-d, as with
  modern text embeddings, that shrinks to about 170K fp32 vectors.
- **Batch workloads stay usable far longer.** 10M vectors still serve 200 QPS with exact answers.
- **Beyond ~10M, or under a tight latency budget, approximate indexes are mandatory.** That is
  Phase 2. Any approximate index must also beat these exact numbers to be worth its recall loss.

## Accuracy

Every fp32 strategy, including GEMM with its |q|² + |x|² − 2q·x rewrite, returned the same
recall as the scalar reference on all datasets. fp16 storage is not free everywhere:

| Dataset | Recall@10, fp32 | Recall@10, fp16 |
|---|---|---|
| SIFT1M | 0.9994 | 0.9994 |
| GloVe-100 | 1.0000 | 0.9988 |
| DBpedia OpenAI 1536-d | 1.0000 | 0.9998 |
| Gaussian 10M | 1.0000 | 0.9991 |

SIFT values are small integers, which fp16 stores exactly. Real-valued embeddings lose a few
neighbors to rounding.

## Best configurations against Phase 0

All rows use 10 threads, k=100 and 1000 queries.

| Dataset | Phase 0 (scalar) | Best (gemm, buffer) | Speedup |
|---|---|---|---|
| SIFT1M | 184 QPS | 4,421 (fp16: 5,200) | 24x (28x) |
| GloVe-100 | 229 | 4,265 (fp16: 5,345) | 19x (23x) |
| DBpedia 1536-d | 94 | 4,085 | 43x |

## Leads for later phases

- **Top-k is now the hot loop.** A SIMD threshold filter over the GEMM tile could push further.
  The tile's distances could be compared 4 at a time, with survivors compacted.
- **A persistent thread pool** would remove the spawn cost that dominates small-index latency.
- **fp16 GEMM directly on the matrix units** (BNNS or SME2 intrinsics) would get both halved
  bandwidth and matrix throughput. Accelerate's cblas has no fp16 sgemm.
- **For Phase 2 (IVF):** each inverted list is a small flat scan, so every lesson here carries
  over. Use the buffer collector, block queries that probe the same list, and use GEMM when
  several queries share a list.

## Reproduce

```sh
scripts/phase1_experiments.sh all        # ~30 min; writes results/phase1-*.csv
.venv/bin/python scripts/phase1_figures.py > results/phase1-tables.md
```

The `scale` section generates a 5 GB synthetic dataset (`data/gauss-10m`). Delete it afterwards
if disk space is short. `vsearch generate` recreates it in about a minute.
