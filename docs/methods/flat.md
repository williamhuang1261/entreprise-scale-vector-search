# Flat (exact brute force)

`--index=flat`. This method compares every query with every stored vector, so recall is always exact. It is the
baseline every approximate index must beat, and it is also the engine inside them: the IVF coarse
quantizer and k-means assignment are flat searches.

Machine: Apple M4 (4P + 6E cores), 16 GB. Data: SIFT1M, k=10, 1000 queries, unless noted.

## Best configurations

| Goal | Configuration | Result |
|---|---|---|
| Batch throughput | `strategy=gemm,topk=buffer` | 4,308 QPS (fp16 storage: 5,200 at k=100) |
| Single-query latency | `strategy=database --latency-threads=10`, fp16 | 2.4 ms per 1M vectors |
| One thread, one query | `strategy=query,kernel=neon` | 7.9 ms |

## How each option performs

| Option | Effect on SIFT1M |
|---|---|
| `kernel=scalar → autovec → neon` (1 thread) | 34 → 112 → 122 QPS |
| `strategy=query`, 1 → 4 → 10 threads | 95 → 280 → 244 QPS. Memory-bound, so it peaks at 4 threads |
| `strategy=blocked` (10 threads) | 627 QPS |
| `strategy=gemm` (10 threads) | 2,054 QPS. Matrix units, data reuse across queries |
| `topk=buffer` instead of `heap` with gemm | 2.1x (2,088 → 4,308 QPS) |
| `storage=fp16` | 1.9x on memory-bound paths. No gain with gemm. Recall@10 0.9988 on GloVe |

## Scaling and memory

Cost is linear in n and does not depend on the data. Memory is n × d × 4 bytes, or × 2 with fp16,
plus 4 bytes per vector for norms.

| Vectors (128-d) | Batch QPS (gemm) | One query, 10 threads, fp16 |
|---|---|---|
| 1M | 1,971 | 2.4 ms |
| 10M | 201 | 23 ms |

## When to use it

- Small collections. A 10 ms single-query budget covers about 2M fp32 or 4M fp16 vectors at 128-d, or about
  170K at 1536-d.
- Ground truth, re-ranking, and any place where exact answers are required.
- As a component inside other indexes.

Details are in [Phase 1](../phase1.md). The data is in `results/phase1-*.csv`.
