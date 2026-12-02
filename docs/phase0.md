# Phase 0: Foundations

Phase 0 builds the measuring instrument rather than a fast index. It covers dataset
loading, exact ground truth, a benchmark harness, a modular index interface and the
`vsearch` CLI, all validated on real datasets.

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB, MacBook Pro 14" on AC power, macOS 26.6.

## What exists now

- **Index interface + registry.** `build`, `add`, `search`, `save`/`load`. A new index is one
  class plus one line in `register_builtin_indexes()`. The CLI and harness need no changes.
- **Parameters as strings, checked.** `nprobe=8,ef=64` style. Any key an index never reads is
  an error, so a typo cannot silently produce a wrong benchmark.
- **Datasets.** TEXMEX (`.fvecs/.ivecs/.bvecs`) and big-ann (`.fbin/.ibin/.u8bin`) formats,
  a `dataset.ini` manifest per dataset, and a synthetic Gaussian / clustered generator.
- **Ground truth.** Shipped ground truth is used for the full dataset. `--max-base=N` benchmarks
  a prefix, and exact neighbors for it are computed once and cached as `gt.n<N>.q<Q>.k<K>.<metric>.ibin`.
- **Harness.** Recall@1/10/100, throughput (mean ± std over repeats, every run kept), single-query
  latency p50/p95/p99, build time, index bytes, on-disk bytes, RSS. Results go to CSV/JSONL,
  stamped with commit, CPU and QoS. `scripts/plot.py` draws Pareto, spread and trend plots.
- **Exact baseline.** `flat` index, multithreaded across queries with a scalar distance kernel.

## Validation

Recomputing exact neighbors with `flat` and comparing them to each dataset's shipped
ground truth checks the loaders, the metrics and the top-k logic end to end.

| Dataset | Vectors | Dim | Metric | Agreement (top-10, 200 queries) |
|---|---|---|---|---|
| siftsmall | 10K | 128 | L2 | 1.0000 |
| sift | 1M | 128 | L2 | 0.9995 |
| glove-100 | 1.18M | 100 | cosine | 1.0000 |
| dbpedia-openai-100k | 99K | 1536 | cosine | computed here, re-verified 1.0000 |

SIFT1M contains duplicate vectors, so tied distances make 1 neighbor in 2000 differ. This is a
known property of the dataset. It is also why exact search scores Recall@100 = 0.99988 on it
rather than 1.

## Brute-force baseline

The baseline uses all 10 threads, k = 100, 1000 queries and 3 timed runs. Latency is measured
on one thread, one query at a time.

| Dataset | QPS | p50 latency | p99 latency | Index memory | Peak RSS |
|---|---|---|---|---|---|
| siftsmall | 16,387 | 0.34 ms | 0.36 ms | 5 MiB | 12 MiB |
| sift | 170 | 31.7 ms | 64.2 ms | 488 MiB | 983 MiB |
| glove-100 | 208 | 24.1 ms | 25.0 ms | 451 MiB | 909 MiB |
| dbpedia-openai-100k | 94 | 73.5 ms | 75.8 ms | 580 MiB | 1171 MiB |

The real embeddings are the most expensive per vector: 1536 dimensions make 99K vectors
cost more than 1M SIFT vectors. This is the case Phase 4's compression and Matryoshka
truncation are for.

## Question: how stable are timings on a laptop?

![Throughput spread over 10 runs per configuration](figures/phase0-stability.png)

- **Measurement noise is small on performance cores.** The coefficient of variation is 0.4–1.7%
  on 1 and 4 threads, rising to about 3% on 10 threads, where efficiency cores join in. A
  difference under ~5% at 10 threads should not be trusted from a single sweep.
- **Performance cores scale perfectly, efficiency cores add about 50% more.** 1 to 4 threads gives
  3.8x. 4 to 10 threads gives only 1.5x more, because the 6 extra cores are efficiency cores.
- **`--qos=interactive` makes no difference on an idle machine on AC power.** The default QoS
  class already lands on performance cores.
- **`--qos=background` confines work to efficiency cores.** One thread is 7x slower (46 vs 325 QPS)
  and single-query latency goes from 3.1 to 22.5 ms. This gives a cheap way to simulate a much
  weaker machine.

Getting this right found a bug. macOS threads do **not** inherit their creator's QoS class, so
the first run of this experiment slowed only the calling thread. The thread pool now passes
the caller's class to every worker, and a unit test covers it. The pre-fix data is kept in
`results/phase0-stability-before-qos-fix.csv`.

![Throughput over 40 consecutive runs](figures/phase0-sustained.png)

Four minutes of sustained full-machine load on SIFT1M showed **no thermal throttling**. The last
runs are as fast as the first. The dips around runs 15–30 (worst 122 QPS, mean 176) are
interference from other processes on the laptop. A quiet machine and several repeats are the
remedy, and the harness keeps every run so outliers stay visible.

## Next steps (Phase 1)

- **The distance kernel is not vectorized.** The disassembly of `flat_index.cpp` has only scalar
  `fadd`/`fmadd`. Strict floating-point rules stop the compiler from reordering the sum. One
  thread still reaches about 4 billion dimensions per second because out-of-order execution
  overlaps independent distance computations. Hand-written NEON should multiply this.
- **Multithreaded flat search is already near the memory wall.** On SIFT1M, every query streams
  the 512 MB base set. At 176 QPS that is about 90 GB/s, close to the M4's ~120 GB/s. More
  arithmetic speed will not help the batch case. Reusing each loaded vector for many queries,
  through query blocking or a GEMM formulation, will.
- **Peak memory is about 2x the index size.** The harness holds the dataset, and `flat` keeps its own
  copy. At 100M+ vectors this matters, so a non-owning or memory-mapped base belongs in Phase 4–5.

## Reproduce

```sh
scripts/fetch_datasets.sh siftsmall sift glove-100 dbpedia-openai-100k
for d in siftsmall sift glove-100 dbpedia-openai-100k; do
  ./build/vsearch bench --dataset=$d --index=flat --k=100 --max-queries=1000 \
      --latency-queries=200 --csv=results/phase0-baseline.csv
done
for qos in default interactive background; do for t in 1 4 10; do
  ./build/vsearch bench --dataset=sift --index=flat --max-base=100k --max-queries=1000 \
      --threads=$t --qos=$qos --repeats=10 --latency-queries=300 --csv=results/phase0-stability.csv
done; done
./build/vsearch bench --dataset=sift --index=flat --max-queries=1000 --repeats=40 \
    --latency-queries=0 --csv=results/phase0-sustained.csv
.venv/bin/python scripts/plot.py runs results/phase0-stability.csv --label qos,threads --log \
    --title "SIFT 100K flat search: spread over 10 runs" --out docs/figures/phase0-stability.png
.venv/bin/python scripts/plot.py trend results/phase0-sustained.csv \
    --title "SIFT1M flat search: 40 back-to-back runs, 10 threads" --out docs/figures/phase0-sustained.png
```
