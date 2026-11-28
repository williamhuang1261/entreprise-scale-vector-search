# Vector search at an enterprise scale

This project explores the techniques that make vector search work on very large datasets. It
starts from brute force and works up to compressed indexes holding 100 million vectors on a
laptop. Each technique is implemented from scratch in C++20 and measured the same way, against
exact ground truth, on public benchmark datasets.

## Results at a glance

All numbers are from a MacBook Pro with an Apple M4 (4 performance + 6 efficiency cores) and 16 GB of RAM.

| Phase | Topic | Headline result |
|---|---|---|
| [0](docs/phase0.md) | Foundations | A benchmark harness that checks every result against exact neighbors. Laptop timings vary by under 3% between runs |
| [1](docs/phase1.md) | Fast exact search | Brute force on SIFT1M goes from 34 to **4,308 queries/s (126x)**, using SIMD, matrix multiplication and a cheaper top-k selection |
| [2](docs/phase2.md) | Classic approximate search | IVF beats the fastest exact search **9.3x** at 98% recall. k-d trees and LSH lose to brute force at high recall |
| [3](docs/phase3.md) | Graph indexes | HNSW answers a query in **0.055 ms** at 96% recall, faster than FAISS (1.5x) and hnswlib (2.2x) on the same machine |
| [4](docs/phase4.md) | Compression | **100M vectors in 6.3 GiB**, streamed from the network into IVF-PQ: 81% recall at 1,771 queries/s |
| [5](docs/phase5.md) | Beyond RAM | Search from SSD at 99% recall in **0.67 ms**, using one round trip of parallel reads. A graph on SSD uses 12x less RAM but needs 13 sequential round trips |
| [6](docs/phase6.md) | Real-world features | **No recall loss after replacing the whole index twice** through deletes and inserts. Filter-aware traversal keeps 0.97+ recall where post-filtering falls to 0.26. Hybrid keyword + vector search beats both alone (nDCG@10 0.741 vs. 0.720 and 0.664) |
| [7](docs/phase7.md) | Distributed search | Replicas scale throughput **2.9x on 4 servers**. Hedged requests cut p99 from 13 ms to **0.68 ms** under stragglers. Fetching 4 of 10 results from each of 8 shards keeps 0.995 recall |

Each method also has a one-page performance report in [docs/methods](docs/methods/README.md).

## The problem

### Why focus on search

Search efficiency can be the difference between success and failure. A shopper who cannot find a
product may go to a competitor. A developer who cannot find the right documentation may end up
reinventing the wheel. An efficient search system helps:

- **Computation:** less time per search.
- **Cost:** less use of search infrastructure.
- **Energy:** less power per search.
- **AI applications:** better retrieval for RAG, multimodal search, fraud detection and more.

### Keyword search and vector search

Keyword search maps content to a set of keywords and matches the query against them. It does not
understand meaning: a search for `veggies` will not return content that only says `vegetables`.

Vector search maps content to vectors with a language model (an embedding). The query is embedded
the same way, and the system returns the most similar content vectors. Because it compares meaning
rather than letters, a search for `veggies` finds `vegetables`.

### Why scale is hard

As datasets grow, vector search runs into four bottlenecks:

- **Memory.** Vectors are large: one million 1536-dimensional embeddings take 6 GB as 32-bit floats.
- **Compute.** Comparing a query with every stored vector costs O(n) per query.
- **Index builds.** Indexes speed up search but become expensive to build as the data grows.
- **One machine.** When the data no longer fits on one machine, search must be distributed, which adds
  complexity.

Datasets only grow, and searches still reach back to the oldest content, so search must stay fast
and accurate across millions, billions and eventually trillions of vectors.

## Roadmap

The project progresses from simple to novel. One machine comes first, then several.

| Phase | Topic | Status |
|---|---|---|
| 0 | Foundations: datasets, ground truth, benchmark harness, CLI | Done |
| 1 | Brute force, made fast: SIMD, threads, matrix multiplication, memory bandwidth | Done |
| 2 | Classic approximate search: k-d tree, LSH, k-means, IVF | Done |
| 3 | Graph indexes: HNSW, Vamana (DiskANN) | Done |
| 4 | Compression: scalar, binary, product and RaBitQ quantization, IVF-PQ, streaming builds | Done |
| 5 | Beyond RAM: memory hierarchy, SSD-resident graph (DiskANN-style), vectors on SSD for re-ranking | Done |
| 6 | Real-world features: inserts and deletes, filtered search, hybrid keyword + vector search, write-ahead log | Done |
| 7 | Distributed search: sharding, routing, replication, tail latency | Done |
| 8 | Research directions: adaptive per-query effort, learned routing, time-aware indexes, energy per query | Planned |

## How it is built

The `vsearch` command-line tool and the benchmark harness work with any index through one small
interface (`build`, `add`, `search`, `save`/`load`). Indexes are registered by name. Parameters are
`key=value` strings, and unknown keys are rejected, so a typo cannot silently produce a misleading
benchmark.

```
include/vs/        public headers of the core library
  common.hpp         Matrix / MatrixView containers
  distance.hpp       metrics (l2, ip, cosine) and reference distance kernels
  kernels.hpp        distance kernels (scalar, auto-vectorized, NEON; fp32/fp16)
  index.hpp          the Index interface, parameters, registry, save/load
  flat_index.hpp     exact brute force: per-query, split, blocked and GEMM strategies
  ivf_index.hpp      inverted file (IVF-Flat), per-query or grouped (GEMM) search
  kmeans.hpp         k-means (Lloyd / mini-batch) used to train IVF and PQ
  kdtree_index.hpp   k-d tree, exact or leaf-budgeted best-bin-first
  lsh_index.hpp      locality-sensitive hashing (SimHash / p-stable, multi-probe)
  hnsw_index.hpp     HNSW graph (with single-layer and k-NN-edge ablations)
  vamana_index.hpp   Vamana graph (DiskANN), RobustPrune with alpha
  quantizers.hpp     SQ, binary, PQ (8-bit and 4-bit fast-scan), OPQ, RaBitQ
  quant_index.hpp    brute force over compressed codes, optional re-ranking
  ivfpq_index.hpp    IVF-PQ with streaming builds
  stream.hpp         chunked reading of vectors from files or HTTP(S) URLs
  disk.hpp           block-level SSD access (cache bypass, parallel reads), memory/SSD microbenchmarks
  diskann_index.hpp  SSD-resident graph: PQ codes in RAM, vectors and edges in 4 KB sectors
  text.hpp           tokenizer, BM25, rank fusion (RRF, weighted), nDCG / recall / MRR
  wal.hpp            write-ahead log for inserts and deletes, crash recovery
  experiments.hpp    filtered-search, update-churn, hybrid and WAL experiments
  cluster.hpp        shard servers, scatter-gather coordinator (routing, replicas, hedging, failover)
  dataset.hpp        dataset manifests, loading, cached ground truth
  bench.hpp          benchmark harness (recall, throughput, latency, memory)
src/core/          core library implementation (vs_core)
src/cli/           the vsearch command-line tool
tests/             unit tests (Catch2)
scripts/           dataset download and conversion, experiments, figures
docs/              one write-up per phase, with figures
docs/methods/      a short performance report per method
data/, results/    datasets and benchmark CSVs (git-ignored)
```

## Getting started

Requirements: a C++20 compiler, CMake 3.24 or newer, and Python 3 for the dataset and plotting scripts.
The code is portable C++. The fastest paths use NEON (ARM) and Apple Accelerate (macOS).

```sh
# build (Release by default) and run the tests
cmake -S . -B build -G Ninja
cmake --build build
./build/vs_tests

# datasets
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
scripts/fetch_datasets.sh siftsmall sift glove-100 dbpedia-openai-100k bigann-100m
./build/vsearch info

# benchmark: prints a table and appends one row per search configuration to results/<dataset>.csv
./build/vsearch bench --dataset=sift --index=hnsw --search="ef=16|32|64"
./build/vsearch help
```

A few examples:

```sh
# fastest exact batch search
./build/vsearch bench --dataset=sift --index=flat --search=strategy=gemm,topk=buffer
# IVF, sweeping the number of lists probed
./build/vsearch bench --dataset=sift --index=ivf --search="nprobe=8|16|32,strategy=grouped"
# product quantization with exact re-ranking of 10·k candidates
./build/vsearch bench --dataset=sift --index=quant --build=q=pq,M=16 --search="rerank=0|10"
# first 256 dimensions of an embedding, measured against full-dimension neighbors
./build/vsearch bench --dataset=dbpedia-openai-100k --index=flat --dims=256
# filtered search: pre-, post- and in-filter strategies at several selectivities
./build/vsearch filter --dataset=sift --index=hnsw --mode=far --selectivity=0.1,0.01
# keyword, vector and hybrid retrieval scored on relevance judgments
.venv/bin/python scripts/prepare_beir.py --dataset scifact && ./build/vsearch hybrid --dataset=scifact
# a local cluster of shard-server processes: sharding, throughput, hedging, failover
./build/vsearch cluster --dataset=sift --experiment=sharding,scaling,tail --shards=1,2,4,8
```

### Benchmark methodology

- **Recall is measured against exact neighbors.** The exact neighbors come from the dataset or are computed
  once and cached.
- **Two kinds of speed.** Throughput is the mean over repeated batch runs on all threads. Latency is one query at
  a time on one thread, reported as p50, p95 and p99.
- **Every result row records the commit, CPU, parameters and index statistics.** It also records the distance
  computations per query, a measure of work that does not depend on the hardware.
- **Runs use at most 10,000 base vectors by default,** to keep experiments quick. Change it with `--max-base=N` or
  `VS_MAX_BASE=N`, and use `all` for the full dataset. Each write-up states the size it used. Phases 0–3 and the
  100M result are full size. Capped results are written to `results/n<base>-q<queries>/`.
- **Datasets can be streamed.** A dataset whose manifest has `base_url=`, such as `bigann-100m`, is streamed into the
  index during the build, so its base set never needs to be on disk:

  ```sh
  VS_MAX_BASE=all ./build/vsearch bench --dataset=bigann-100m --index=ivfpq \
      --build=nlist=16384,M=64 --search=nprobe=32
  ```

### Datasets

| Dataset | Vectors | Dimensions | Metric | Notes |
|---|---|---|---|---|
| siftsmall | 10K | 128 | L2 | smoke tests |
| sift | 1M | 128 | L2 | the classic baseline (TEXMEX) |
| glove-100 | 1.18M | 100 | cosine | word vectors with a skewed distribution (ann-benchmarks) |
| dbpedia-openai-100k | 99K | 1536 | cosine | real OpenAI text-embedding-3-large embeddings |
| scifact | 5K | 384 | cosine | BEIR SciFact abstracts with relevance judgments, embedded with bge-small-en-v1.5 (`scripts/prepare_beir.py`) |
| bigann-10m, bigann-100m | 10M, 100M | 128 | L2 | prefixes of BIGANN (SIFT1B), streamed from the big-ann-benchmarks server |
| synthetic | any | any | any | Gaussian or clustered, via `vsearch generate` |
