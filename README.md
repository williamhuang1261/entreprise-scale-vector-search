# Vector search at an enterprise scale

A from-scratch study of the techniques that make vector search work at scale: exact search, approximate
indexes, compression, SSD-resident indexes, production features, distributed search, and adaptive
search effort as a research direction. Everything is implemented in C++20 and measured the same way,
against exact ground truth, on public benchmark datasets. The project runs on a laptop, from brute force
up to 100 million vectors.

## Try it in your browser

**[Open the interactive dashboard →](https://williamhuang1261.github.io/entreprise-scale-vector-search/)**

- **Explore the results:** every figure from the write-ups as an interactive chart, with the raw measurements.
- **Use the playground:** build an index and search it live. The C++ search engine is compiled to
  WebAssembly and runs in the page, with recall identical to the native build and speed compared with
  an Apple M4.
- **[Run a live cluster](https://williamhuang1261.github.io/entreprise-scale-vector-search/#/cluster):** shard servers as Web Workers behind a coordinator with
  replicas, hedged requests and failover. Inject slow servers or crash a replica, and watch tail
  latency and recall react as they did in [Phase 7](docs/phase7.md).

[![The playground: an IVF and an HNSW index built in the browser, their recall-vs-speed curves next to the same builds on an Apple M4](dashboard/preview.png)](https://williamhuang1261.github.io/entreprise-scale-vector-search/#/playground)

## Highlights

- **Faster than FAISS and hnswlib.** The HNSW index answers a query in 0.055 ms at 96% recall on
  SIFT1M, 1.5x faster than FAISS and 2.2x faster than hnswlib on the same machine.
  [Phase 3](docs/phase3.md)
- **100 million vectors on a 16 GB laptop.** Vectors are streamed from the network into a compressed
  IVF-PQ index: 6.3 GiB, 1,771 queries/s. [Phase 4](docs/phase4.md)
- **Search from SSD in 0.67 ms at 99% recall,** using one round trip of parallel reads.
  [Phase 5](docs/phase5.md)
- **Production features.** Inserts and deletes with no recall loss after replacing the whole index
  twice, plus filtered search, hybrid keyword + vector search, and a crash-safe write-ahead log.
  [Phase 6](docs/phase6.md)
- **A distributed system with measured trade-offs.** Hedged requests cut p99 latency from 13 ms to
  0.68 ms under stragglers. [Phase 7](docs/phase7.md)
- **Research.** Per-query search effort is very uneven, and an oracle needs 4–5x less work than a
  fixed setting. Learned policies recover part of that gap. [Phase 8](docs/phase8.md)

![vsearch vs. hnswlib and FAISS](docs/figures/phase3-libs.png)

**Built with:** C++20, ARM NEON SIMD, Apple Accelerate (BLAS/LAPACK), multithreading, TCP networking,
CMake, Catch2 (also run under AddressSanitizer and UBSan), WebAssembly (Emscripten) and plain
JavaScript for the dashboard, and Python (NumPy, Matplotlib) for data preparation and figures.

All numbers are from a MacBook Pro with an Apple M4 (4 performance + 6 efficiency cores) and 16 GB
of RAM.

## Reports

### Phase write-ups

Each write-up covers what was built, the results with figures, what they mean, and how to reproduce them.
The same figures are interactive in the [dashboard](https://williamhuang1261.github.io/entreprise-scale-vector-search/).

| Phase | Write-up | Key result |
|---|---|---|
| 0 | [Foundations](docs/phase0.md) | A benchmark harness that checks every result against exact neighbors. Timings vary by under 3% between runs |
| 1 | [Fast exact search](docs/phase1.md) | Brute force on SIFT1M goes from 34 to **4,308 queries/s (126x)** with SIMD, matrix multiplication and a cheaper top-k |
| 2 | [Classic approximate search](docs/phase2.md) | IVF beats the fastest exact search **9.3x** at 98% recall. k-d trees and LSH lose to brute force |
| 3 | [Graph indexes](docs/phase3.md) | HNSW at **0.055 ms** per query and 96% recall, faster than FAISS and hnswlib |
| 4 | [Compression](docs/phase4.md) | **100M vectors in 6.3 GiB**: 81% recall at 1,771 queries/s |
| 5 | [Beyond RAM](docs/phase5.md) | **0.67 ms** from SSD at 99% recall. A graph on SSD uses 12x less RAM |
| 6 | [Real-world features](docs/phase6.md) | **No recall loss** after replacing the index twice. Filter-aware search keeps 0.97+ recall. Hybrid search beats keyword and vector search alone |
| 7 | [Distributed search](docs/phase7.md) | **2.9x** throughput on 4 replicas. Hedging cuts p99 from 13 ms to **0.68 ms** |
| 8 | [Adaptive search effort](docs/phase8.md) | Query difficulty leaves **4–5x** headroom. A learned beam saves 13–18% of the work; a learned router probes up to 22% fewer partitions |

### Method reports

Each method has a one-page report on its performance, parameters, and when to use it. Headline numbers
for all of them are in the [method index](docs/methods/README.md).

| Area | Reports |
|---|---|
| Exact search | [Brute force](docs/methods/flat.md) |
| Partitions and hashing | [Inverted file (IVF)](docs/methods/ivf.md) · [k-means](docs/methods/kmeans.md) · [k-d tree](docs/methods/kdtree.md) · [LSH](docs/methods/lsh.md) |
| Graphs | [HNSW](docs/methods/hnsw.md) · [Vamana](docs/methods/vamana.md) |
| Compression | [Scalar quantization](docs/methods/scalar-quantization.md) · [Binary](docs/methods/binary-quantization.md) · [Product quantization](docs/methods/pq.md) · [OPQ](docs/methods/opq.md) · [RaBitQ](docs/methods/rabitq.md) · [IVF-PQ](docs/methods/ivfpq.md) |
| Beyond RAM | [DiskANN-style SSD graph](docs/methods/diskann.md) |
| Production features | [Filtered search](docs/methods/filtered-search.md) · [Updates](docs/methods/updates.md) · [Hybrid search](docs/methods/hybrid-search.md) · [Write-ahead log](docs/methods/wal.md) |
| Distributed search | [Sharding](docs/methods/sharding.md) · [Replication and hedging](docs/methods/replication.md) |
| Research | [Adaptive search effort](docs/methods/adaptive-effort.md) · [Learned routing](docs/methods/learned-routing.md) |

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
  adaptive.hpp       per-query search effort: query features, effort model, two-stage HNSW search
  dataset.hpp        dataset manifests, loading, cached ground truth
  bench.hpp          benchmark harness (recall, throughput, latency, memory)
src/core/          core library implementation (vs_core)
src/cli/           the vsearch command-line tool
src/wasm/          the dashboard's search engine: vs_core compiled to WebAssembly, behind a small C API
dashboard/         the dashboard site (static HTML/JS): results explorer, playground, exported data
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

The dashboard runs locally the same way it does on GitHub Pages (needs Emscripten for the engine):

```sh
scripts/build_dashboard.sh          # compile the engine to WebAssembly into dashboard/wasm/
cd dashboard && python3 -m http.server 8001    # then open http://localhost:8001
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
# per-query search effort and learned routing
./build/vsearch adaptive --dataset=glove-100 --max-queries=2000
./build/vsearch routing --dataset=sift --partitions=8,32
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
