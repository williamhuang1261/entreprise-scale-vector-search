# Vector search at an enterprise scale

This project explores the different techniques used to optimize vector search for extra large datasets.

## Problem

### Why even focus on searches

Search efficiency can be the difference between success and failure. If a user doesn't find what they wanted to shop for with the search, they might go to a competitor. If a developer doesn't find the right documentation for a project, they might need to reinvent the wheel. Unless you are trying to hide something, having an efficient search system in applications is a positive.

Some examples of positive impacts are:

- Computational: Less time needed to perform searches
- Financial: Less usage of the search engines
- Environmental: Less energy needed for searches
- Efficient usage of AI: Makes RAG, multimodal search, fraud detection and other applications better 

### What are some types of search

To solve this problem, different search methods are used, including vector search and keyword search.

Keyword search consists of mapping the content as a set of keywords. During the search, the query will be matched to the keywords, which will then return the content. The problem with keyword search is that it doesn't take semantics into consideration. If the user typed `veggies`, it won't return any content containing the word `vegetables` even though it means the same thing.

Vector search consists of mapping content as vectors (which becomes the key) using a language model. Then, during the search, the query will be represented as a vector as well, and the system will find the most similar content vector(s). Since this search method doesn't rely on the letters themselves, the user will be able to obtain results about `vegetables` when typing `veggies`.

### What is the large scale problem

As the size of datasets increases, vector search can start running into the following bottlenecks:

- A bigger dataset, means a bigger index. Since we are storing vectors as the keys, which are expensive, it can rapidly fill up any memory and/or storage
- It is unfeasible to look to compare every store vector against the stored vector (O(n))
- The use of indexes can accelerate searching, but it becomes computationally expensive to build as size increases
- What if the dataset is too big to fit on a single machine? Then we need a distributed system, thus adding complexity

## Why is it interesting to explore

Datasets will only continue to increase in size, yet searches may still be about information that was created at the beginning of the dataset. This means that the search systems must remain accurate and fast across the entire, ever-growing history of content. Thus, we must be aware of techniques that work well with millions, billions and maybe even trillions of vectors.

## How will this be explored

There are so many things to explore so a clear structure will be needed for this project

### Modularity

This project will be usable through a CLI application. Also, since there are so many things to explore, the architecture will need to be extremely modular. The layers are still to be determined

### Paths

There will 2 distinct paths to explore:

#### Vector search on 1 machine

This will allow the exploration of techniques to reduce computational cost of vector search

#### Vector search on multiple machines

This will allow the exploration of techniques to increase computational capacity efficiently for vector search.

## Project structure

```
include/vs/        public headers of the core library
  common.hpp         Matrix / MatrixView containers
  distance.hpp       metrics (l2, ip, cosine) and reference distance kernels
  index.hpp          the Index interface, parameters, registry, save/load
  flat_index.hpp     exact brute-force index: strategies, top-k collectors, fp16
  kernels.hpp        distance kernels (scalar, auto-vectorized, NEON; fp32/fp16)
  ivf_index.hpp      inverted file (IVF-Flat), per-query or grouped (GEMM) search
  kmeans.hpp         k-means (Lloyd / mini-batch) used to train IVF
  kdtree_index.hpp   k-d tree, exact or leaf-budgeted best-bin-first
  lsh_index.hpp      locality-sensitive hashing (SimHash / p-stable, multi-probe)
  hnsw_index.hpp     HNSW graph (with single-layer and k-NN-edge ablations)
  vamana_index.hpp   Vamana graph (DiskANN), RobustPrune with alpha
  quantizers.hpp     SQ, binary, PQ (8-bit and 4-bit fast-scan), OPQ, RaBitQ
  quant_index.hpp    brute force over compressed codes, optional re-ranking
  ivfpq_index.hpp    IVF-PQ with streaming builds (100M vectors in 6.3 GiB)
  stream.hpp         chunked reading of vectors from files or HTTP(S) URLs
  dataset.hpp        dataset manifests, loading, cached ground truth
  bench.hpp          benchmark harness (recall, QPS, latency, memory)
src/core/          core library implementation (vs_core)
src/cli/           the `vsearch` command-line tool
tests/             unit tests (Catch2)
scripts/           dataset download/conversion and plotting
docs/              write-ups and figures for each phase (phaseN.md)
docs/methods/      a short performance report per method
data/              datasets (git-ignored), one directory + dataset.ini each
results/           benchmark CSVs (git-ignored)
```

Every index implements one small interface (`build`, `add`, `search`, `save`/`load`) and is
registered by name, so the CLI and the benchmark harness work with any index without changes.
Parameters are passed as `key=value` strings and unknown keys are rejected, so a typo can never
silently produce a misleading benchmark.

## Getting started

Requirements: a C++20 compiler, CMake >= 3.24 and Python 3 for the dataset scripts.

```sh
# build (Release by default) and test
cmake -S . -B build -G Ninja
cmake --build build
./build/vs_tests

# datasets: python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
scripts/fetch_datasets.sh siftsmall sift glove-100 dbpedia-openai-100k
./build/vsearch generate --name=gauss-100k --kind=gaussian --n=100k --dim=128   # synthetic
./build/vsearch info

# benchmark: prints a table and appends a row per search config to results/<dataset>.csv
./build/vsearch bench --dataset=sift --index=flat --k=10 --max-queries=1000
.venv/bin/python scripts/plot.py pareto results/sift.csv --out docs/figures/sift.png
```

The flat index takes options for the experiments of Phase 1, for example
`--build=storage=fp16 --search=strategy=gemm,topk=buffer` (the fastest batch configuration) or
`--search=strategy=database --latency-threads=10` (the lowest single-query latency).
`./build/vsearch membw` measures memory bandwidth, the ceiling for streaming scans.

Approximate indexes are swept the same way, e.g.
`--index=ivf --build=nlist=1024 --search="nprobe=8|16|32,strategy=grouped"`. Every row records
recall, throughput, latency, distances computed per query and index statistics. The measured
performance of each method is summarized in [docs/methods](docs/methods/README.md).

**Runs use at most 10,000 base vectors by default.** Change it with `--max-base=N` or
`VS_MAX_BASE=N` (`all` removes the cap), for `vsearch` and for the experiment scripts alike:
`VS_MAX_BASE=100000 scripts/phase4_experiments.sh codes`. Capped runs write to
`results/n<base>-q<queries>/` and never mix with full-size results.

Datasets whose manifest has `base_url=` (e.g. `bigann-100m`) are streamed during the build instead
of loaded: `VS_MAX_BASE=all ./build/vsearch bench --dataset=bigann-100m --index=ivfpq
--build=nlist=16384,M=64 --search=nprobe=32` builds a 100M-vector index from the network.

Use `--max-base=100k` to benchmark on a prefix of a dataset: exact ground truth for that
subset is computed once and cached next to the dataset. `./build/vsearch help` lists every command.

| Dataset | Vectors | Dim | Metric | Notes |
|---|---|---|---|---|
| siftsmall | 10K | 128 | L2 | smoke tests |
| sift | 1M | 128 | L2 | the classic baseline |
| glove-100 | 1.18M | 100 | cosine | skewed word-vector distribution |
| dbpedia-openai-100k | 99K | 1536 | cosine | real OpenAI text embeddings |
| bigann-10m / bigann-100m | 10M / 100M | 128 | L2 | BIGANN (SIFT1B) prefixes, streamed from the server |
| synthetic | any | any | any | Gaussian or clustered, via `vsearch generate` |

