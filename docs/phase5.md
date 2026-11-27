# Phase 5: Beyond RAM

This phase moves vector search onto the SSD. Searching a graph stored on SSD costs about **1.5 ms
at 0.99 recall**, against 0.02 ms in RAM, while using **12x less RAM**. The main lesson is about
what drives that cost. **On SSD, latency follows the number of sequential round trips, not the
number of reads.** IVF-PQ with its float vectors on SSD issues all of its re-ranking reads in one
round trip. That makes it twice as fast as the SSD-resident graph at the same recall, even though
it reads more.

| SIFT, 10,000 vectors, 1 thread | Recall@10 | Median latency | SSD reads | Round trips | RAM per vector |
|---|---|---|---|---|---|
| In-memory graph (Vamana) | 0.988 | 0.019 ms | 0 | 0 | 644 B |
| SSD graph (DiskANN-style), ef=32 | 0.990 | 1.5 ms | 37 | 12.8 | 57 B |
| IVF-PQ, vectors on SSD, re-rank 5·k | 0.991 | **0.67 ms** | 50 | **1** | about 20 B (codes and ids) |

> **Measuring the SSD at 10,000 vectors.** Runs use the project's default of 10,000 base vectors. An
> index that small would normally sit in the operating system's file cache, so a naive benchmark would
> measure RAM. Disk indexes here bypass the file cache (`F_NOCACHE` on macOS) for reads, and their
> files are also written without caching. Every read reaches the SSD, as it would for a dataset larger
> than RAM. With the cache allowed (`cache=os`), the same index answers in 0.08 ms instead of 2.5 ms.

Machine: Apple M4 (4P + 6E), 16 GB, internal Apple SSD. All runs use k=10 and 1000 queries.
Latency is one query at a time on one thread. Per-method reports are
[diskann.md](methods/diskann.md) and [ivfpq.md](methods/ivfpq.md).

## The memory hierarchy

![Memory hierarchy](figures/phase5-hierarchy.png)

| Level | Latency | Notes |
|---|---|---|
| L1 cache (up to 128 KiB) | about 1 ns | |
| L2 cache (up to 8 MiB) | about 5 ns | |
| System-level cache (16 MiB) | about 17 ns | |
| DRAM | about 95 ns | |
| SSD, 4 KB random read | **about 70–80 µs** | 11,000 reads/s at queue depth 1 |
| SSD at queue depth 32–64 | 110–220 µs | about 260,000 reads/s (1.1 GB/s) |

An SSD read is about 800 times a DRAM access. The SSD only delivers its throughput when many reads
are in flight, and each read then takes longer. Every design choice below trades these two facts
against each other.

## What was built

| Component | Notes |
|---|---|
| `BlockFile` (`disk.hpp`) | Positioned reads, optional cache bypass, read counters, batched reads that run in parallel (Grand Central Dispatch, or a pool of spinning I/O threads), mmap |
| `vsearch memlat`, `vsearch iobench` | Pointer-chasing latency by working-set size; SSD random-read IOPS and latency by queue depth |
| `diskann` index | PQ codes in RAM for navigation. Each node's full vector and neighbor list on SSD in 4 KB sectors. Beam search reads the sectors of the `beam` best candidates per round trip and ranks results with exact distances. Node layouts `id`, `bfs`, `pack` and `cluster`. An optional RAM cache of nodes near the entry point. I/O modes `parallel`, `pool`, `sync` and `mmap` |
| IVF-PQ `raw=disk` | Float vectors in a file instead of RAM. Re-ranking reads all candidates' sectors in one batch |
| Harness | Every result row now records reads, KB read and round trips per query |
| Vamana fixes | Connectivity repair and multiple entry points (see below) |

## Graph search from SSD

![DiskANN latency](figures/phase5-diskann.png)

| Dataset | ef | Recall@10 | Reads/query | Round trips | p50 latency | RAM / SSD bytes per vector |
|---|---|---|---|---|---|---|
| SIFT | 32 | 0.990 | 37 | 12.8 | 1.5 ms | 57 / 683 |
| SIFT | 64 | 0.998 | 56 | 20.3 | 2.5 ms | 57 / 683 |
| GloVe | 128 | 0.934 | 101 | 34.4 | 4.0 ms | 47 / 585 |
| DBpedia (1536-d) | 32 | 0.959 | 45 | 12.6 | 2.1 ms | 553 / 8,192 |

- **Recall matches the in-memory graph** at the same ef, because every visited node is re-ranked with its exact
  vector, which the record already contains.
- **Latency is about round trips × 110–120 µs.** At ef=32 on SIFT that is 12.8 × 0.12 ms ≈ 1.5 ms, which is
  what was measured.
- **One read at a time (`sync`) is 1.4–1.8x slower.** Parallel reads overlap within a round trip.
- **The spinning I/O pool did not beat Grand Central Dispatch.** Thread wake-up was not the bottleneck. The
  slowest read in each batch was.

### Beam width: round trips against reads

![Beam width](figures/phase5-beam.png)

| beam | Reads | Round trips | Time per round trip | p50 |
|---|---|---|---|---|
| 1 | 50.7 | 50.7 | 60 µs | 3.0 ms |
| 4 | 56.6 | 20.3 | 123 µs | 2.5 ms |
| 8 | 64.3 | 12.4 | 212 µs | 2.6 ms |
| 16 | 80.2 | 8.6 | 470 µs | 4.0 ms |

A wider beam cuts round trips, but each round trip waits for the slowest of more reads, and the
search reads more nodes it did not need. **4–8 is the sweet spot on this SSD.**

### Layout, caching and entry points (SIFT, ef=64, beam=4)

| Change | Reads/query | p50 | Effect |
|---|---|---|---|
| Node order on disk: original ids | 75.0 | 3.04 ms | baseline (6 nodes per sector) |
| ... breadth-first from the medoid | 63.9 | 2.87 ms | −15% reads |
| ... each node packed with its neighbors | 56.8 | 2.60 ms | −24% reads |
| ... k-means order (nearby vectors share sectors) | **53.4** | **2.31 ms** | −29% reads, −24% latency |
| RAM cache of the 2,500 nodes nearest the medoid (25%) | 35.3 | 1.63 ms | −37% reads |
| 64 entry points instead of 1 (ef=32) | 28.1 | 1.23 ms | −24% reads, −29% latency, recall 0.990 → 0.986 |

- **A good layout only saves reads within a query.** A sector read earlier in the same search is reused when
  another node in it is expanded. Round trips do not change (about 20), so the gain comes from smaller batches.
- **Grouping nearby vectors beats grouping graph neighbors.** The search expands nodes that are close to the
  query, and those are close to each other.
- **The node cache helps most per byte near the entry point,** where every search passes.

## One round trip beats many

![Approaches](figures/phase5-approaches.png)

| SIFT | Recall@10 | Reads | Round trips | p50 (parallel) | p50 (one at a time) |
|---|---|---|---|---|---|
| IVF-PQ nprobe=32, re-rank 2·k | 0.900 | 20 | 1 | 0.50 ms | 1.2 ms |
| IVF-PQ nprobe=32, re-rank 5·k | 0.991 | 50 | 1 | 0.67 ms | 2.9 ms |
| IVF-PQ nprobe=32, re-rank 10·k | 0.999 | 100 | 1 | 1.04 ms | 11.6 ms |
| DiskANN, ef=32 | 0.990 | 37 | 12.8 | 1.5 ms | 2.3 ms |

IVF-PQ finds its candidates from codes in RAM, then reads all of them at once. Its latency is
**one** SSD round trip plus the time for the slowest of R·k parallel reads. A graph must read a node to
learn where to go next, so its reads are inherently sequential. The trade-off is throughput:
100 reads per query saturate the SSD at about 2,500 queries/s (≈ 250,000 reads/s, the SSD's measured
maximum). This is also the answer to Phase 4's open question. At 100M, IVF-PQ codes in RAM plus
vectors on SSD would lift recall from 0.84 toward 0.99, for about one millisecond per query.

On GloVe, the harder dataset, the IVF-PQ route also leads: 0.931 recall at 1.1 ms, against
DiskANN's 0.934 at 4.0 ms.

## A weakness of Vamana, fixed

While testing the disk index on clustered synthetic data, Vamana's graph turned out to split into
**islands**. On 128-dimensional data with 40 well-separated clusters, only **3%** of nodes were
reachable from the medoid, and recall was 0.02. In high dimensions every cluster-mate looks equally
"diverse" to the pruning rule, so each node's 32 edge slots fill with cluster-mates and every edge
between clusters is dropped. A larger α does not help. HNSW, on the same data, kept 99% reachable,
because its upper layers carry long-range links.

Two fixes were added to the Vamana graph, and so to the SSD graph too:
- **Connectivity repair** (`repair=1`, default). After the build, each unreachable part is linked from its
  nearest reachable node, preferring nodes with a free edge slot. Reachability goes back to 100%, but recall only
  reaches 0.08: reachable is not the same as navigable.
- **Multiple entry points** (`entries=E`). These are the nodes nearest to k-means centroids, scored from RAM before
  the search starts. On the clustered data, recall goes from 0.02 to **0.94** with 64 entry points. On SIFT, 32 entry
  points give the same recall with 21% fewer distance computations in memory, and 29% lower latency from SSD.

Repair is on by default and changes nothing on datasets that were already connected. Entry points
stay at 1 by default (classic Vamana).

## Caveats

- **The first configuration after writing an index file had p99 spikes** of 12–22 ms (median unaffected). That
  points to the SSD flushing the freshly written file. Later configurations show 3–5 ms tails.
- **`io=mmap` reported 0 page faults in reads,** because the file had just been read through the cache. Its
  0.04 ms latency is a warm-cache number. A cold mmap measurement needs the OS cache purged, which requires
  administrator rights.
- **Throughput under 10 query threads** competes with the I/O threads for the same cores. Latency numbers are the
  primary result here.

## Next steps

- **Billion scale.** RAM per vector for the SSD graph is about M + 8 bytes (PQ code, disk position, cache order).
  1B vectors with 32-byte codes would need about 40 GB of RAM, so a 16 GB machine needs 8-byte codes or IVF-PQ
  codes with a smaller footprint. With round trips as the cost model, the estimate is about 120 µs × round trips.
- **Phase 6 (real-world features):** inserts into the SSD layout (a small in-memory delta index merged
  periodically), and filtered search on disk.
- **Phase 8:** choose the number of round trips per query adaptively, stopping early on easy queries.

## Reproduce

```sh
scripts/phase5_experiments.sh all              # 10,000-vector default, about 6 minutes
.venv/bin/python scripts/phase5_figures.py > results/n10000-qall/phase5-tables.md
```
