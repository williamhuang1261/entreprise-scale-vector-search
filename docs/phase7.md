# Phase 7: Distributed search

When one machine can no longer hold the data or keep up with the queries, the index is split into
**shards** on several machines, and each shard is **replicated** on more than one. A **coordinator**
sends each query to the shards (scatter), and merges their top-k lists into one (gather). This
phase builds that system and measures what each choice costs. The shards are separate processes on
one machine, talking over TCP.

- **Replication scales throughput; sharding a small index does not.** HNSW throughput goes from
  17,600 to **51,200 queries/s with 4 replicas** (2.9x). With random sharding, every query visits
  every shard, and a graph search over an eighth of the data costs far more than an eighth of a
  search over all of it. So throughput *falls* (17,500 → 10,800 queries/s at 8 shards).
- **Fetching k from every shard is wasteful.** With 8 random shards, fetching the top **4** from
  each gives 0.995 recall@10. A simple probability model predicts this to within 0.004. With shards
  built by k-means, neighbors concentrate in one shard, and every shard must return the full k.
- **Routing to one shard is cheap but loses recall and creates hot spots.** With k-means shards,
  sending each query only to its nearest shard does 5x less work than asking all 8 (SIFT), but recall
  falls to 0.84 (0.59 on GloVe). The busiest shard receives **48% of all queries**, which caps
  throughput.
- **Hedged requests remove the straggler tail.** When 1% of requests are delayed 10 ms, a query
  over 8 shards hits at least one delay 7.7% of the time, and p99 is 13 ms. Sending a backup
  request to the other replica after 0.5 ms brings **p99 to 0.68 ms**, at the cost of 1% more
  requests.
- **A replica makes a crash invisible.** Killing a server with no replica loses a quarter of the
  data, and recall falls to 0.76. With a second replica, the coordinator retries once and nothing
  else changes.

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB. Runs use the default cap of 10,000
base vectors and 1,000 queries, with k=10. Each shard server is a separate process that runs at most
one search at a time, standing in for a one-core machine. The per-method reports are
[sharding.md](methods/sharding.md) and [replication.md](methods/replication.md).

> **Reading these numbers.** All the servers share one laptop, so the experiments measure the
> *design*, not a data center. Shards of 1,250–10,000 vectors make each search very cheap (about
> 0.05 ms), so networking and coordination are a large part of every query. A real deployment has
> much larger shards. Where the machine itself is the limit (its 4 performance cores, or CPU
> saturation), the text says so.

## What was built

| Component | Notes |
|---|---|
| Protocol (`cluster.hpp`) | Length-prefixed binary messages over TCP with request ids, so one connection carries many requests in flight. Operations: search, info, set faults, shutdown |
| `ShardServer`, `vsearch serve` | Loads one shard's vectors and global ids, builds any index type, and serves searches from a worker pool. `cores` caps concurrent searches. Fault injection: a fixed delay, plus a random "straggler" delay with a given probability |
| `Coordinator` | Routes a query to every shard, or with k-means centroids to the `probe` nearest shards. It requests `shard_k` results from each, merges them, and rotates over replicas. It supports hedged requests after `hedge_after_us`, and retries on another replica when a connection dies. Responses are matched by id, so late answers are ignored |
| `LocalCluster` | Writes each shard to disk and starts one `vsearch serve` process per replica. It can kill a server (SIGKILL) and reads each server's CPU time |
| `vsearch cluster` | Experiments: `sharding`, `shardk`, `scaling`, `tail`, `failover` |

## How many results to fetch per shard

![Per-shard k](figures/phase7-shardk.png)

Each of 8 shards searches exactly here (brute force), so any recall loss comes from the merge alone.

| Results per shard (k') | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|
| Random sharding, SIFT | 0.586 | 0.876 | 0.975 | **0.995** | 0.999 | 1 |
| Model: Σᵢ P(Binomial(i−1, 1/8) < k') / 10 | 0.590 | 0.878 | 0.974 | 0.996 | 1.000 | 1 |
| Cluster sharding, SIFT | 0.163 | 0.298 | 0.418 | 0.525 | 0.623 | 1 |

With random sharding, the i-th global neighbor is found if fewer than k' of the i − 1 closer
neighbors landed on its shard. Each of them lands there with probability 1/S. The model needs no
data, and it matches GloVe as closely as SIFT. With 8 shards, k' = 4 instead of 10 moves 60% fewer
results over the network. With k-means shards, the neighbors are concentrated in one shard by
design, so k' must equal k.

## Sharding: random vs. by region

Random sharding gives perfectly balanced shards, and every query asks all of them. Cluster
sharding trains k-means with one centroid per shard, gives each shard one region, and routes each
query to its `probe` nearest regions.

| SIFT, HNSW ef=64 | Shards asked | Recall@10 | Distance computations | Size imbalance (max / mean) | Busiest shard's load (vs. mean) |
|---|---|---|---|---|---|
| 1 shard | 1 | 0.989 | 718 | 1.00 | 1.00 |
| 8 random shards | 8 | 0.992 | 3,105 | 1.00 | 1.00 |
| 8 cluster shards, probe 1 | 1 | 0.837 | 571 | **3.92** | **3.79** |
| 8 cluster shards, probe 2 | 2 | 0.934 | 987 | 3.92 | 1.90 |
| 8 cluster shards, probe 4 | 4 | 0.985 | 1,863 | 3.92 | 1.68 |

On GloVe, 8 cluster shards with probe 1 reach only 0.586 recall, and probe 4 reaches 0.896, while
random shards give 0.987. GloVe's neighbors are spread across regions, as in the IVF results of
Phase 2.

What the numbers show:

- **Random sharding multiplies the work of a graph index.** HNSW's cost grows roughly with the log of
  the shard size, so 8 shards of 1,250 vectors cost 4.3 times the distance computations of one
  10,000-vector graph. That work buys lower latency only when a shard is large enough for its search
  time to dominate the networking.
- **Cluster sharding is IVF at the cluster level.** It has the same trade-off between probes and
  recall, plus a new problem: regions are unequal. One SIFT region holds 3.9 times the average
  number of vectors, and it receives 3.8 times the average share of queries.

## Throughput: where scaling stops

![Scaling](figures/phase7-scaling.png)

The setup is a closed loop: 4 client threads per server send queries back to back. Each row is
3 seconds of measurement after a warm-up.

| Layout | Servers | Queries/s | p50 | p99 | Recall@10 | Bound that applies |
|---|---|---|---|---|---|---|
| HNSW, 1 server | 1 | 17,634 | 0.22 ms | 0.46 ms | 0.991 | one search core: 20,180 |
| HNSW, 2 replicas | 2 | 34,013 | 0.21 ms | 0.72 ms | 0.991 | 2 cores: 39,097 |
| HNSW, 4 replicas | 4 | **51,236** | 0.25 ms | 1.10 ms | 0.993 | 4 performance cores |
| HNSW, 8 replicas | 8 | 54,499 | 0.33 ms | 2.47 ms | 0.994 | whole machine: 72,781 |
| HNSW, 8 random shards | 8 | 10,767 | 0.62 ms | 34 ms | 0.990 | 8x the work per query |
| HNSW, 8 cluster shards, probe 1 | 8 | 36,611 | 0.12 ms | 4.6 ms | 0.842 | busiest shard: 47,348 |
| Brute force, 1 server | 1 | 6,245 | 0.63 ms | 0.76 ms | 1 | one search core: 6,556 |
| Brute force, 2 replicas | 2 | 12,426 | 0.62 ms | 1.48 ms | 1 | 2 cores: 13,048 |
| Brute force, 8 replicas | 8 | 10,759 | 2.1 ms | 14.5 ms | 1 | efficiency cores, 3.6x slower |

Each server reports its search time and its CPU time, and the client process measures its own.
Dividing gives several upper bounds on throughput, and the measured throughput sits under the
tightest one:

- **Search cores.** One server can do at most 1 / (search time) queries per second, and it reaches
  87% of that. Two replicas double it (1.93x).
- **The machine.** With 8 replicas, the search, networking and coordination of each query take
  0.137 ms of CPU in total. 10 cores could then serve 72,800 queries/s, and the measured throughput
  is 75% of that. Search is only 0.076 ms of the 0.137 ms. Receiving and sending the messages
  costs 0.034 ms on the server and 0.027 ms on the client: **RPC overhead is 45% of the CPU for a
  shard this small.**
- **Core types.** The M4 has 4 performance cores. A fifth busy server lands on an efficiency core,
  where an HNSW query takes 0.074 ms instead of 0.046 ms, and a brute-force scan takes 0.53 ms
  instead of 0.15 ms. That is why HNSW replication bends after 4 servers and brute-force replication
  stops after 2 (its servers also compete for cache and memory bandwidth).
- **The busiest shard.** With cluster shards and probe 1, one shard receives 47.6% of all queries,
  and it saturates while the others idle.
- **Work per query.** With 8 random shards, each query costs the servers nearly 9 times the CPU of
  one 10,000-vector search (0.59 ms vs. 0.068 ms), so throughput falls as shards are added.

The near-linear part of the curve is real: each replica adds a full server's throughput, as long as
it gets a performance core of its own. On separate machines, that is what replication does with no
ceiling other than the coordinator. Sharding, by contrast, pays off for **capacity** (more data
than one machine holds) and for **latency** on shards large enough that search dominates the
networking. It does not pay off for throughput on a small index.

The p99 of 34 ms with 8 random shards is the laptop, not the design. 32 client threads and 8
servers, each needed by every query, oversubscribe 10 cores, and threads then wait for the
operating system's 10 ms time slices.

## Tail latency and hedged requests

![Tail latency](figures/phase7-tail.png)

Each shard has 2 replicas, and each request is delayed 10 ms with probability 1%. Queries run one
at a time, 5,000 per row.

| Setup | p50 | p95 | p99 | p99.9 | Extra requests |
|---|---|---|---|---|---|
| 1 shard, no delays | 0.087 ms | 0.112 ms | 0.141 ms | 0.201 ms | 0 |
| 1 shard, 1% delayed | 0.092 ms | 0.170 ms | **11.6 ms** | 12.8 ms | 0 |
| 8 shards, no delays | 0.160 ms | 0.200 ms | 0.229 ms | 0.279 ms | 0 |
| 8 shards, 1% delayed | 0.383 ms | **12.7 ms** | 13.0 ms | 13.2 ms | 0 |
| 8 shards, 1% delayed, hedge after 0.5 ms | **0.157 ms** | 0.668 ms | **0.679 ms** | 0.708 ms | 0.97% |
| 8 shards, 1% delayed, hedge after 2 ms | 0.179 ms | 2.55 ms | 2.64 ms | 2.69 ms | 0.95% |

What the numbers show:

- **Fan-out amplifies the tail.** A query waits for its slowest shard. With 8 shards,
  1 − 0.99⁸ = 7.7% of queries hit a delay, so a 1-in-100 event at each shard becomes the p95 of the
  whole system. With 100 shards it would be the median.
- **Hedging makes the tail the hedge delay.** After `hedge_after` without an answer, the coordinator
  asks the shard's other replica and takes whichever answers first. The p99 becomes the hedge delay
  plus one search. Only the requests that were already late are duplicated, which is under 1% here.
  The hedge delay should sit just above the normal p95 of a shard.
- **What hedging cannot fix.** If both replicas are slow at once, the request still waits. That is the
  remaining 12.7 ms maximum.

The higher p50 with stragglers and no hedging (0.38 ms) comes from the laptop's power management.
During the 10 ms waits the CPU idles and slows down, and the next queries pay for it. With a
background load keeping the CPU busy, the p50 returned to its usual value (0.17 ms).

## Failures

A server is killed (SIGKILL) between two batches of 1,000 queries. The cluster has 4 shards.

| Replicas | Phase | Recall@10 | Queries with partial results | Retries | p99 |
|---|---|---|---|---|---|
| 1 | healthy | 0.993 | 0% | 0 | 0.14 ms |
| 1 | after the crash | **0.762** | 100% | 0 | 0.10 ms |
| 2 | healthy | 0.994 | 0% | 0 | 0.13 ms |
| 2 | after the crash | **0.995** | 0% | **1** | 0.13 ms |

- **Without a replica, a crash silently loses data.** The coordinator still answers, but a quarter
  of the vectors are gone, so recall drops to 0.76. Each response says how many shards failed, so a
  caller can choose to retry or report a degraded answer.
- **With a replica, the crash is invisible.** The first request to the dead server fails, and the
  coordinator retries it on the other replica and stops using the dead one. One retry in 1,000
  queries, with no change in latency.

## Not covered here

Two questions from distributed systems are left for later work. One is **rebalancing**: moving a
region between shards as data grows, without downtime. The write-ahead log of
[Phase 6](phase6.md) is the natural building block. The other is **consistency between
replicas** after updates. Search tolerates some staleness, but the guarantees still have to be stated.

## Reproduce

```sh
scripts/phase7_experiments.sh all   # about 2 minutes; starts and stops the shard servers itself
.venv/bin/python scripts/phase7_figures.py
```

Results are written to `results/n10000-qall/phase7-*.csv`.
