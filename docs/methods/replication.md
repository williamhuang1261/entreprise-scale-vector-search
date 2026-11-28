# Replication, hedged requests and failover

`Coordinator` in `cluster.hpp`. Each shard can have several replicas, identical server processes.
The coordinator rotates requests over them. With `hedge_after_us` set, a shard that has not answered
in time gets a backup request on another replica, and the first answer wins. When a connection dies,
the pending request is retried on another replica.

Results are on SIFT at n=10,000, with HNSW (ef=64) and one search core per server.

| Replicas (1 shard) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Queries/s | 17,634 | 34,013 | 51,236 | 54,499 |
| p99 | 0.46 ms | 0.72 ms | 1.10 ms | 2.47 ms |

Replication scales almost linearly (1.93x at 2) until the machine runs out of performance cores (4)
and CPU. At 8 servers, the workload needs 0.137 ms of CPU per query, which caps 10 cores at 72,800 QPS.

**Hedging.** The setup is 8 shards × 2 replicas, with 1% of requests delayed 10 ms.

| Hedge after | p50 | p99 | p99.9 | Extra requests |
|---|---|---|---|---|
| off | 0.38 ms | 13.0 ms | 13.2 ms | 0 |
| 0.5 ms | 0.16 ms | **0.68 ms** | 0.71 ms | 0.97% |
| 2 ms | 0.18 ms | 2.64 ms | 2.69 ms | 0.95% |

**Failover.** With 4 shards, a server is killed mid-run. Without a replica, recall falls from 0.993
to 0.762, and every answer is flagged partial. With 2 replicas, there is 1 retry in 1,000 queries,
recall is 0.995, and latency does not change.

## Guidance

- Replicate for throughput and availability: each replica adds one server's worth of throughput.
- Fan-out turns rare stragglers into common ones: 1 − (1 − p)^S of queries wait for at least one.
  Set the hedge delay just above a shard's normal p95. The tail then becomes about the hedge delay,
  for about p extra requests.
- Two replicas turn a crash into a single retry. Without them, report partial results instead of
  silently returning them.

Details are in [Phase 7](../phase7.md). The data is in `results/n10000-qall/phase7-{scaling,tail,failover}.csv`.
