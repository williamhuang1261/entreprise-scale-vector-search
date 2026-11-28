# Sharding and scatter-gather

`vsearch serve`, `vsearch cluster`, and `Coordinator` in `cluster.hpp`. The index is split into
shards, each served by its own process. The coordinator sends a query to the shards, asks each for
its top k', and merges the lists by distance.

- **Random sharding**: a balanced random split, and every query asks every shard.
- **Cluster sharding**: k-means with one centroid per shard. Each query asks its `probe` nearest
  shards.

Results are on SIFT at n=10,000 with 8 shards, HNSW (ef=64) per shard, and k=10.

| Layout | Shards asked | Recall@10 | Distances/query | Busiest shard's load | Throughput (8 servers) |
|---|---|---|---|---|---|
| 1 shard (reference) | 1 | 0.989 | 718 | – | 17,634 QPS on 1 server |
| Random | 8 | 0.992 | 3,105 | 1.0x | 10,767 QPS |
| Cluster, probe 1 | 1 | 0.837 | 571 | 3.8x | 36,611 QPS |
| Cluster, probe 4 | 4 | 0.985 | 1,863 | 1.7x | – |

GloVe with cluster sharding: 0.586 (probe 1) and 0.896 (probe 4), against 0.987 for random.

**Results per shard (k').** With random sharding, recall after merging is
Σᵢ P(Binomial(i − 1, 1/S) < k') / k. With 8 shards that is 0.995 at k' = 4, within 0.004 of the
measurement on SIFT and GloVe. Cluster sharding concentrates neighbors in one shard, so it needs
k' = k.

## Guidance

| Question | Answer |
|---|---|
| How many results per shard? | For random shards, use the binomial model: k' ≈ 0.4·k is enough with 8 shards. For cluster shards, k' = k |
| Random or cluster sharding? | Random for recall and balance. Cluster only with probe ≥ 2–4, and with a plan for hot shards: SIFT's busiest region holds 3.9x the mean |
| Does sharding raise throughput? | Not for a graph index whose shards are small: total work grows 4.3x with 8 shards. Shard for capacity, or for latency when a shard search costs much more than the round trip. Replicate for throughput ([replication.md](replication.md)) |
| Networking cost | About 0.04 ms per round trip on loopback, and 45% of the CPU when a shard search takes only 0.05–0.08 ms |

Details are in [Phase 7](../phase7.md). The data is in `results/n10000-qall/phase7-{sharding,shardk,scaling}.csv`.
