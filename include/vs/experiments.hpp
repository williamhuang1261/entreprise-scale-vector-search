#pragma once

// Experiment drivers for real-world workloads (Phase 6): filtered search, update churn,
// hybrid keyword + vector retrieval, and write-ahead-log durability cost.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "vs/dataset.hpp"

namespace vs {

/// One result row: ordered (column, value) pairs, printed as a table and appended to CSV.
using ExperimentRow = std::vector<std::pair<std::string, std::string>>;
void append_rows_csv(const std::filesystem::path& path, const std::vector<ExperimentRow>& rows);
std::string format_rows(const std::vector<ExperimentRow>& rows);

struct FilterOptions {
    std::vector<double> selectivities{0.5, 0.1, 0.01, 0.001};
    std::string mode = "random";  ///< random: random categories; near: query asks for its own region;
                                  ///< far: query asks for a random region (usually far from it)
    std::string index_type = "hnsw", build_spec, search_spec = "ef=64";
    std::size_t k = 10, threads = 0, latency_queries = 200;
    double adaptive_threshold = 0.02;  ///< adaptive strategy: brute force on matches below this selectivity
    std::uint64_t seed = 1;
};
/// Compare pre-filter (exact on matching vectors), post-filter, in-filter and adaptive strategies.
std::vector<ExperimentRow> run_filter_experiment(const Dataset& ds, const FilterOptions& o);

struct ChurnOptions {
    std::string index_type = "vamana", build_spec, search_spec = "ef=64";
    double initial_fraction = 0.5, churn_fraction = 0.1;
    std::size_t rounds = 10, consolidate_every = 1, k = 10, threads = 0;
    bool compare_rebuild = true;
    std::uint64_t seed = 1;
};
/// Rounds of deleting and inserting churn_fraction of the live vectors; recall against the exact
/// neighbors of the current live set after each round, compared with a fresh rebuild.
std::vector<ExperimentRow> run_churn_experiment(const Dataset& ds, const ChurnOptions& o);

struct HybridOptions {
    std::string index_type = "flat", build_spec, search_spec;
    std::size_t depth = 100, threads = 0;  ///< candidates taken from each retriever before fusion
    std::vector<double> weights{0.3, 0.5, 0.7};  ///< linear fusion: weight of the vector score
};
/// BM25, vector search, RRF and linear fusion, scored against relevance judgments (nDCG@10, ...).
/// Needs a dataset with docs=, text_queries= and qrels= in its dataset.ini (scripts/prepare_beir.py).
std::vector<ExperimentRow> run_hybrid_experiment(const std::filesystem::path& data_dir, const std::string& name,
                                                 Dataset& ds, const HybridOptions& o);

struct WalBenchOptions {
    std::size_t records = 2000, dim = 128;
    std::vector<std::string> modes{"none", "fsync", "fullfsync"};
    std::vector<std::size_t> groups{1, 10, 100};
    std::string path = "data/wal-bench.tmp";
};
/// Append single-vector insert records under each sync mode and group-commit size.
std::vector<ExperimentRow> run_wal_benchmark(const WalBenchOptions& o);

struct ClusterOptions {
    std::string index_type = "hnsw", build_spec, search_spec = "ef=64";
    std::vector<std::size_t> shard_counts{1, 2, 4, 8};
    std::size_t k = 10;
    std::size_t clients = 0;     ///< closed-loop client threads for throughput runs (0 = 4 per server, up to 48)
    double duration_s = 2.0;     ///< length of each throughput run
    double straggler_prob = 0.01, straggler_ms = 10;  ///< tail experiment
    std::filesystem::path exe;   ///< the vsearch binary, started as shard servers
    std::filesystem::path work_dir = "data/cluster-tmp";
    std::uint64_t seed = 1;
};
/// Experiments on a local cluster of shard-server processes:
///   sharding  random vs. cluster (k-means) sharding: recall, shards per query, load balance
///   shardk    results fetched per shard vs. global recall, with a probability model
///   scaling   closed-loop throughput vs. replicas and shards
///   tail      tail latency with injected stragglers, with and without hedged requests
///   failover  a server is killed mid-run, with and without a replica
std::vector<ExperimentRow> run_cluster_experiment(const Dataset& ds, const std::string& experiment, const ClusterOptions& o);

}  // namespace vs
