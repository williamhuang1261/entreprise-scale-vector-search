#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vs/dataset.hpp"
#include "vs/index.hpp"
#include "vs/metrics.hpp"

namespace vs {

struct BenchOptions {
    std::string index_type = "flat";
    std::string build_spec;             ///< "key=value,..." build parameters
    std::string search_spec;            ///< sweep spec, e.g. "nprobe=1|4|16"
    std::size_t k = 10;
    std::size_t threads = 0;            ///< build + throughput threads, 0 = all
    std::size_t repeats = 3;            ///< timed throughput runs per search config
    std::size_t warmup = 1;             ///< untimed runs before timing (first one gives recall)
    std::size_t latency_queries = 1000; ///< one-at-a-time queries, 0 = skip
    std::size_t latency_threads = 1;    ///< threads per latency query (strategy=database uses them)
    bool release_base = false;          ///< move the base vectors into the index (no copy; empties dataset.base)
    std::string qos = "default";        ///< macOS QoS class for the benchmark threads
    std::optional<std::filesystem::path> save_index;  ///< also measure on-disk size
    std::filesystem::path index_file;   ///< if set, load this index instead of building
    std::filesystem::path per_query;    ///< if set, append per-query recall@k and distance counts here
    std::size_t stream_train = 1'000'000;  ///< streamed builds: train on the first this many rows
    std::size_t stream_chunk = 1'000'000;  ///< streamed builds: rows per add() batch
};

/// One row of results: one index build x one search configuration.
struct BenchRow {
    std::string timestamp, git_commit, cpu, qos;
    std::string dataset, metric, index_type, build_params, search_params;
    std::size_t n = 0, dim = 0, nq = 0, k = 0, threads = 0, latency_threads = 1, repeats = 0;
    double build_seconds = 0;
    std::size_t index_bytes = 0, disk_bytes = 0, rss_bytes = 0, peak_rss_bytes = 0;
    std::map<std::size_t, double> recall;  ///< recall@r for r in {1, 10, 100} with r <= k
    double distances_per_query = 0;  ///< distance computations per query (index work)
    double reads_per_query = 0;      ///< storage reads per query (disk indexes)
    double read_kb_per_query = 0;    ///< storage KB read per query
    double rounds_per_query = 0;     ///< sequential I/O round trips per query
    std::string index_stats;         ///< "key=value;..." from Index::stats()
    double qps_mean = 0, qps_std = 0;
    std::vector<double> qps_runs;
    LatencyStats latency;
};

/// Build (or load) the index once, then measure every search configuration.
/// With options.release_base the base vectors are moved into the index.
std::vector<BenchRow> run_benchmark(Dataset& dataset, const BenchOptions& options, bool verbose = true);

/// Append rows to a CSV file, writing the header when the file is new.
void append_csv(const std::filesystem::path& path, const std::vector<BenchRow>& rows);
/// Append rows as JSON Lines.
void append_jsonl(const std::filesystem::path& path, const std::vector<BenchRow>& rows);
/// Human-readable table for the terminal.
std::string format_table(const std::vector<BenchRow>& rows);

}  // namespace vs
