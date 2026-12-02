#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vs/common.hpp"
#include "vs/index.hpp"

namespace vs {

/// k-recall@k: mean over queries of |top-k returned ∩ top-k exact| / k.
/// Requires result.k >= k and groundtruth.dim() >= k.
double recall_at_k(const SearchResult& result, const Matrix<std::int32_t>& groundtruth, std::size_t k);
/// Recall of one query: the share of the first k true neighbors that appear among the `n` found
/// labels. Missing results (-1) never count.
double query_recall(const label_t* found, std::size_t n, const std::int32_t* truth, std::size_t k);
/// The same, per query: entry q is |top-k returned ∩ top-k exact| / k for query q.
std::vector<double> recall_per_query(const SearchResult& result, const Matrix<std::int32_t>& groundtruth, std::size_t k);

struct LatencyStats {
    double mean_ms = 0, p50_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0;
};

/// Summary of per-query latencies given in seconds.
LatencyStats latency_stats(std::vector<double> seconds);

/// Value at quantile q in [0, 1] using linear interpolation. `sorted` must be ascending.
double quantile(const std::vector<double>& sorted, double q);

struct MeanStd {
    double mean = 0, stddev = 0;
};
MeanStd mean_std(const std::vector<double>& values);

}  // namespace vs
