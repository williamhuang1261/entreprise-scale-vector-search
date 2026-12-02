#include "vs/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vs {

std::vector<double> recall_per_query(const SearchResult& result, const Matrix<std::int32_t>& groundtruth, std::size_t k) {
    if (k == 0) throw std::invalid_argument("recall_at_k: k must be > 0");
    if (result.k < k) throw std::invalid_argument("recall_at_k: result has only " + std::to_string(result.k) + " neighbors per query");
    if (groundtruth.dim() < k)
        throw std::invalid_argument("recall_at_k: ground truth has only " + std::to_string(groundtruth.dim()) + " neighbors per query");
    if (groundtruth.rows() < result.nq) throw std::invalid_argument("recall_at_k: ground truth has fewer rows than queries");

    std::vector<double> out(result.nq);
    std::vector<label_t> found(k), truth(k);
    for (std::size_t q = 0; q < result.nq; ++q) {
        std::copy_n(result.labels_row(q), k, found.begin());
        const std::int32_t* gt = groundtruth.row(q);
        for (std::size_t i = 0; i < k; ++i) truth[i] = gt[i];
        std::sort(found.begin(), found.end());
        std::sort(truth.begin(), truth.end());
        // Count matches; -1 (missing result) never matches a valid label.
        std::size_t i = 0, j = 0, hits = 0;
        while (i < k && j < k) {
            if (found[i] < truth[j]) ++i;
            else if (truth[j] < found[i]) ++j;
            else { ++hits; ++i; ++j; }
        }
        out[q] = static_cast<double>(hits) / static_cast<double>(k);
    }
    return out;
}

double recall_at_k(const SearchResult& result, const Matrix<std::int32_t>& groundtruth, std::size_t k) {
    const auto per_query = recall_per_query(result, groundtruth, k);
    if (per_query.empty()) return 0.0;
    return std::accumulate(per_query.begin(), per_query.end(), 0.0) / static_cast<double>(per_query.size());
}

double query_recall(const label_t* found, std::size_t n, const std::int32_t* truth, std::size_t k) {
    if (k == 0) return 0.0;
    std::size_t hits = 0;
    for (std::size_t j = 0; j < k; ++j)
        if (truth[j] >= 0 && std::find(found, found + n, static_cast<label_t>(truth[j])) != found + n) ++hits;
    return static_cast<double>(hits) / static_cast<double>(k);
}

double quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

LatencyStats latency_stats(std::vector<double> seconds) {
    LatencyStats s;
    if (seconds.empty()) return s;
    std::sort(seconds.begin(), seconds.end());
    s.mean_ms = 1e3 * std::accumulate(seconds.begin(), seconds.end(), 0.0) / static_cast<double>(seconds.size());
    s.p50_ms = 1e3 * quantile(seconds, 0.50);
    s.p95_ms = 1e3 * quantile(seconds, 0.95);
    s.p99_ms = 1e3 * quantile(seconds, 0.99);
    s.max_ms = 1e3 * seconds.back();
    return s;
}

MeanStd mean_std(const std::vector<double>& values) {
    MeanStd r;
    if (values.empty()) return r;
    r.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
    if (values.size() > 1) {
        double ss = 0;
        for (double v : values) ss += (v - r.mean) * (v - r.mean);
        r.stddev = std::sqrt(ss / static_cast<double>(values.size() - 1));  // sample std-dev
    }
    return r;
}

}  // namespace vs
