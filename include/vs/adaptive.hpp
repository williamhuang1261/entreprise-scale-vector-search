#pragma once

// Adaptive per-query search effort (Phase 8). Most queries are easy and a few are hard; a fixed
// beam width pays for the hard ones on every query. These types let a graph search run a cheap
// first stage, describe how the query looks (QueryFeatures), and then decide how much further
// to search.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "vs/index.hpp"

namespace vs {

/// What the first stage of a search reveals about a query. All are cheap by-products of it.
struct QueryFeatures {
    static constexpr std::size_t kCount = 9;
    static constexpr const char* kNames[kCount] = {
        "log_d1",          ///< distance to the nearest node found (log)
        "log_dk_over_d1",  ///< how far the k-th is from the first (log ratio)
        "log_dlast_over_dk",  ///< spread of the rest of the beam (log ratio)
        "lid",             ///< local intrinsic dimensionality, maximum-likelihood estimate over the beam
        "log_distances",   ///< distance computations so far (log)
        "late_improvements",  ///< share of top-k improvements made in the second half of the expansions
        "log_entry_over_d1",  ///< distance from the bottom-layer entry point to the query vs. d1 (log)
        "log2_ef",         ///< beam width searched so far
        "topk_changed",    ///< share of the top k that changed since the previous checkpoint (1 at the first)
    };
    std::array<double, kCount> v{};
};

struct AdaptiveOptions {
    std::size_t ef0 = 16;      ///< first-stage beam width
    std::size_t ef_max = 1024;
    std::size_t patience = 0;  ///< every stage: stop after this many expansions without a top-k change (0 = off)
    /// Beam width to search next, from the features so far. Unset: stop after stage 1.
    ///   one-shot (steps empty): called once after stage 1; the search widens to its answer.
    ///   progressive (steps set): called at each checkpoint; the search widens to the next step
    ///   while the answer is larger than the current width, and stops otherwise.
    std::function<std::size_t(const QueryFeatures&)> choose_ef;
    std::vector<std::size_t> steps;
    /// Tracing (to train a policy): widen through these beam widths after stage 1, recording the
    /// top k and the cumulative distance computations at each step.
    std::vector<std::size_t> trace;
};

struct AdaptiveResult {
    SearchResult result;
    std::vector<QueryFeatures> features;              ///< per query, after stage 1
    std::vector<std::vector<QueryFeatures>> trace_features;       ///< [query][step] features at each step
    std::vector<std::size_t> chosen_ef;               ///< per query, beam width of the last stage
    std::vector<std::vector<std::vector<label_t>>> trace_labels;  ///< [query][step] top-k labels
    std::vector<std::vector<std::uint64_t>> trace_cost;            ///< [query][step] distance computations
};

/// Least-squares model log2(ef needed) = w · [1, features]; small ridge for stability.
struct EffortModel {
    std::array<double, QueryFeatures::kCount + 1> w{};
    void fit(const std::vector<QueryFeatures>& x, const std::vector<double>& y, double ridge = 1e-3);
    double predict(const QueryFeatures& f) const;
};

}  // namespace vs
