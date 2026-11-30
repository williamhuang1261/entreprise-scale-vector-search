#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "vs/adaptive.hpp"
#include "vs/index.hpp"

namespace vs {
namespace detail {
class VisitedPool;
class VisitedSet;
class LockStripes;
struct GraphSpace;
}  // namespace detail

/// Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016).
/// Every vector is a node of the bottom layer; each node also appears in higher,
/// sparser layers with probability 1/M per level. A query descends greedily through
/// the upper layers, then runs a beam search of width `ef` on the bottom layer.
///
/// Build parameters:
///   M=16                   edges per node in upper layers (2*M in the bottom layer)
///   ef_construction=200    beam width while inserting
///   heuristic=1            1: diverse neighbors (HNSW heuristic); 0: plain nearest neighbors
///   hierarchy=1            0: single layer (a "flat" navigable small world, for ablation)
///   seed=100
/// Search parameters:
///   ef=64                  beam width (raised to k when smaller)
///   filter_mode=in|post    with a filter (or deletions): in = traverse all nodes, return only
///                          matching ones; post = ordinary search, then drop non-matching results
///   max_visits=0           in-filter: stop after this many distance computations (0 = no limit)
///   patience=0             stop once the top k has not changed for this many expansions (0 = off)
class HnswIndex final : public Index {
public:
    explicit HnswIndex(IndexConfig config);
    ~HnswIndex() override;

    std::string_view type() const override { return "hnsw"; }
    std::size_t size() const override { return n_; }
    std::size_t memory_bytes() const override;
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

    /// Two-stage search with a per-query beam width (see adaptive.hpp). No filters or deletions.
    AdaptiveResult search_adaptive(MatrixView<float> queries, std::size_t k, const AdaptiveOptions& options,
                                   std::size_t threads = 0) const;

    bool supports_filters() const override { return true; }
    bool supports_deletes() const override { return true; }
    /// Tombstones: deleted nodes keep routing searches but are never returned.
    void remove(const std::vector<label_t>& labels) override;
    std::size_t live_size() const override { return n_ - deleted_count_; }

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    std::uint32_t* links(std::uint32_t node, int level);
    const std::uint32_t* links(std::uint32_t node, int level) const;
    std::size_t max_degree(int level) const { return level == 0 ? m0_ : m_; }
    void insert(std::uint32_t node, detail::VisitedSet& visited);
    void insert_range(std::size_t begin, std::size_t end);
    void assign_levels(std::size_t begin, std::size_t end);
    detail::GraphSpace space() const;
    /// Greedy descent through the upper layers: the bottom-layer entry point and its distance.
    std::uint32_t descend(const detail::GraphSpace& s, const float* q, std::uint64_t& count, float& entry_dist) const;

    // parameters
    std::size_t m_, m0_, ef_construction_;
    bool heuristic_, hierarchy_;
    std::uint64_t seed_;

    // graph
    std::size_t n_ = 0;
    Matrix<float> data_;
    std::vector<std::uint8_t> levels_;
    std::vector<std::uint32_t> level0_;               // n * (m0 + 1): count, then edges
    std::vector<std::vector<std::uint32_t>> upper_;   // per node: levels * (m + 1)
    std::uint32_t entry_ = 0;
    int max_level_ = -1;
    std::vector<char> deleted_;
    std::size_t deleted_count_ = 0;

    std::unique_ptr<detail::LockStripes> locks_;
    std::mutex global_;
    std::unique_ptr<detail::VisitedPool> visited_;
};

}  // namespace vs
