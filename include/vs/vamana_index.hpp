#pragma once

#include <memory>
#include <span>
#include <vector>

#include "vs/index.hpp"

namespace vs {
namespace detail {
class VisitedPool;
class VisitedSet;
class LockStripes;
struct GraphSpace;
}  // namespace detail

/// Vamana graph (DiskANN, Subramanya et al. 2019): a single-layer graph with at most R
/// edges per node, searched from the dataset medoid. Built by refining a random graph:
/// each node searches for itself and keeps a pruned set of the nodes it visited.
/// RobustPrune with alpha > 1 keeps some long edges, which shortens search paths.
///
/// Build parameters:
///   R=32           maximum degree
///   L=100          beam width while building
///   alpha=1.2      pruning slack for the final pass (the first pass uses 1.0)
///   passes=2, seed=7
///   entries=1      search entry points: the medoid plus the nodes nearest to entries-1 k-means
///                  centroids (more entry points start searches in the right region of clustered data)
///   repair=1       after pruning, link any part of the graph the medoid cannot reach (well-separated
///                  clusters can otherwise become unreachable islands)
/// Search parameters:
///   ef=64          beam width (raised to k when smaller)
///   filter_mode=in|post, max_visits=0   filtered search (see hnsw_index.hpp)
///
/// Updates: add() inserts incrementally (each new node searches the graph and links in),
/// remove() marks tombstones, consolidate() reconnects the graph around deleted nodes.
class VamanaIndex final : public Index {
public:
    explicit VamanaIndex(IndexConfig config);
    ~VamanaIndex() override;

    std::string_view type() const override { return "vamana"; }
    std::size_t size() const override { return n_; }
    std::size_t memory_bytes() const override;

    /// Graph access for derived layouts (e.g. the SSD-resident DiskANN index).
    std::uint32_t medoid() const { return medoid_; }
    const std::vector<std::uint32_t>& entries() const { return entries_; }
    std::size_t max_degree() const { return r_; }
    std::span<const std::uint32_t> neighbors(std::uint32_t node) const { return {links(node) + 1, links(node)[0]}; }
    const Matrix<float>& vectors() const { return data_; }  ///< normalized for cosine
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

    bool supports_filters() const override { return true; }
    bool supports_deletes() const override { return true; }
    /// Tombstones; consolidate() then reconnects the graph around them (FreshDiskANN).
    void remove(const std::vector<label_t>& labels) override;
    void consolidate() override;
    std::size_t live_size() const override { return n_ - deleted_count_; }

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    std::uint32_t* links(std::uint32_t node) { return graph_.data() + static_cast<std::size_t>(node) * (r_ + 1); }
    const std::uint32_t* links(std::uint32_t node) const { return graph_.data() + static_cast<std::size_t>(node) * (r_ + 1); }
    detail::GraphSpace space() const;
    struct UpdateScratch;  // defined in vamana_index.cpp
    void build_graph();
    void update_node(std::uint32_t node, float alpha, detail::VisitedSet& visited, UpdateScratch& scratch);
    std::size_t repair_connectivity();

    std::size_t r_, l_, passes_;
    float alpha_;
    std::uint64_t seed_;

    std::size_t n_ = 0;
    Matrix<float> data_;
    std::vector<std::uint32_t> graph_;  // n * (R + 1): count, then edges
    std::uint32_t medoid_ = 0;
    double build_passes_seconds_ = 0;
    bool repair_ = true;
    std::size_t entries_param_ = 1;
    std::vector<std::uint32_t> entries_;  // search entry points: the medoid, then k-means representatives
    std::vector<char> deleted_;           // tombstones
    std::size_t deleted_count_ = 0, consolidated_ = 0;
    std::size_t repaired_ = 0;

    std::unique_ptr<detail::LockStripes> locks_;
    std::unique_ptr<detail::VisitedPool> visited_;
};

}  // namespace vs
