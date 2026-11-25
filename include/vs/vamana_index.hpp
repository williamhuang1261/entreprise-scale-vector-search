#pragma once

#include <memory>
#include <vector>

#include "vs/index.hpp"

namespace vs {
namespace detail {
class VisitedPool;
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
/// Search parameters:
///   ef=64          beam width (raised to k when smaller)
class VamanaIndex final : public Index {
public:
    explicit VamanaIndex(IndexConfig config);
    ~VamanaIndex() override;

    std::string_view type() const override { return "vamana"; }
    std::size_t size() const override { return n_; }
    std::size_t memory_bytes() const override;
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    std::uint32_t* links(std::uint32_t node) { return graph_.data() + static_cast<std::size_t>(node) * (r_ + 1); }
    const std::uint32_t* links(std::uint32_t node) const { return graph_.data() + static_cast<std::size_t>(node) * (r_ + 1); }
    detail::GraphSpace space() const;
    void build_graph();

    std::size_t r_, l_, passes_;
    float alpha_;
    std::uint64_t seed_;

    std::size_t n_ = 0;
    Matrix<float> data_;
    std::vector<std::uint32_t> graph_;  // n * (R + 1): count, then edges
    std::uint32_t medoid_ = 0;
    double build_passes_seconds_ = 0;

    std::unique_ptr<detail::LockStripes> locks_;
    std::unique_ptr<detail::VisitedPool> visited_;
};

}  // namespace vs
