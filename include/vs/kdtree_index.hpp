#pragma once

#include <vector>

#include "vs/index.hpp"

namespace vs {

/// k-d tree: recursively split on the dimension with the widest spread, at the median.
/// Search visits leaves best-first by a lower bound on their distance (the gap to
/// the splitting planes on the way), so with no leaf budget it is exact.
///
/// Build:  leaf_size=16
/// Search: max_leaves=0 (0 = exact; otherwise stop after this many leaves)
/// Metrics: l2, cosine (vectors normalized, searched by L2). Inner product is not supported.
class KdTreeIndex final : public Index {
public:
    explicit KdTreeIndex(IndexConfig config);

    std::string_view type() const override { return "kdtree"; }
    std::size_t size() const override { return data_.rows(); }
    std::size_t memory_bytes() const override;
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

    struct Node {
        float split = 0;
        std::uint32_t dim = 0;
        std::uint32_t left = 0, right = 0;  // children, or kLeaf
        std::uint32_t begin = 0, end = 0;   // rows covered
    };
    static constexpr std::uint32_t kLeaf = 0xffffffffu;

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    std::uint32_t build_node(const Matrix<float>& src, std::vector<std::uint32_t>& perm, std::uint32_t begin,
                             std::uint32_t end, std::size_t depth);

    std::size_t leaf_size_;
    Matrix<float> data_;          // rows in leaf order
    std::vector<label_t> ids_;    // original label of each row
    std::vector<Node> nodes_;     // nodes_[0] is the root
    std::size_t depth_ = 0, leaves_ = 0;
};

}  // namespace vs
