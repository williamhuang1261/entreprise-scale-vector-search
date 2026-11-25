#include "vs/kdtree_index.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

#include "vs/kernels.hpp"
#include "vs/parallel.hpp"
#include "vs/topk.hpp"

namespace vs {

KdTreeIndex::KdTreeIndex(IndexConfig config) : Index(std::move(config)) {
    if (metric() == Metric::InnerProduct) throw std::invalid_argument("kdtree: inner product is not supported");
    leaf_size_ = std::max<std::size_t>(1, config_.params.get_size("leaf_size", 16));
    config_.params.require_all_used("kdtree build");
}

std::size_t KdTreeIndex::memory_bytes() const {
    return data_.bytes() + ids_.size() * sizeof(label_t) + nodes_.size() * sizeof(Node);
}

std::map<std::string, double> KdTreeIndex::stats() const {
    return {{"depth", static_cast<double>(depth_)}, {"leaves", static_cast<double>(leaves_)},
            {"leaf_size", static_cast<double>(leaf_size_)}};
}

std::uint32_t KdTreeIndex::build_node(const Matrix<float>& src, std::vector<std::uint32_t>& perm, std::uint32_t begin,
                                      std::uint32_t end, std::size_t depth) {
    const auto id = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back({0, 0, kLeaf, kLeaf, begin, end});
    depth_ = std::max(depth_, depth);
    if (end - begin <= leaf_size_) {
        ++leaves_;
        return id;
    }
    // Split on the dimension with the largest range.
    const std::size_t d = dim();
    std::vector<float> lo(d, std::numeric_limits<float>::infinity()), hi(d, -std::numeric_limits<float>::infinity());
    for (std::uint32_t i = begin; i < end; ++i) {
        const float* x = src.row(perm[i]);
        for (std::size_t j = 0; j < d; ++j) {
            lo[j] = std::min(lo[j], x[j]);
            hi[j] = std::max(hi[j], x[j]);
        }
    }
    std::size_t best = 0;
    for (std::size_t j = 1; j < d; ++j)
        if (hi[j] - lo[j] > hi[best] - lo[best]) best = j;
    if (hi[best] - lo[best] <= 0) {  // all points identical
        ++leaves_;
        return id;
    }
    const std::uint32_t mid = begin + (end - begin) / 2;
    std::nth_element(perm.begin() + begin, perm.begin() + mid, perm.begin() + end,
                     [&](std::uint32_t a, std::uint32_t b) { return src.row(a)[best] < src.row(b)[best]; });
    const float split = src.row(perm[mid])[best];
    const std::uint32_t left = build_node(src, perm, begin, mid, depth + 1);
    const std::uint32_t right = build_node(src, perm, mid, end, depth + 1);
    nodes_[id].split = split;
    nodes_[id].dim = static_cast<std::uint32_t>(best);
    nodes_[id].left = left;
    nodes_[id].right = right;
    return id;
}

void KdTreeIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void KdTreeIndex::build_owned(Matrix<float>&& base_in) {
    Matrix<float> src = std::move(base_in);
    check_dim(src.dim(), "kdtree build");
    if (src.rows() >= kLeaf) throw std::invalid_argument("kdtree: too many vectors");
    if (metric() == Metric::Cosine) normalize_rows(src);
    nodes_.clear();
    depth_ = leaves_ = 0;
    std::vector<std::uint32_t> perm(src.rows());
    std::iota(perm.begin(), perm.end(), 0u);
    if (!perm.empty()) build_node(src, perm, 0, static_cast<std::uint32_t>(perm.size()), 0);
    // Store rows in leaf order so each leaf is one contiguous scan.
    data_ = Matrix<float>(src.rows(), src.dim());
    ids_.resize(src.rows());
    for (std::size_t i = 0; i < perm.size(); ++i) {
        std::copy_n(src.row(perm[i]), src.dim(), data_.row(i));
        ids_[i] = perm[i];
    }
}

void KdTreeIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "kdtree add");
    // A static k-d tree has no cheap insert; rebuild over old + new rows in label order.
    Matrix<float> all(size() + vectors.rows, dim());
    for (std::size_t i = 0; i < size(); ++i) std::copy_n(data_.row(i), dim(), all.row(static_cast<std::size_t>(ids_[i])));
    std::copy_n(vectors.data, vectors.rows * vectors.dim, all.row(size()));
    build_owned(std::move(all));
}

SearchResult KdTreeIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t max_leaves = sp.params.get_size("max_leaves", 0);
    sp.params.require_all_used("kdtree search");
    check_dim(queries.dim, "kdtree search");
    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || nodes_.empty()) return result;

    const std::size_t d = dim();
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0};
    parallel_chunks(queries.rows, sp.threads, 4, [&](std::size_t begin, std::size_t end) {
        TopK top(k);
        std::vector<float> qn(d);
        using Entry = std::pair<float, std::uint32_t>;  // (lower bound, node)
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> frontier;
        std::uint64_t local = 0;
        for (std::size_t q = begin; q < end; ++q) {
            const float* query = queries.row(q);
            if (cosine) {
                std::copy_n(query, d, qn.begin());
                normalize(qn.data(), d);
                query = qn.data();
            }
            frontier = {};
            frontier.push({0.0f, 0u});
            std::size_t leaves = 0;
            while (!frontier.empty()) {
                const auto [bound, start] = frontier.top();
                frontier.pop();
                if (bound >= top.threshold()) break;  // nothing left can improve the result: exact
                if (max_leaves != 0 && leaves >= max_leaves) break;
                // Descend to the nearer leaf, deferring the far side of each split.
                std::uint32_t node = start;
                while (nodes_[node].left != kLeaf) {
                    const Node& n = nodes_[node];
                    const float diff = query[n.dim] - n.split;
                    const std::uint32_t near = diff < 0 ? n.left : n.right;
                    const std::uint32_t far = diff < 0 ? n.right : n.left;
                    // The far side is at least |diff| away along one axis: a valid lower bound.
                    frontier.push({std::max(bound, diff * diff), far});
                    node = near;
                }
                const Node& leaf = nodes_[node];
                for (std::uint32_t i = leaf.begin; i < leaf.end; ++i)
                    top.push(kernels::distance<kBestKernel, true>(query, data_.row(i), d), ids_[i]);
                local += leaf.end - leaf.begin;
                ++leaves;
            }
            top.write_sorted(result.distances_row(q), result.labels_row(q));
            if (cosine) {  // report -cos like the other indexes: |q - x|^2 = 2 - 2 cos
                float* dist = result.distances_row(q);
                for (std::size_t j = 0; j < k; ++j)
                    if (result.labels_row(q)[j] >= 0) dist[j] = dist[j] / 2 - 1;
            }
        }
        ndis += local;
    });
    result.distance_computations = ndis.load();
    return result;
}

void KdTreeIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(data_.rows()));
    out.array(data_.data(), data_.rows() * dim());
    out.array(ids_.data(), ids_.size());
    out.pod(static_cast<std::uint64_t>(nodes_.size()));
    out.array(nodes_.data(), nodes_.size());
    out.pod(static_cast<std::uint64_t>(depth_));
    out.pod(static_cast<std::uint64_t>(leaves_));
}

void KdTreeIndex::load_payload(BinaryReader& in) {
    const auto rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    data_ = Matrix<float>(rows, dim());
    in.array(data_.data(), rows * dim());
    ids_.resize(rows);
    in.array(ids_.data(), rows);
    nodes_.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(nodes_.data(), nodes_.size());
    depth_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    leaves_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
}

}  // namespace vs
