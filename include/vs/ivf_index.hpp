#pragma once

#include <memory>
#include <vector>

#include "vs/flat_index.hpp"
#include "vs/index.hpp"
#include "vs/kernels.hpp"

namespace vs {

/// Inverted-file index (IVF-Flat). k-means partitions the base set into `nlist`
/// clusters; a query scans only the `nprobe` clusters whose centroids are nearest.
///
/// Build parameters:
///   nlist=<auto: sqrt(n)>    number of clusters (inverted lists)
///   train_size=<auto: 64 * nlist>  k-means training sample
///   iterations=20, init=random|kmeans++, minibatch=0|1, seed=1234
///   storage=fp32|fp16
///
/// Search parameters:
///   nprobe=8                 lists scanned per query
///   strategy=query|grouped   query: each query scans its lists (NEON)
///                            grouped: queries probing the same list share one GEMM
///   topk=buffer|heap, kernel=neon|autovec|scalar (query strategy and small groups)
///   gemm_min=8               grouped: smallest group that uses GEMM
class IvfIndex final : public Index {
public:
    explicit IvfIndex(IndexConfig config);
    ~IvfIndex() override;

    std::string_view type() const override { return "ivf"; }
    std::size_t size() const override { return rows_; }
    std::size_t memory_bytes() const override;
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

    bool supports_filters() const override { return true; }
    bool supports_deletes() const override { return true; }
    void remove(const std::vector<label_t>& labels) override;
    std::size_t live_size() const override { return rows_ - deleted_count_; }

    std::size_t nlist() const { return nlist_; }
    std::size_t list_size(std::size_t list) const { return offsets_[list + 1] - offsets_[list]; }

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    void train_clusters(MatrixView<float> base);
    void insert(MatrixView<float> vectors);  // vectors already normalized for cosine
    void make_quantizer();

    // build parameters
    std::size_t nlist_param_, train_size_, iterations_;
    std::string init_;
    bool minibatch_;
    std::uint64_t seed_;
    Storage storage_;

    // state
    std::size_t nlist_ = 0, rows_ = 0;
    Matrix<float> centroids_;
    std::unique_ptr<FlatIndex> quantizer_;
    std::vector<std::size_t> offsets_;  // list l holds rows [offsets_[l], offsets_[l+1])
    std::vector<label_t> ids_;          // original label of each stored row
    Matrix<float> f32_;
    std::vector<half_t> f16_;
    std::vector<float> norms_;          // squared norm of each stored row (grouped L2)
    std::vector<char> deleted_;         // tombstones by label
    std::size_t deleted_count_ = 0;
    double train_seconds_ = 0, train_objective_ = 0;
    std::size_t train_points_ = 0;
};

}  // namespace vs
