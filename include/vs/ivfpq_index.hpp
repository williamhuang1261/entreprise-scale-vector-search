#pragma once

#include <memory>
#include <vector>

#include "vs/disk.hpp"
#include "vs/flat_index.hpp"
#include <mutex>
#include "vs/index.hpp"
#include "vs/quantizers.hpp"

namespace vs {

/// IVF-PQ: an inverted file whose lists store product-quantization codes of the residual
/// (vector minus its list centroid). The index for collections too large for float vectors:
/// 100M vectors with 16-byte codes take 1.6 GB plus 4-byte ids.
///
/// Supports streaming builds: train() on a sample, then add() batches.
///
/// Build parameters:
///   nlist=<auto: sqrt(n)>, M=16, nbits=8|4 (4 = fast-scan), train_size=<auto>, iterations=20,
///   pq_iterations=25, keep_raw=0, seed=1234
///   precompute_mb=256   precompute per-list distance terms if they fit in this many MB
///   raw=memory|disk     with keep_raw=1: keep the float vectors in RAM, or in a file on SSD
///                       (re-ranking then reads the candidates' sectors); raw_file=<temp file>
/// Search parameters:
///   nprobe=8, rerank=0 (re-rank rerank*k candidates exactly; needs keep_raw=1)
///   raw=disk only: io=parallel|pool|sync, cache=nocache|os (see diskann_index.hpp)
class IvfPqIndex final : public Index {
public:
    explicit IvfPqIndex(IndexConfig config);
    ~IvfPqIndex() override;
    IvfPqIndex(const IvfPqIndex&) = delete;

    std::string_view type() const override { return "ivfpq"; }
    std::size_t size() const override { return n_; }
    std::size_t memory_bytes() const override;
    std::map<std::string, double> stats() const override;

    bool supports_streaming() const override { return true; }
    void train(MatrixView<float> sample) override;
    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    void reserve(std::size_t total_rows) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    struct List {
        std::vector<std::uint8_t> codes;  // n * code_size, or fast-scan blocks for nbits=4
        std::vector<std::uint32_t> ids;
    };
    void finish_training();
    void normalize_copy(MatrixView<float> x, Matrix<float>& out) const;

    std::size_t nlist_param_, m_, nbits_, train_size_, iterations_, pq_iterations_, precompute_mb_;
    bool keep_raw_;
    std::uint64_t seed_;

    std::size_t nlist_ = 0, n_ = 0;
    Matrix<float> centroids_;
    std::unique_ptr<FlatIndex> coarse_;
    std::unique_ptr<ProductQuantizer> pq_;
    std::vector<float> precomputed_;  // nlist * M * ksub: |y|^2 + 2 <c_list, y> (empty if too large)
    std::vector<double> shares_;      // fraction of the training sample in each list
    std::vector<List> lists_;
    Matrix<float> raw_;
    double train_seconds_ = 0;

    // raw=disk: float vectors in label order in a file, re-ranking reads them from SSD
    bool raw_disk_ = false;
    std::string raw_path_;
    bool raw_temporary_ = false;
    int raw_fd_ = -1;
    mutable BlockFile raw_file_;
    mutable std::mutex raw_mutex_;
};

}  // namespace vs
