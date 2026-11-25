#pragma once

#include <memory>
#include <vector>

#include "vs/index.hpp"
#include "vs/quantizers.hpp"

namespace vs {

/// Brute-force search over compressed codes, optionally re-ranking the best candidates
/// with the full vectors.
///
/// Build parameters:
///   q=sq8|sq4|bin|pq|opq|rabitq   quantizer (pq with nbits=4 uses the 4-bit fast-scan layout)
///   M, nbits, iterations, opq_iters, seed   quantizer parameters (see quantizers.hpp)
///   train_size=65536               training sample
///   keep_raw=1                     keep the float vectors for re-ranking (0 = codes only)
/// Search parameters:
///   rerank=0                       re-rank the best rerank*k candidates exactly (needs keep_raw)
class QuantIndex final : public Index {
public:
    explicit QuantIndex(IndexConfig config);
    ~QuantIndex() override;

    std::string_view type() const override { return "quant"; }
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
    bool fastscan() const;
    void append_codes(MatrixView<float> normalized);

    std::string kind_;
    std::size_t train_size_;
    bool keep_raw_;
    std::unique_ptr<Quantizer> quantizer_;

    std::size_t n_ = 0;
    std::vector<std::uint8_t> codes_;   // n * code_size (all quantizers except fast-scan)
    std::vector<std::uint8_t> blocks_;  // fast-scan layout (pq, nbits=4)
    Matrix<float> raw_;                 // normalized float vectors, if keep_raw
    double train_seconds_ = 0;
};

}  // namespace vs
