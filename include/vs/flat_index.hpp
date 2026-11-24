#pragma once

#include "vs/index.hpp"

namespace vs {

/// Exact brute-force search: compares each query against every stored vector.
/// It is the correctness baseline and the ground-truth generator. Phase 1 makes it fast.
class FlatIndex final : public Index {
public:
    explicit FlatIndex(IndexConfig config);

    std::string_view type() const override { return "flat"; }
    std::size_t size() const override { return data_.rows(); }
    std::size_t memory_bytes() const override { return data_.bytes(); }

    void build(MatrixView<float> base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    Matrix<float> data_;
};

}  // namespace vs
