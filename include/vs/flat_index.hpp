#pragma once

#include <vector>

#include "vs/index.hpp"
#include "vs/kernels.hpp"

namespace vs {

/// Exact brute-force search: compares each query against every stored vector.
///
/// Build parameters:
///   storage=fp32|fp16        fp16 halves memory and bandwidth; distances are computed in fp32
///
/// Search parameters:
///   strategy=query|database|blocked|gemm   (default query)
///     query     threads split the queries; each query streams the whole base set
///     database  threads split the base set for every query, then merge (lowest latency)
///     blocked   query blocks x base blocks, so each base block is reused from cache
///     gemm      like blocked, but dot products come from a BLAS matrix multiply
///   kernel=scalar|autovec|neon             distance kernel (not used by gemm)
///   topk=heap|buffer|select                top-k collector (select: query/database only)
///   qblock=64, dblock=<auto>               block sizes for blocked/gemm
///   blas=single|multi                      gemm only: let BLAS spawn its own threads
class FlatIndex final : public Index {
public:
    explicit FlatIndex(IndexConfig config);

    std::string_view type() const override { return "flat"; }
    std::size_t size() const override { return rows_; }
    std::size_t memory_bytes() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

    bool supports_filters() const override { return true; }
    bool supports_deletes() const override { return true; }
    void remove(const std::vector<label_t>& labels) override;
    std::size_t live_size() const override { return rows_ - deleted_count_; }

    Storage storage() const { return storage_; }

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    void clear();
    void compute_norms(std::size_t first);

    Storage storage_ = Storage::F32;
    std::size_t rows_ = 0;
    Matrix<float> f32_;           // storage=fp32
    std::vector<half_t> f16_;     // storage=fp16, rows_ * dim values
    std::vector<float> norms_;    // squared L2 norm of each stored vector (gemm L2)
    std::vector<char> deleted_;   // tombstones
    std::size_t deleted_count_ = 0;
};

}  // namespace vs
