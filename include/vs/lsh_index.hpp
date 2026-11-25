#pragma once

#include <vector>

#include "vs/index.hpp"

namespace vs {

/// Locality-sensitive hashing. Each of `tables` hash tables concatenates `bits`
/// hash functions; vectors that collide with the query in any table become
/// candidates and are re-ranked exactly.
///
/// Build:
///   family=simhash|pstable   simhash: sign of random projections (cosine);
///                            pstable: floor((a.x + b) / w) with Gaussian a (L2).
///                            Default: pstable for l2, simhash otherwise.
///   tables=8, bits=16 (at most 64)
///   w_factor=4               pstable bucket width = w_factor x median nearest-neighbor distance
///   seed=42
/// Search:
///   probes=0                 extra buckets per table (query-directed multi-probe)
///   prefetch=1               prefetch candidate rows ahead of the distance loop (0 = off)
///   topk=buffer|heap
class LshIndex final : public Index {
public:
    explicit LshIndex(IndexConfig config);

    std::string_view type() const override { return "lsh"; }
    std::size_t size() const override { return data_.rows(); }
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
    struct Table {
        std::vector<std::uint64_t> keys;     // distinct bucket keys, sorted
        std::vector<std::uint32_t> offsets;  // bucket b holds ids[offsets[b] .. offsets[b+1])
        std::vector<std::uint32_t> ids;
    };

    void make_hashes();
    void estimate_width();
    void index_all();
    std::uint64_t key_of(const float* proj, std::size_t table) const;
    void probe_keys(const float* proj, std::size_t table, std::size_t probes, std::vector<std::uint64_t>& out) const;

    bool simhash_;
    std::size_t tables_, bits_;
    double w_factor_;
    std::uint64_t seed_;
    float w_ = 1.0f;

    Matrix<float> data_;         // normalized for cosine
    Matrix<float> projections_;  // (tables * bits) x dim
    std::vector<float> offsets_; // pstable offsets b, tables * bits
    std::vector<Table> index_;
};

}  // namespace vs
