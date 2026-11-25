#pragma once

// Vector quantizers: compress a float vector into a short code and estimate squared L2
// distances from a float query to codes, without decompressing them.
//
//   sq8 / sq4   scalar quantization, 8 or 4 bits per dimension (per-dimension min/max)
//   bin         1 bit per dimension: the sign of (x - mean); distance = Hamming
//   pq          product quantization: M sub-vectors, each replaced by one of 2^nbits
//               centroids; distances from per-query lookup tables (ADC)
//   opq         pq after a learned rotation that balances the variance across sub-vectors
//   rabitq      RaBitQ: random rotation + 1 bit per dimension + 2 correction floats,
//               an unbiased estimator of the inner product (Gao & Long, 2024)
//
// All distances are squared L2 (cosine data is normalized by the index first).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vs/common.hpp"
#include "vs/io.hpp"
#include "vs/params.hpp"

namespace vs {

/// Per-query state that estimates distances to codes.
class QueryScorer {
public:
    virtual ~QueryScorer() = default;
    /// Estimated squared L2 distance for n consecutive codes of code_size() bytes each.
    virtual void distances(const std::uint8_t* codes, std::size_t n, float* out) const = 0;
};

class Quantizer {
public:
    explicit Quantizer(std::size_t dim) : dim_(dim) {}
    virtual ~Quantizer() = default;

    virtual std::string name() const = 0;
    virtual std::size_t code_size() const = 0;  ///< bytes per vector
    virtual void train(MatrixView<float> sample, std::size_t threads) = 0;
    virtual void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const = 0;
    virtual void decode(const std::uint8_t* code, float* out) const = 0;
    virtual std::unique_ptr<QueryScorer> scorer(const float* query) const = 0;
    virtual void save(BinaryWriter& out) const = 0;
    virtual void load(BinaryReader& in) = 0;

    std::size_t dim() const { return dim_; }

protected:
    std::size_t dim_;
};

/// kind: sq8, sq4, bin, pq, opq, rabitq. Reads its own parameters from `params`:
///   pq/opq: M (sub-quantizers, must divide dim), nbits=8|4, iterations=25, seed
///   opq:    opq_iters=8
///   rabitq: seed
std::unique_ptr<Quantizer> make_quantizer(const std::string& kind, std::size_t dim, const Params& params);

// ---- product quantizer, exposed for IVF-PQ and fast-scan ------------------------------

class ProductQuantizer final : public Quantizer {
public:
    ProductQuantizer(std::size_t dim, std::size_t m, std::size_t nbits, std::size_t iterations, std::uint64_t seed);

    std::string name() const override { return "pq"; }
    std::size_t code_size() const override { return nbits_ == 8 ? m_ : (m_ + 1) / 2; }
    void train(MatrixView<float> sample, std::size_t threads) override;
    void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const override;
    void decode(const std::uint8_t* code, float* out) const override;
    std::unique_ptr<QueryScorer> scorer(const float* query) const override;
    void save(BinaryWriter& out) const override;
    void load(BinaryReader& in) override;

    std::size_t m() const { return m_; }
    std::size_t nbits() const { return nbits_; }
    std::size_t ksub() const { return std::size_t{1} << nbits_; }
    std::size_t dsub() const { return dsub_; }
    /// Sub-code j of a code (handles 4-bit packing).
    std::uint8_t subcode(const std::uint8_t* code, std::size_t j) const {
        return nbits_ == 8 ? code[j] : static_cast<std::uint8_t>((code[j / 2] >> (4 * (j % 2))) & 0xF);
    }
    /// Lookup table for a query: table[j * ksub + c] = |q_j - centroid_{j,c}|^2.
    void compute_table(const float* query, float* table) const;
    const float* centroids(std::size_t j) const { return centroids_.data() + j * ksub() * dsub_; }

private:
    std::size_t m_, nbits_, dsub_, iterations_;
    std::uint64_t seed_;
    std::vector<float> centroids_;  // m * ksub * dsub
};

// ---- 4-bit fast-scan (codes in SIMD-friendly blocks of 32 vectors) ---------------------

/// Layout: block b, sub-quantizer j occupies 16 bytes; byte i holds vector (32b + i)'s
/// code in its low nibble and vector (32b + 16 + i)'s in its high nibble. A table lookup
/// instruction (vqtbl1q_u8) then scores 16 vectors per sub-quantizer at once.
namespace fastscan {
inline std::size_t block_bytes(std::size_t m) { return m * 16; }
inline std::size_t blocks_for(std::size_t n) { return (n + 31) / 32; }
/// Write the 4-bit code of vector `index` (m nibble values) into a block array.
void put(std::uint8_t* blocks, std::size_t m, std::size_t index, const std::uint8_t* nibbles);
/// Quantize a float table (m x 16) to uint8 so that est = bias + scale * sum(lut8).
void quantize_table(const float* table, std::size_t m, std::uint8_t* lut8, float& bias, float& scale);
/// uint16 sums of lut8 over the m sub-codes, for every vector of `nblocks` blocks (32 per block).
void scan(const std::uint8_t* blocks, std::size_t nblocks, std::size_t m, const std::uint8_t* lut8, std::uint16_t* out);
}  // namespace fastscan

}  // namespace vs
