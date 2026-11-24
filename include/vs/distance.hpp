#pragma once

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

#include "vs/common.hpp"

namespace vs {

/// Similarity metric. Internally every metric is turned into a distance where
/// *smaller is better*: L2 uses squared Euclidean distance, inner product and
/// cosine use the negated dot product (cosine on normalized vectors).
enum class Metric { L2, InnerProduct, Cosine };

Metric parse_metric(std::string_view name);
std::string_view to_string(Metric metric);

// Scalar reference kernels. Phase 1 replaces these with SIMD versions; keep
// these as the ground truth they are tested against.
inline float l2_sqr(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

inline float distance(Metric metric, const float* a, const float* b, std::size_t dim) {
    return metric == Metric::L2 ? l2_sqr(a, b, dim) : -dot(a, b, dim);
}

/// Scale a vector to unit L2 norm. Zero vectors are left unchanged.
void normalize(float* v, std::size_t dim);

/// Normalize every row in place.
void normalize_rows(Matrix<float>& m);

}  // namespace vs
