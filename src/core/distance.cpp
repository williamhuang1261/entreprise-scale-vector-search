#include "vs/distance.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace vs {

Metric parse_metric(std::string_view name) {
    std::string lower(name);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    if (lower == "l2" || lower == "euclidean") return Metric::L2;
    if (lower == "ip" || lower == "inner_product" || lower == "dot") return Metric::InnerProduct;
    if (lower == "cosine" || lower == "angular") return Metric::Cosine;
    throw std::invalid_argument("unknown metric '" + std::string(name) + "' (expected l2, ip or cosine)");
}

std::string_view to_string(Metric metric) {
    switch (metric) {
        case Metric::L2: return "l2";
        case Metric::InnerProduct: return "ip";
        case Metric::Cosine: return "cosine";
    }
    return "unknown";
}

void normalize(float* v, std::size_t dim) {
    const float norm = std::sqrt(dot(v, v, dim));
    if (norm == 0.0f) return;
    const float inv = 1.0f / norm;
    for (std::size_t i = 0; i < dim; ++i) v[i] *= inv;
}

void normalize_rows(Matrix<float>& m) {
    for (std::size_t i = 0; i < m.rows(); ++i) normalize(m.row(i), m.dim());
}

}  // namespace vs
