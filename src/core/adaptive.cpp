#include "vs/adaptive.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace vs {

void EffortModel::fit(const std::vector<QueryFeatures>& x, const std::vector<double>& y, double ridge) {
    constexpr std::size_t p = QueryFeatures::kCount + 1;
    if (x.size() != y.size() || x.empty()) throw std::invalid_argument("EffortModel::fit: need one target per sample");
    // Standardize features so one ridge strength suits all of them, then solve (X'X + λI) w = X'y.
    std::array<double, p> mean{}, scale{};
    mean[0] = 0;
    scale[0] = 1;
    for (std::size_t j = 1; j < p; ++j) {
        double m = 0, s = 0;
        for (const auto& f : x) m += f.v[j - 1];
        m /= static_cast<double>(x.size());
        for (const auto& f : x) s += (f.v[j - 1] - m) * (f.v[j - 1] - m);
        mean[j] = m;
        scale[j] = std::sqrt(s / static_cast<double>(x.size())) + 1e-12;
    }
    auto row = [&](const QueryFeatures& f, std::size_t j) { return j == 0 ? 1.0 : (f.v[j - 1] - mean[j]) / scale[j]; };
    std::array<std::array<double, p + 1>, p> a{};
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t r = 0; r < p; ++r) {
            const double xr = row(x[i], r);
            for (std::size_t c = 0; c < p; ++c) a[r][c] += xr * row(x[i], c);
            a[r][p] += xr * y[i];
        }
    for (std::size_t r = 1; r < p; ++r) a[r][r] += ridge * static_cast<double>(x.size());
    // Gaussian elimination with partial pivoting.
    for (std::size_t c = 0; c < p; ++c) {
        std::size_t piv = c;
        for (std::size_t r = c + 1; r < p; ++r)
            if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
        std::swap(a[c], a[piv]);
        if (std::abs(a[c][c]) < 1e-12) continue;
        for (std::size_t r = 0; r < p; ++r) {
            if (r == c) continue;
            const double f = a[r][c] / a[c][c];
            for (std::size_t cc = c; cc <= p; ++cc) a[r][cc] -= f * a[c][cc];
        }
    }
    std::array<double, p> ws{};
    for (std::size_t j = 0; j < p; ++j) ws[j] = std::abs(a[j][j]) < 1e-12 ? 0 : a[j][p] / a[j][j];
    // Fold the standardization back into raw-feature weights.
    w[0] = ws[0];
    for (std::size_t j = 1; j < p; ++j) {
        w[j] = ws[j] / scale[j];
        w[0] -= ws[j] * mean[j] / scale[j];
    }
}

double EffortModel::predict(const QueryFeatures& f) const {
    double y = w[0];
    for (std::size_t j = 0; j < QueryFeatures::kCount; ++j) y += w[j + 1] * f.v[j];
    return y;
}

}  // namespace vs
