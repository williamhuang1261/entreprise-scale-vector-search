#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include "vs/common.hpp"
#include "vs/distance.hpp"

namespace vs {

struct SyntheticSpec {
    std::string kind = "gaussian";  ///< "gaussian" (isotropic) or "clustered" (Gaussian mixture)
    std::size_t n = 100'000;
    std::size_t nq = 1'000;
    std::size_t dim = 128;
    std::size_t clusters = 100;     ///< clustered only
    double cluster_spread = 1.0;    ///< clustered only: std-dev of points around their center
    std::uint64_t seed = 42;
    Metric metric = Metric::L2;
};

/// Draws `rows` vectors following the spec. Queries come from the same distribution.
Matrix<float> generate_vectors(const SyntheticSpec& spec, std::size_t rows, std::uint64_t stream);

/// Generate base + queries + exact ground truth and write them as a dataset
/// directory (fbin/ibin + dataset.ini) under `data_dir/name`.
void write_synthetic_dataset(const std::filesystem::path& data_dir, const std::string& name,
                             const SyntheticSpec& spec, std::size_t gt_k, std::size_t threads);

}  // namespace vs
