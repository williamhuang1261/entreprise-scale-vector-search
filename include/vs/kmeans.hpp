#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vs/common.hpp"

namespace vs {

struct KMeansOptions {
    std::size_t k = 0;
    std::size_t iterations = 20;     ///< Lloyd iterations, or mini-batch steps
    std::size_t max_points = 0;      ///< train on a random sample of this many rows (0 = all)
    std::string init = "random";     ///< "random" (k distinct points) or "kmeans++"
    bool minibatch = false;          ///< Sculley's mini-batch k-means instead of Lloyd
    std::size_t batch_size = 8192;   ///< mini-batch only
    bool spherical = false;          ///< renormalize centroids each step (cosine data)
    std::uint64_t seed = 1234;
    std::size_t threads = 0;
};

struct KMeansResult {
    Matrix<float> centroids;
    /// Mean squared distance of training points to their nearest centroid. Lloyd:
    /// objective[0] is after initialization and objective[i] after i iterations.
    /// Mini-batch: a single value at the end.
    std::vector<double> objective;
    std::size_t training_points = 0;
    std::size_t empty_cluster_splits = 0;  ///< empty clusters repaired by splitting large ones
    double seconds = 0;
};

/// Squared-L2 k-means. Assignment runs as a GEMM against the centroids (Phase 1's
/// fastest exact search), so each iteration costs about one batched flat search.
KMeansResult kmeans(MatrixView<float> data, const KMeansOptions& options);

/// Index of the nearest centroid (squared L2) for every row, with that distance.
void assign_nearest(MatrixView<float> data, MatrixView<float> centroids, std::size_t threads,
                    std::vector<std::uint32_t>& assignment, std::vector<float>* distances = nullptr);

}  // namespace vs
