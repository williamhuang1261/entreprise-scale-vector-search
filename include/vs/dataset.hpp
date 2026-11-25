#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "vs/common.hpp"
#include "vs/distance.hpp"
#include "vs/io.hpp"

namespace vs {

/// A benchmark dataset: base vectors, query vectors and exact neighbors.
struct Dataset {
    std::string name;
    Metric metric = Metric::L2;
    Matrix<float> base;
    Matrix<float> queries;
    Matrix<std::int32_t> groundtruth;  ///< row q = exact neighbor labels of query q, may be empty
};

/// Contents of a dataset's `dataset.ini` manifest. Paths are relative to the
/// dataset directory. Example:
///
///     metric=l2
///     base=base.fvecs
///     queries=query.fvecs
///     groundtruth=groundtruth.ivecs
struct DatasetManifest {
    std::filesystem::path dir;
    std::string name;
    Metric metric = Metric::L2;
    std::filesystem::path base;
    std::filesystem::path queries;
    std::filesystem::path groundtruth;  ///< empty when the dataset ships none
    std::string description;
};

DatasetManifest read_manifest(const std::filesystem::path& dataset_dir);
void write_manifest(const DatasetManifest& manifest);

/// Every subdirectory of `data_dir` that holds a dataset.ini.
std::vector<DatasetManifest> list_datasets(const std::filesystem::path& data_dir);

struct LoadOptions {
    std::size_t max_base = kAllRows;
    std::size_t max_queries = kAllRows;
    std::size_t gt_k = 100;        ///< depth of ground truth to compute when missing
    std::size_t threads = 0;       ///< threads for ground-truth computation
    bool compute_groundtruth = true;
    bool verbose = true;
};

/// Load a dataset by name from `data_dir/<name>/dataset.ini`.
///
/// Ground truth is taken from the manifest when the full base set is used.
/// When the base set is truncated (or the dataset ships none), exact neighbors
/// are computed once and cached as `gt.n<N>.q<Q>.k<K>.ibin` in the dataset directory.
Dataset load_dataset(const std::filesystem::path& data_dir, const std::string& name, const LoadOptions& options = {});

/// Exact k nearest neighbors of each query, computed with FlatIndex.
Matrix<std::int32_t> compute_groundtruth(MatrixView<float> base, MatrixView<float> queries, Metric metric,
                                         std::size_t k, std::size_t threads = 0);

}  // namespace vs
