#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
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
    /// Streamed datasets: `base` stays empty and the base vectors are read from this source
    /// (file or URL) during the build. `base_rows` and `base_dim` describe it.
    std::string base_stream;
    std::size_t base_rows = 0, base_dim = 0;
    std::size_t truncate_dims = 0;  ///< streamed rows are cut to this many dimensions (0 = keep)

    bool streamed() const { return !base_stream.empty(); }
    std::size_t size() const { return streamed() ? base_rows : base.rows(); }
    std::size_t dim() const { return streamed() ? (truncate_dims ? truncate_dims : base_dim) : base.dim(); }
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
    std::string base_url;               ///< base is streamed from this http(s) URL instead of a file
    std::size_t base_rows = 0;          ///< use only the first base_rows vectors of the base (0 = all)
    /// Every key=value of the file, including keys only some commands use (e.g. the text files
    /// of a retrieval dataset: docs=, text_queries=, qrels=).
    std::map<std::string, std::string> entries;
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
    bool stream = false;          ///< do not load the base set; stream it during the build
    std::size_t dims = 0;         ///< keep only the first `dims` dimensions (Matryoshka truncation);
                                  ///< ground truth stays that of the full vectors
};

/// Load a dataset by name from `data_dir/<name>/dataset.ini`.
///
/// Ground truth is taken from the manifest when the full base set is used.
/// When the base set is truncated (or the dataset ships none), exact neighbors
/// are computed once and cached as `gt.n<N>.q<Q>.k<K>.ibin` in the dataset directory.
Dataset load_dataset(const std::filesystem::path& data_dir, const std::string& name, const LoadOptions& options = {});

/// Exact k nearest neighbors over a streamed base set, chunk by chunk.
Matrix<std::int32_t> compute_groundtruth_stream(const std::string& source, std::size_t rows, MatrixView<float> queries,
                                                Metric metric, std::size_t k, std::size_t threads = 0);

/// Keep the first `dims` columns.
Matrix<float> truncate_columns(MatrixView<float> m, std::size_t dims);

/// Exact k nearest neighbors of each query, computed with FlatIndex.
Matrix<std::int32_t> compute_groundtruth(MatrixView<float> base, MatrixView<float> queries, Metric metric,
                                         std::size_t k, std::size_t threads = 0);

}  // namespace vs
