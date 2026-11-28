#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vs/common.hpp"
#include "vs/distance.hpp"
#include "vs/io.hpp"
#include "vs/params.hpp"

namespace vs {

/// What every index is constructed from.
struct IndexConfig {
    Metric metric = Metric::L2;
    std::size_t dim = 0;
    std::size_t threads = 0;  ///< threads for build/add, 0 = all
    Params params;            ///< index-specific build parameters
};

/// Attribute filter for a batch of queries: the vector with label l matches query q when
/// lo[q] <= attributes[l] <= hi[q]. Equality (category == c) is lo = hi = c; a numeric range is
/// any [lo, hi]. With a single lo/hi entry the same filter applies to every query.
struct Filter {
    const std::vector<std::int32_t>* attributes = nullptr;  ///< one value per stored label
    std::vector<std::int32_t> lo, hi;

    bool matches(label_t label, std::size_t query) const {
        const std::size_t i = lo.size() == 1 ? 0 : query;
        // Vectors added after the attributes were assigned have none, so they never match.
        if (label < 0 || static_cast<std::size_t>(label) >= attributes->size()) return false;
        const std::int32_t v = (*attributes)[static_cast<std::size_t>(label)];
        return v >= lo[i] && v <= hi[i];
    }
};

/// Per-call search options.
struct SearchParams {
    std::size_t threads = 0;        ///< threads across queries, 0 = all
    Params params;                  ///< index-specific search parameters (nprobe, ef, ...)
    const Filter* filter = nullptr; ///< optional: return only matching vectors (indexes that support it)
};

/// k results per query, ascending by distance. Unfilled slots have label -1.
struct SearchResult {
    std::size_t nq = 0;
    std::size_t k = 0;
    std::vector<label_t> labels;
    std::vector<float> distances;
    /// Total distance computations over all queries (the work an index did, independent of speed).
    std::uint64_t distance_computations = 0;
    /// Optional per-query distance computations (filled by indexes that track it).
    std::vector<std::uint32_t> query_distances;
    /// Storage I/O over all queries (disk-resident indexes): reads issued and bytes read.
    std::uint64_t io_reads = 0, io_bytes = 0;
    /// Sequential I/O round trips over all queries: each waits for its slowest read.
    std::uint64_t io_rounds = 0;

    SearchResult() = default;
    SearchResult(std::size_t nq_, std::size_t k_);

    const label_t* labels_row(std::size_t q) const { return labels.data() + q * k; }
    const float* distances_row(std::size_t q) const { return distances.data() + q * k; }
    label_t* labels_row(std::size_t q) { return labels.data() + q * k; }
    float* distances_row(std::size_t q) { return distances.data() + q * k; }
};

/// The interface every index implements. Labels are assigned sequentially:
/// the i-th vector ever added gets label i.
class Index {
public:
    explicit Index(IndexConfig config) : config_(std::move(config)) {}
    virtual ~Index() = default;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    /// Registry name, e.g. "flat".
    virtual std::string_view type() const = 0;
    /// Number of stored vectors.
    virtual std::size_t size() const = 0;
    /// Bytes held by the index structures (vectors, codes, graphs), not counting
    /// allocator overhead. Compare with process RSS for the full picture.
    virtual std::size_t memory_bytes() const = 0;

    /// Structural statistics for reports, e.g. {"imbalance": 1.3}. Empty by default.
    virtual std::map<std::string, double> stats() const { return {}; }

    /// Replace the contents with `base` (training included, for indexes that train).
    virtual void build(MatrixView<float> base) = 0;
    /// Build from a matrix the caller gives up. Indexes that keep raw vectors can adopt
    /// it instead of copying, halving peak memory. The default copies via build().
    virtual void build_owned(Matrix<float>&& base) { build(base.view()); }
    /// Streaming build: train() on a sample, then add() the data in batches, so the full
    /// base set never has to be in memory. Indexes that cannot do this return false.
    virtual bool supports_streaming() const { return false; }
    virtual void train(MatrixView<float> sample);
    /// Hint before a streaming build: about this many vectors will be added in total.
    virtual void reserve(std::size_t /*total_rows*/) {}

    // ---- updates and filters ------------------------------------------------------------------
    /// Whether search() honors SearchParams::filter.
    virtual bool supports_filters() const { return false; }
    /// Whether remove() is available.
    virtual bool supports_deletes() const { return false; }
    /// Delete vectors by label. They are never returned again; labels are not reused.
    virtual void remove(const std::vector<label_t>& labels);
    /// Optional cleanup after many deletes (e.g. reconnect a graph around deleted nodes).
    virtual void consolidate() {}
    /// Vectors that can still be returned (size() minus deletions).
    virtual std::size_t live_size() const { return size(); }
    /// Append vectors to an already built index.
    virtual void add(MatrixView<float> vectors) = 0;
    /// Search each query row.
    virtual SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const = 0;

    /// Write a self-describing file that load_index() can open.
    void save(const std::filesystem::path& path) const;

    const IndexConfig& config() const { return config_; }
    Metric metric() const { return config_.metric; }
    std::size_t dim() const { return config_.dim; }

protected:
    friend std::unique_ptr<Index> load_index(const std::filesystem::path& path, std::size_t threads);
    virtual void save_payload(BinaryWriter& out) const = 0;
    virtual void load_payload(BinaryReader& in) = 0;

    void check_dim(std::size_t dim, std::string_view what) const;

    IndexConfig config_;
};

// ---- registry ----------------------------------------------------------------

using IndexFactory = std::function<std::unique_ptr<Index>(const IndexConfig&)>;

struct IndexInfo {
    std::string name;
    std::string description;
    std::string build_params;   ///< human-readable list of accepted build params
    std::string search_params;  ///< human-readable list of accepted search params
};

/// Register a new index type. New indexes add one line to register_builtin_indexes().
void register_index(IndexInfo info, IndexFactory factory);
std::unique_ptr<Index> make_index(std::string_view name, const IndexConfig& config);
std::vector<IndexInfo> list_indexes();

/// Open a file written by Index::save().
std::unique_ptr<Index> load_index(const std::filesystem::path& path, std::size_t threads = 0);

}  // namespace vs
