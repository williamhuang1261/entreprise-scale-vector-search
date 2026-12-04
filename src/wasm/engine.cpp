// The search engine of the interactive dashboard: the vs_core library compiled to WebAssembly,
// behind a small C interface that JavaScript calls (from a Web Worker). Datasets are handed in as
// raw arrays; every call that returns data returns a JSON string, valid until the next call.
//
// It runs single-threaded. Timings use the browser's clock, so each benchmark also reports the
// clock's resolution: browsers coarsen timers, and a coarse clock cannot time one query at a time.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#include "vs/dataset.hpp"
#include "vs/index.hpp"
#include "vs/kmeans.hpp"
#include "vs/metrics.hpp"
#include "vs/system.hpp"

namespace {

using namespace vs;

std::string g_result;  // the last JSON returned to JavaScript
std::string g_error;
std::vector<std::unique_ptr<Dataset>> g_datasets;
std::map<int, std::unique_ptr<Index>> g_indexes;
std::map<int, int> g_index_dataset;
std::map<int, double> g_build_seconds;
int g_next_index = 1;

/// Minimal JSON writer: enough for flat objects, arrays of numbers and nested objects.
class Json {
public:
    Json& key(const std::string& k) {
        comma();
        string(k);
        out_ << ':';
        fresh_ = true;
        return *this;
    }
    Json& value(double v) {
        comma();
        if (std::isfinite(v)) out_ << v;
        else out_ << "null";
        return *this;
    }
    Json& value(const std::string& s) {
        comma();
        string(s);
        return *this;
    }
    template <typename T>
    Json& array(const std::vector<T>& v) {
        comma();
        out_ << '[';
        for (std::size_t i = 0; i < v.size(); ++i) out_ << (i ? "," : "") << static_cast<double>(v[i]);
        out_ << ']';
        return *this;
    }
    Json& open() {
        comma();
        out_ << '{';
        fresh_ = true;
        return *this;
    }
    Json& close() {
        out_ << '}';
        fresh_ = false;
        return *this;
    }
    Json& open_array() {
        comma();
        out_ << '[';
        fresh_ = true;
        return *this;
    }
    Json& close_array() {
        out_ << ']';
        fresh_ = false;
        return *this;
    }
    std::string str() const { return out_.str(); }

private:
    void comma() {
        if (!fresh_) out_ << ',';
        fresh_ = false;
    }
    void string(const std::string& s) {
        out_ << '"';
        for (const char c : s) {
            if (c == '"' || c == '\\') out_ << '\\' << c;
            else if (c == '\n') out_ << "\\n";
            else out_ << c;
        }
        out_ << '"';
    }
    std::ostringstream out_;
    bool fresh_ = true;
};

const char* finish(const Json& j) {
    g_result = j.str();
    return g_result.c_str();
}

/// Run `body`, turning exceptions into a JSON error ({"error": ...}) and g_error.
template <typename Body>
const char* guarded(Body&& body) {
    try {
        return body();
    } catch (const std::exception& e) {
        g_error = e.what();
        Json j;
        j.open().key("error").value(g_error).close();
        return finish(j);
    }
}

Index& index_of(int id) {
    const auto it = g_indexes.find(id);
    if (it == g_indexes.end()) throw std::invalid_argument("no index with id " + std::to_string(id));
    return *it->second;
}

/// Smallest step of the clock, in microseconds (browsers coarsen it without cross-origin isolation).
double clock_resolution_us() {
    using Clock = std::chrono::steady_clock;
    double best = 1e9;
    for (int i = 0; i < 20; ++i) {
        const auto a = Clock::now();
        auto b = Clock::now();
        while (b == a) b = Clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(b - a).count());
    }
    return best;
}

}  // namespace

extern "C" {

/// Registered index types: [{name, description, build_params, search_params}, ...]
EMSCRIPTEN_KEEPALIVE const char* vs_index_types() {
    return guarded([] {
        Json j;
        j.open_array();
        for (const auto& info : list_indexes()) {
            j.open()
                .key("name").value(info.name)
                .key("description").value(info.description)
                .key("build_params").value(info.build_params)
                .key("search_params").value(info.search_params)
                .close();
        }
        j.close_array();
        return finish(j);
    });
}

/// Copy a dataset into the engine. `gt` holds gt_k exact neighbor ids per query. Returns its id
/// (>= 0), or -1 with vs_last_error() set.
EMSCRIPTEN_KEEPALIVE int vs_dataset_load(const char* name, const char* metric, const float* base, int n, const float* queries,
                                         int nq, int dim, const std::int32_t* gt, int gt_k) {
    try {
        auto ds = std::make_unique<Dataset>();
        ds->name = name;
        ds->metric = parse_metric(metric);
        const auto un = static_cast<std::size_t>(n), unq = static_cast<std::size_t>(nq), ud = static_cast<std::size_t>(dim);
        ds->base = Matrix<float>(un, ud, std::vector<float>(base, base + un * ud));
        ds->queries = Matrix<float>(unq, ud, std::vector<float>(queries, queries + unq * ud));
        const auto uk = static_cast<std::size_t>(gt_k);
        ds->groundtruth = Matrix<std::int32_t>(unq, uk, std::vector<std::int32_t>(gt, gt + unq * uk));
        g_datasets.push_back(std::move(ds));
        return static_cast<int>(g_datasets.size()) - 1;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    }
}

/// Build an index over a dataset's base vectors. Returns its id (> 0), or -1 with vs_last_error().
EMSCRIPTEN_KEEPALIVE int vs_index_build(int dataset, const char* type, const char* build_spec) {
    try {
        if (dataset < 0 || static_cast<std::size_t>(dataset) >= g_datasets.size())
            throw std::invalid_argument("no dataset with id " + std::to_string(dataset));
        const Dataset& ds = *g_datasets[static_cast<std::size_t>(dataset)];
        auto index = make_index(type, {ds.metric, ds.base.dim(), 1, Params::parse(build_spec)});
        Timer t;
        index->build(ds.base);
        const int id = g_next_index++;
        g_build_seconds[id] = t.seconds();
        g_index_dataset[id] = dataset;
        g_indexes[id] = std::move(index);
        return id;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    }
}

/// {type, vectors, build_s, memory_bytes, stats: {...}}
EMSCRIPTEN_KEEPALIVE const char* vs_index_info(int id) {
    return guarded([&] {
        const Index& index = index_of(id);
        Json j;
        j.open()
            .key("type").value(std::string(index.type()))
            .key("vectors").value(static_cast<double>(index.size()))
            .key("build_s").value(g_build_seconds[id])
            .key("memory_bytes").value(static_cast<double>(index.memory_bytes()))
            .key("stats").open();
        for (const auto& [k, v] : index.stats()) j.key(k).value(v);
        j.close().close();
        return finish(j);
    });
}

/// Benchmark one search setting over the first `max_queries` queries, the way the native harness
/// does (a warm-up pass, timed passes for throughput, queries one at a time for latency), on one
/// thread, adapted to coarse browser clocks:
///   - throughput repeats the whole batch until at least `min_ms` have passed, so a clock step of
///     up to 1 ms (Firefox without cross-origin isolation) costs under 1% of accuracy;
///   - latency times queries one at a time when a query lasts at least 50 clock steps, and
///     otherwise times groups of consecutive queries (`latency_group` > 1): the percentiles are
///     then those of group means, and the tail is smoothed. When even all the queries together
///     last under 50 clock steps, `latency_reliable` is false and only the throughput (one query
///     at a time on one thread: mean latency = 1 / qps) should be shown.
EMSCRIPTEN_KEEPALIVE const char* vs_search_bench(int id, const char* search_spec, int k, int max_queries, double min_ms) {
    return guarded([&] {
        const Index& index = index_of(id);
        const Dataset& ds = *g_datasets[static_cast<std::size_t>(g_index_dataset[id])];
        const std::size_t nq = std::min(ds.queries.rows(), static_cast<std::size_t>(std::max(1, max_queries)));
        const auto uk = static_cast<std::size_t>(k);
        const MatrixView<float> queries = ds.queries.view().slice(0, nq);
        const SearchParams sp{1, Params::parse(search_spec)};
        const double resolution_s = clock_resolution_us() * 1e-6;

        (void)index.search(queries, uk, sp);  // warm-up
        SearchResult result;
        std::size_t passes = 0;
        Timer total;
        do {
            result = index.search(queries, uk, sp);
            ++passes;
        } while (total.seconds() * 1e3 < min_ms);
        const double per_query_s = total.seconds() / static_cast<double>(passes * nq);

        const auto group = std::min<std::size_t>(
            nq, std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(50 * resolution_s / per_query_s))));
        std::vector<double> samples;
        for (std::size_t b = 0; b + group <= nq; b += group) {
            Timer t;
            for (std::size_t q = b; q < b + group; ++q) (void)index.search(queries.slice(q, q + 1), uk, sp);
            samples.push_back(t.seconds() / static_cast<double>(group));
        }
        const auto lat = latency_stats(samples);
        Matrix<std::int32_t> gt(nq, ds.groundtruth.dim());
        std::copy_n(ds.groundtruth.data(), nq * ds.groundtruth.dim(), gt.data());

        Json j;
        j.open()
            .key("queries").value(static_cast<double>(nq))
            .key("k").value(static_cast<double>(uk))
            .key("recall_at_1").value(recall_at_k(result, gt, 1))
            .key("recall_at_k").value(recall_at_k(result, gt, std::min(uk, gt.dim())))
            .key("qps").value(1.0 / per_query_s)
            .key("passes").value(static_cast<double>(passes))
            .key("lat_mean_ms").value(lat.mean_ms)
            .key("lat_p50_ms").value(lat.p50_ms)
            .key("lat_p95_ms").value(lat.p95_ms)
            .key("lat_p99_ms").value(lat.p99_ms)
            .key("latency_group").value(static_cast<double>(group))
            .key("latency_reliable").value(static_cast<double>(group) * per_query_s >= 50 * resolution_s ? 1.0 : 0.0)
            .key("dist_per_query").value(static_cast<double>(result.distance_computations) / static_cast<double>(nq))
            .key("clock_resolution_us").value(resolution_s * 1e6)
            .close();
        return finish(j);
    });
}

/// One query in detail: {labels, distances, truth, recall, distance_computations}.
EMSCRIPTEN_KEEPALIVE const char* vs_search_query(int id, const char* search_spec, int k, int query) {
    return guarded([&] {
        const Index& index = index_of(id);
        const Dataset& ds = *g_datasets[static_cast<std::size_t>(g_index_dataset[id])];
        const auto q = static_cast<std::size_t>(query);
        if (q >= ds.queries.rows()) throw std::invalid_argument("no query " + std::to_string(query));
        const auto uk = static_cast<std::size_t>(k);
        const auto r = index.search(ds.queries.view().slice(q, q + 1), uk, {1, Params::parse(search_spec)});
        const std::size_t kk = std::min(uk, ds.groundtruth.dim());
        const std::vector<std::int32_t> truth(ds.groundtruth.row(q), ds.groundtruth.row(q) + kk);
        Json j;
        j.open()
            .key("labels").array(r.labels)
            .key("distances").array(r.distances)
            .key("truth").array(truth)
            .key("recall").value(query_recall(r.labels.data(), r.labels.size(), truth.data(), kk))
            .key("distance_computations").value(static_cast<double>(r.distance_computations))
            .close();
        return finish(j);
    });
}

/// Search one arbitrary query vector (a shard server answering the coordinator):
/// {labels, distances, distance_computations, seconds}. Labels are this index's own row numbers.
EMSCRIPTEN_KEEPALIVE const char* vs_search_vector(int id, const char* search_spec, int k, const float* query) {
    return guarded([&] {
        const Index& index = index_of(id);
        Timer t;
        const auto r = index.search({query, 1, index.dim()}, static_cast<std::size_t>(k), {1, Params::parse(search_spec)});
        const double seconds = t.seconds();
        Json j;
        j.open()
            .key("labels").array(r.labels)
            .key("distances").array(r.distances)
            .key("distance_computations").value(static_cast<double>(r.distance_computations))
            .key("seconds").value(seconds)
            .close();
        return finish(j);
    });
}

/// k-means partitioning of a dataset's base vectors (cluster sharding): {owner: [partition per
/// vector], centroids: [[...], ...]}. Cosine data is normalized first, as the indexes do.
EMSCRIPTEN_KEEPALIVE const char* vs_partition(int dataset, int parts, int seed) {
    return guarded([&] {
        if (dataset < 0 || static_cast<std::size_t>(dataset) >= g_datasets.size())
            throw std::invalid_argument("no dataset with id " + std::to_string(dataset));
        const Dataset& ds = *g_datasets[static_cast<std::size_t>(dataset)];
        Matrix<float> data = ds.base;
        if (ds.metric == Metric::Cosine) normalize_rows(data);
        KMeansOptions km;
        km.k = static_cast<std::size_t>(parts);
        km.seed = static_cast<std::uint64_t>(seed);
        km.threads = 1;
        km.spherical = ds.metric == Metric::Cosine;
        Matrix<float> centroids = kmeans(data, km).centroids;
        if (ds.metric == Metric::Cosine) normalize_rows(centroids);
        std::vector<std::uint32_t> owner;
        assign_nearest(data, centroids, 1, owner);
        Json j;
        j.open().key("owner").array(owner).key("centroids").open_array();
        for (std::size_t c = 0; c < centroids.rows(); ++c)
            j.array(std::vector<float>(centroids.row(c), centroids.row(c) + centroids.dim()));
        j.close_array().close();
        return finish(j);
    });
}

EMSCRIPTEN_KEEPALIVE void vs_index_free(int id) {
    g_indexes.erase(id);
    g_index_dataset.erase(id);
    g_build_seconds.erase(id);
}

EMSCRIPTEN_KEEPALIVE const char* vs_last_error() { return g_error.c_str(); }

}  // extern "C"
