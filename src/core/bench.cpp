#include "vs/bench.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "vs/parallel.hpp"
#include "vs/stream.hpp"
#include <future>
#include "vs/system.hpp"

namespace vs {
namespace fs = std::filesystem;
namespace {

constexpr std::size_t kRecallDepths[] = {1, 10, 100};

std::string fmt(double v, int precision = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return buf;
}

std::string csv_quote(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}

std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            default: out += c;
        }
    }
    return out + "\"";
}

/// Ordered (name, value, is_string) fields shared by the CSV and JSON writers.
std::vector<std::tuple<std::string, std::string, bool>> fields(const BenchRow& r) {
    std::vector<std::tuple<std::string, std::string, bool>> f = {
        {"timestamp", r.timestamp, true},
        {"git_commit", r.git_commit, true},
        {"cpu", r.cpu, true},
        {"qos", r.qos, true},
        {"dataset", r.dataset, true},
        {"metric", r.metric, true},
        {"index", r.index_type, true},
        {"build_params", r.build_params, true},
        {"search_params", r.search_params, true},
        {"n", std::to_string(r.n), false},
        {"dim", std::to_string(r.dim), false},
        {"nq", std::to_string(r.nq), false},
        {"k", std::to_string(r.k), false},
        {"threads", std::to_string(r.threads), false},
        {"latency_threads", std::to_string(r.latency_threads), false},
        {"repeats", std::to_string(r.repeats), false},
        {"build_s", fmt(r.build_seconds), false},
        {"index_bytes", std::to_string(r.index_bytes), false},
        {"disk_bytes", std::to_string(r.disk_bytes), false},
        {"rss_bytes", std::to_string(r.rss_bytes), false},
        {"peak_rss_bytes", std::to_string(r.peak_rss_bytes), false},
    };
    for (std::size_t depth : kRecallDepths) {
        const auto it = r.recall.find(depth);
        f.emplace_back("recall@" + std::to_string(depth), it == r.recall.end() ? "" : fmt(it->second, 5), false);
    }
    std::string runs;
    for (double q : r.qps_runs) runs += (runs.empty() ? "" : ";") + fmt(q, 2);
    f.insert(f.end(), {
        {"dist_per_query", fmt(r.distances_per_query, 1), false},
        {"reads_per_query", fmt(r.reads_per_query, 2), false},
        {"read_kb_per_query", fmt(r.read_kb_per_query, 2), false},
        {"rounds_per_query", fmt(r.rounds_per_query, 2), false},
        {"index_stats", r.index_stats, true},
        {"qps_mean", fmt(r.qps_mean, 2), false},
        {"qps_std", fmt(r.qps_std, 2), false},
        {"qps_runs", runs, true},
        {"lat_mean_ms", fmt(r.latency.mean_ms), false},
        {"lat_p50_ms", fmt(r.latency.p50_ms), false},
        {"lat_p95_ms", fmt(r.latency.p95_ms), false},
        {"lat_p99_ms", fmt(r.latency.p99_ms), false},
        {"lat_max_ms", fmt(r.latency.max_ms), false},
    });
    return f;
}

}  // namespace

std::vector<BenchRow> run_benchmark(Dataset& ds, const BenchOptions& o, bool verbose) {
    auto log = [&](const std::string& msg) {
        if (verbose) std::cerr << "[bench] " << msg << "\n";
    };
    if (o.k == 0) throw std::invalid_argument("bench: k must be > 0");
    if (o.repeats == 0) throw std::invalid_argument("bench: repeats must be > 0");
    if (ds.groundtruth.empty()) throw std::invalid_argument("bench: dataset '" + ds.name + "' has no ground truth");
    if (ds.groundtruth.dim() < o.k)
        throw std::invalid_argument("bench: ground truth depth " + std::to_string(ds.groundtruth.dim()) + " < k=" +
                                    std::to_string(o.k));
    const auto sweeps = expand_sweep(o.search_spec);  // validate the spec before the (slow) build

    set_thread_qos(o.qos);
    const auto sys = system_info();
    const std::size_t n = ds.size(), dim = ds.dim();

    std::unique_ptr<Index> index;
    double build_seconds = 0;
    if (!o.index_file.empty()) {
        Timer t;
        index = load_index(o.index_file, o.threads);
        log("loaded " + std::string(index->type()) + " index from " + o.index_file.string() + " in " + fmt(t.seconds(), 2) + " s");
        if (index->dim() != dim || index->metric() != ds.metric)
            throw std::invalid_argument("bench: index file does not match the dataset dimension/metric");
    } else {
        IndexConfig config{ds.metric, dim, o.threads, Params::parse(o.build_spec)};
        Timer t;
        index = make_index(o.index_type, config);
        if (ds.streamed()) {
            // Streaming build: train on the first rows, then add the rest chunk by chunk while
            // the next chunk downloads in the background. Only the index stays in memory.
            if (!index->supports_streaming())
                throw std::invalid_argument("bench: index type '" + o.index_type + "' cannot be built from a stream");
            VectorStream stream(ds.base_stream, ds.base_rows);
            auto next_chunk = [&](std::size_t rows) {
                Matrix<float> chunk;
                stream.read(chunk, rows);
                return ds.truncate_dims ? truncate_columns(chunk, ds.truncate_dims) : chunk;
            };
            Matrix<float> first = next_chunk(std::min(o.stream_train, n));
            index->train(first);
            log("trained on the first " + std::to_string(first.rows()) + " streamed vectors in " + fmt(t.seconds(), 1) + " s");
            index->reserve(n);
            index->add(first);
            first = Matrix<float>();
            auto pending = std::async(std::launch::async, next_chunk, o.stream_chunk);
            std::size_t done = index->size(), last_report = 0;
            while (true) {
                Matrix<float> chunk = pending.get();
                if (chunk.rows() == 0) break;
                pending = std::async(std::launch::async, next_chunk, o.stream_chunk);
                index->add(chunk);
                done += chunk.rows();
                if (done - last_report >= n / 20 || done == n) {
                    last_report = done;
                    const double s = t.seconds();
                    log("added " + std::to_string(done) + " / " + std::to_string(n) + " vectors, " +
                        fmt(static_cast<double>(stream.bytes_read()) / s / 1e6, 1) + " MB/s, " + fmt(s, 0) + " s elapsed, ETA " +
                        fmt(s / static_cast<double>(done) * static_cast<double>(n - done), 0) + " s, RSS " +
                        format_bytes(static_cast<double>(current_rss_bytes())));
                }
            }
        } else if (o.release_base) {
            index->build_owned(std::move(ds.base));
        } else {
            index->build(ds.base);
        }
        build_seconds = t.seconds();
        log("built " + o.index_type + " over " + std::to_string(n) + " vectors in " + fmt(build_seconds, 2) + " s");
    }
    if (index->size() != n)
        throw std::invalid_argument("bench: index holds " + std::to_string(index->size()) + " vectors, dataset has " +
                                    std::to_string(n));

    std::size_t disk_bytes = 0;
    if (o.save_index) {
        index->save(*o.save_index);
        disk_bytes = static_cast<std::size_t>(fs::file_size(*o.save_index));
        log("saved index to " + o.save_index->string() + " (" + format_bytes(static_cast<double>(disk_bytes)) + ")");
    }

    std::vector<BenchRow> rows;
    for (const auto& sp : sweeps) {
        SearchParams batch{o.threads, sp};
        BenchRow row;
        row.timestamp = timestamp_now();
        row.git_commit = sys.git_commit;
        row.cpu = sys.cpu;
        row.qos = o.qos;
        row.dataset = ds.name;
        row.metric = std::string(to_string(ds.metric));
        row.index_type = std::string(index->type());
        row.build_params = index->config().params.to_string();
        row.search_params = sp.to_string();
        row.n = n;
        row.dim = dim;
        row.nq = ds.queries.rows();
        row.k = o.k;
        row.threads = resolve_threads(o.threads);
        row.latency_threads = resolve_threads(o.latency_threads);
        row.repeats = o.repeats;
        row.build_seconds = build_seconds;
        row.index_bytes = index->memory_bytes();
        row.disk_bytes = disk_bytes;

        log("search " + (row.search_params.empty() ? std::string("(defaults)") : row.search_params));
        SearchResult result;
        for (std::size_t w = 0; w < o.warmup; ++w) result = index->search(ds.queries, o.k, batch);
        for (std::size_t r = 0; r < o.repeats; ++r) {
            Timer t;
            result = index->search(ds.queries, o.k, batch);
            row.qps_runs.push_back(static_cast<double>(ds.queries.rows()) / t.seconds());
        }
        row.distances_per_query =
            static_cast<double>(result.distance_computations) / static_cast<double>(std::max<std::size_t>(1, result.nq));
        row.reads_per_query = static_cast<double>(result.io_reads) / static_cast<double>(std::max<std::size_t>(1, result.nq));
        row.rounds_per_query = static_cast<double>(result.io_rounds) / static_cast<double>(std::max<std::size_t>(1, result.nq));
        row.read_kb_per_query = static_cast<double>(result.io_bytes) / 1024.0 / static_cast<double>(std::max<std::size_t>(1, result.nq));
        for (const auto& [key, value] : index->stats())
            row.index_stats += (row.index_stats.empty() ? "" : ";") + key + "=" + fmt(value, 4);
        const auto qps = mean_std(row.qps_runs);
        row.qps_mean = qps.mean;
        row.qps_std = qps.stddev;
        for (std::size_t depth : kRecallDepths) {
            if (depth <= o.k) row.recall[depth] = recall_at_k(result, ds.groundtruth, depth);
        }
        if (!o.per_query.empty()) {
            const auto per_query = recall_per_query(result, ds.groundtruth, o.k);
            const bool fresh = !fs::exists(o.per_query) || fs::file_size(o.per_query) == 0;
            if (o.per_query.has_parent_path()) fs::create_directories(o.per_query.parent_path());
            std::ofstream out(o.per_query, std::ios::app);
            if (fresh) out << "dataset,index,build_params,search_params,query,recall,distances\n";
            for (std::size_t q = 0; q < per_query.size(); ++q) {
                out << ds.name << "," << row.index_type << "," << csv_quote(row.build_params) << ","
                    << csv_quote(row.search_params) << "," << q << "," << per_query[q] << ","
                    << (result.query_distances.empty() ? std::string() : std::to_string(result.query_distances[q])) << "\n";
            }
        }

        // Latency: one query at a time, as an online service would see it.
        const std::size_t lq = std::min(o.latency_queries, ds.queries.rows());
        if (lq > 0) {
            SearchParams single{o.latency_threads, sp};
            std::vector<double> seconds;
            seconds.reserve(lq);
            const auto view = ds.queries.view();
            for (std::size_t q = 0; q < lq; ++q) {
                Timer t;
                (void)index->search(view.slice(q, q + 1), o.k, single);
                seconds.push_back(t.seconds());
            }
            row.latency = latency_stats(std::move(seconds));
        }
        row.rss_bytes = current_rss_bytes();
        row.peak_rss_bytes = peak_rss_bytes();
        rows.push_back(std::move(row));
    }
    return rows;
}

void append_csv(const fs::path& path, const std::vector<BenchRow>& rows) {
    if (rows.empty()) return;
    std::string header;
    for (const auto& [name, value, is_string] : fields(rows.front())) header += (header.empty() ? "" : ",") + name;

    bool write_header = true;
    if (fs::exists(path) && fs::file_size(path) > 0) {
        std::ifstream in(path);
        std::string existing;
        std::getline(in, existing);
        if (existing != header)
            throw std::runtime_error("'" + path.string() + "' has a different column layout; write to a new file");
        write_header = false;
    }
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("cannot open '" + path.string() + "'");
    if (write_header) out << header << "\n";
    for (const auto& r : rows) {
        std::string line;
        for (const auto& [name, value, is_string] : fields(r)) line += (line.empty() ? "" : ",") + csv_quote(value);
        out << line << "\n";
    }
}

void append_jsonl(const fs::path& path, const std::vector<BenchRow>& rows) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("cannot open '" + path.string() + "'");
    for (const auto& r : rows) {
        std::string line = "{";
        bool first = true;
        for (const auto& [name, value, is_string] : fields(r)) {
            line += (first ? "" : ",") + json_quote(name) + ":" + (is_string || value.empty() ? json_quote(value) : value);
            first = false;
        }
        out << line << "}\n";
    }
}

std::string format_table(const std::vector<BenchRow>& rows) {
    std::vector<std::vector<std::string>> table;
    std::vector<std::string> header = {"index", "build", "search"};
    std::vector<std::size_t> depths;
    if (!rows.empty())
        for (const auto& [depth, v] : rows.front().recall) depths.push_back(depth);
    for (auto d : depths) header.push_back("R@" + std::to_string(d));
    header.insert(header.end(), {"dist/q", "reads/q", "QPS", "QPS std", "p50 ms", "p99 ms", "build s", "index mem"});
    table.push_back(header);
    for (const auto& r : rows) {
        std::vector<std::string> line = {r.index_type, r.build_params.empty() ? "-" : r.build_params,
                                         r.search_params.empty() ? "-" : r.search_params};
        for (auto d : depths) line.push_back(fmt(r.recall.at(d), 4));
        line.insert(line.end(), {fmt(r.distances_per_query, 0), fmt(r.reads_per_query, 1), fmt(r.qps_mean, 1), fmt(r.qps_std, 1), fmt(r.latency.p50_ms, 3),
                                 fmt(r.latency.p99_ms, 3), fmt(r.build_seconds, 2),
                                 format_bytes(static_cast<double>(r.index_bytes))});
        table.push_back(line);
    }
    std::vector<std::size_t> width(header.size(), 0);
    for (const auto& line : table)
        for (std::size_t c = 0; c < line.size(); ++c) width[c] = std::max(width[c], line[c].size());
    std::ostringstream out;
    for (std::size_t i = 0; i < table.size(); ++i) {
        for (std::size_t c = 0; c < table[i].size(); ++c) {
            const auto& cell = table[i][c];
            const bool left = c < 3;
            const auto pad = std::string(width[c] - cell.size(), ' ');
            out << (left ? cell + pad : pad + cell) << (c + 1 < table[i].size() ? "  " : "\n");
        }
        if (i == 0) {
            for (std::size_t c = 0; c < width.size(); ++c) out << std::string(width[c], '-') << (c + 1 < width.size() ? "  " : "\n");
        }
    }
    return out.str();
}

}  // namespace vs
