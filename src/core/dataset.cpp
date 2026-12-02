#include "vs/dataset.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

#include "vs/flat_index.hpp"
#include "vs/stream.hpp"
#include "vs/topk.hpp"
#include "vs/system.hpp"

namespace vs {
namespace fs = std::filesystem;

DatasetManifest read_manifest(const fs::path& dataset_dir) {
    const auto file = dataset_dir / "dataset.ini";
    std::ifstream in(file);
    if (!in) throw std::runtime_error("no dataset manifest at '" + file.string() + "'");

    std::map<std::string, std::string> kv;
    std::string line;
    for (int line_no = 1; std::getline(in, line); ++line_no) {
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            throw std::runtime_error(file.string() + ":" + std::to_string(line_no) + ": expected key=value");
        auto trim = [](std::string s) {
            s.erase(0, s.find_first_not_of(" \t\r"));
            s.erase(s.find_last_not_of(" \t\r") + 1);
            return s;
        };
        kv[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
    }

    auto required = [&](const std::string& key) {
        const auto it = kv.find(key);
        if (it == kv.end() || it->second.empty())
            throw std::runtime_error(file.string() + ": missing required key '" + key + "'");
        return it->second;
    };

    DatasetManifest m;
    m.dir = dataset_dir;
    m.name = kv.contains("name") ? kv["name"] : dataset_dir.filename().string();
    m.metric = parse_metric(required("metric"));
    if (kv.contains("base_url")) m.base_url = kv["base_url"];
    if (m.base_url.empty()) m.base = required("base");
    if (kv.contains("base_rows")) m.base_rows = static_cast<std::size_t>(std::stoull(kv["base_rows"]));
    m.queries = required("queries");
    if (kv.contains("groundtruth")) m.groundtruth = kv["groundtruth"];
    if (kv.contains("description")) m.description = kv["description"];
    m.entries = std::move(kv);
    return m;
}

void write_manifest(const DatasetManifest& m) {
    fs::create_directories(m.dir);
    std::ofstream out(m.dir / "dataset.ini");
    if (!m.description.empty()) out << "description=" << m.description << "\n";
    out << "metric=" << to_string(m.metric) << "\n";
    if (!m.base_url.empty()) out << "base_url=" << m.base_url << "\n";
    else out << "base=" << m.base.string() << "\n";
    if (m.base_rows) out << "base_rows=" << m.base_rows << "\n";
    out << "queries=" << m.queries.string() << "\n";
    if (!m.groundtruth.empty()) out << "groundtruth=" << m.groundtruth.string() << "\n";
    if (!out) throw std::runtime_error("failed writing manifest in '" + m.dir.string() + "'");
}

std::vector<DatasetManifest> list_datasets(const fs::path& data_dir) {
    std::vector<DatasetManifest> out;
    if (!fs::is_directory(data_dir)) return out;
    for (const auto& entry : fs::directory_iterator(data_dir)) {
        if (entry.is_directory() && fs::exists(entry.path() / "dataset.ini")) out.push_back(read_manifest(entry.path()));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    return out;
}

Matrix<std::int32_t> compute_groundtruth(MatrixView<float> base, MatrixView<float> queries, Metric metric,
                                         std::size_t k, std::size_t threads) {
    if (base.rows > static_cast<std::size_t>(INT32_MAX)) throw std::invalid_argument("ground truth: base too large for int32 labels");
    IndexConfig config;
    config.metric = metric;
    config.dim = base.dim;
    config.threads = threads;
    FlatIndex index(config);
    index.build(base);
    SearchParams params;
    params.threads = threads;
    const auto result = index.search(queries, std::min(k, base.rows), params);

    Matrix<std::int32_t> gt(queries.rows, result.k);
    for (std::size_t i = 0; i < result.labels.size(); ++i) gt.data()[i] = static_cast<std::int32_t>(result.labels[i]);
    return gt;
}

Matrix<float> truncate_columns(MatrixView<float> m, std::size_t dims) {
    if (dims == 0 || dims >= m.dim) return Matrix<float>(m.rows, m.dim, std::vector<float>(m.data, m.data + m.rows * m.dim));
    Matrix<float> out(m.rows, dims);
    for (std::size_t r = 0; r < m.rows; ++r) std::copy_n(m.row(r), dims, out.row(r));
    return out;
}

Matrix<std::int32_t> compute_groundtruth_stream(const std::string& source, std::size_t rows, MatrixView<float> queries,
                                                Metric metric, std::size_t k, std::size_t threads) {
    VectorStream stream(source, rows);
    std::vector<TopK> best(queries.rows, TopK(k));
    Matrix<float> chunk;
    std::size_t offset = 0;
    while (stream.read(chunk, 1'000'000) > 0) {
        FlatIndex flat({metric, stream.dim(), threads, {}});
        flat.build_owned(std::move(chunk));
        const auto r = flat.search(queries, std::min(k, flat.size()), {threads, Params::parse("strategy=gemm,topk=buffer")});
        for (std::size_t q = 0; q < queries.rows; ++q)
            for (std::size_t j = 0; j < r.k; ++j)
                if (r.labels_row(q)[j] >= 0) best[q].push(r.distances_row(q)[j], r.labels_row(q)[j] + static_cast<label_t>(offset));
        offset += flat.size();
    }
    Matrix<std::int32_t> gt(queries.rows, k);
    std::vector<float> d(k);
    std::vector<label_t> l(k);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        best[q].write_sorted(d.data(), l.data());
        for (std::size_t j = 0; j < k; ++j) gt.row(q)[j] = static_cast<std::int32_t>(l[j]);
    }
    return gt;
}

Dataset load_dataset(const fs::path& data_dir, const std::string& name, const LoadOptions& options) {
    const auto manifest = read_manifest(data_dir / name);
    auto log = [&](const std::string& msg) {
        if (options.verbose) std::cerr << "[dataset " << name << "] " << msg << "\n";
    };

    Dataset ds;
    ds.name = manifest.name;
    ds.metric = manifest.metric;

    Timer timer;
    const bool stream = options.stream || !manifest.base_url.empty();
    const std::string base_source = manifest.base_url.empty() ? (manifest.dir / manifest.base).string() : manifest.base_url;
    // Rows available: the manifest may cap a larger file (e.g. the first 100M of BIGANN-1B).
    std::size_t available = 0;
    if (stream) {
        VectorStream probe(base_source, manifest.base_rows ? manifest.base_rows : kAllRows);
        available = probe.rows();
        ds.base_stream = base_source;
        ds.base_rows = std::min(available, options.max_base);
        ds.base_dim = probe.dim();
        ds.truncate_dims = options.dims && options.dims < ds.base_dim ? options.dims : 0;
    } else {
        ds.base = load_vectors(manifest.dir / manifest.base, std::min(options.max_base, manifest.base_rows ? manifest.base_rows : kAllRows));
        available = std::min(count_rows(manifest.dir / manifest.base), manifest.base_rows ? manifest.base_rows : kAllRows);
    }
    Matrix<float> full_queries = load_vectors(manifest.dir / manifest.queries, options.max_queries);
    const std::size_t full_dim = stream ? ds.base_dim : ds.base.dim();
    if (full_dim != full_queries.dim())
        throw std::runtime_error("dataset '" + name + "': base and query dimensions differ");
    log((stream ? "streaming " + std::to_string(ds.base_rows) + " base from " + base_source : "loaded " + std::to_string(ds.base.rows()) + " base") +
        ", " + std::to_string(full_queries.rows()) + " queries, dim " + std::to_string(full_dim) + " in " + std::to_string(timer.seconds()) + " s");

    // Truncated dimensions (Matryoshka): vectors lose dimensions, ground truth stays that of the full vectors.
    auto finish = [&](Dataset& d) {
        if (options.dims && options.dims < full_dim) {
            if (!stream) d.base = truncate_columns(d.base, options.dims);
            d.queries = truncate_columns(full_queries, options.dims);
            log("truncated to the first " + std::to_string(options.dims) + " dimensions");
        } else {
            d.queries = std::move(full_queries);
        }
    };

    // The shipped ground truth is only valid for the full (manifest-capped) base set.
    const std::size_t used = stream ? ds.base_rows : ds.base.rows();
    const bool base_truncated = used < available;
    if (!manifest.groundtruth.empty() && !base_truncated) {
        ds.groundtruth = load_neighbors(manifest.dir / manifest.groundtruth, full_queries.rows());
        if (ds.groundtruth.rows() < full_queries.rows())
            throw std::runtime_error("dataset '" + name + "': ground truth has fewer rows than queries");
        finish(ds);
        return ds;
    }

    const std::size_t gt_k = std::min(options.gt_k, used);
    const auto cache = manifest.dir / ("gt.n" + std::to_string(used) + ".q" + std::to_string(full_queries.rows()) +
                                       ".k" + std::to_string(gt_k) + "." + std::string(to_string(ds.metric)) + ".ibin");
    if (fs::exists(cache)) {
        ds.groundtruth = load_neighbors(cache);
        log("ground truth from cache " + cache.filename().string());
    } else if (options.compute_groundtruth) {
        log("computing exact ground truth (k=" + std::to_string(gt_k) + "), this runs once...");
        timer.reset();
        ds.groundtruth = stream ? compute_groundtruth_stream(base_source, used, full_queries, ds.metric, gt_k, options.threads)
                                : compute_groundtruth(ds.base, full_queries, ds.metric, gt_k, options.threads);
        save_neighbors(cache, ds.groundtruth);
        log("ground truth computed in " + std::to_string(timer.seconds()) + " s, cached to " + cache.filename().string());
    } else {
        log("no ground truth available");
    }
    finish(ds);
    return ds;
}

}  // namespace vs
