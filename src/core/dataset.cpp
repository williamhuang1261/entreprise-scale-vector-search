#include "vs/dataset.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

#include "vs/flat_index.hpp"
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
    m.base = required("base");
    m.queries = required("queries");
    if (kv.contains("groundtruth")) m.groundtruth = kv["groundtruth"];
    if (kv.contains("description")) m.description = kv["description"];
    return m;
}

void write_manifest(const DatasetManifest& m) {
    fs::create_directories(m.dir);
    std::ofstream out(m.dir / "dataset.ini");
    if (!m.description.empty()) out << "description=" << m.description << "\n";
    out << "metric=" << to_string(m.metric) << "\n";
    out << "base=" << m.base.string() << "\n";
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

Dataset load_dataset(const fs::path& data_dir, const std::string& name, const LoadOptions& options) {
    const auto manifest = read_manifest(data_dir / name);
    auto log = [&](const std::string& msg) {
        if (options.verbose) std::cerr << "[dataset " << name << "] " << msg << "\n";
    };

    Dataset ds;
    ds.name = manifest.name;
    ds.metric = manifest.metric;

    Timer timer;
    ds.base = load_vectors(manifest.dir / manifest.base, options.max_base);
    ds.queries = load_vectors(manifest.dir / manifest.queries, options.max_queries);
    if (ds.base.dim() != ds.queries.dim())
        throw std::runtime_error("dataset '" + name + "': base and query dimensions differ");
    log("loaded " + std::to_string(ds.base.rows()) + " base, " + std::to_string(ds.queries.rows()) + " queries, dim " +
        std::to_string(ds.base.dim()) + " in " + std::to_string(timer.seconds()) + " s");

    // The shipped ground truth is only valid for the full base set.
    const bool base_truncated = ds.base.rows() < count_rows(manifest.dir / manifest.base);
    if (!manifest.groundtruth.empty() && !base_truncated) {
        ds.groundtruth = load_neighbors(manifest.dir / manifest.groundtruth, ds.queries.rows());
        if (ds.groundtruth.rows() < ds.queries.rows())
            throw std::runtime_error("dataset '" + name + "': ground truth has fewer rows than queries");
        return ds;
    }

    const std::size_t gt_k = std::min(options.gt_k, ds.base.rows());
    const auto cache = manifest.dir / ("gt.n" + std::to_string(ds.base.rows()) + ".q" + std::to_string(ds.queries.rows()) +
                                       ".k" + std::to_string(gt_k) + "." + std::string(to_string(ds.metric)) + ".ibin");
    if (fs::exists(cache)) {
        ds.groundtruth = load_neighbors(cache);
        log("ground truth from cache " + cache.filename().string());
    } else if (options.compute_groundtruth) {
        log("computing exact ground truth (k=" + std::to_string(gt_k) + "), this runs once...");
        timer.reset();
        ds.groundtruth = compute_groundtruth(ds.base, ds.queries, ds.metric, gt_k, options.threads);
        save_neighbors(cache, ds.groundtruth);
        log("ground truth computed in " + std::to_string(timer.seconds()) + " s, cached to " + cache.filename().string());
    } else {
        log("no ground truth available");
    }
    return ds;
}

}  // namespace vs
