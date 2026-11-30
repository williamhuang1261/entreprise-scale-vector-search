// vsearch: command-line entry point for building, searching and benchmarking indexes.

#include <csignal>
#include <cstdio>
#include <cstring>
#include <random>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include "args.hpp"
#include "vs/bench.hpp"
#include "vs/cluster.hpp"
#include "vs/dataset.hpp"
#include "vs/disk.hpp"
#include "vs/experiments.hpp"
#include "vs/index.hpp"
#include "vs/io.hpp"
#include "vs/membw.hpp"
#include "vs/metrics.hpp"
#include "vs/parallel.hpp"
#include "vs/synthetic.hpp"
#include "vs/system.hpp"

namespace fs = std::filesystem;
using vs::cli::Args;

namespace {

constexpr const char* kUsage = R"(vsearch - vector search experiments

usage: vsearch <command> [options]

commands:
  info                         system, registered indexes and available datasets
  generate                     create a synthetic dataset with exact ground truth
      --name=NAME --kind=gaussian|clustered --n=100k --nq=1k --dim=128
      [--clusters=100] [--spread=1.0] [--metric=l2] [--seed=42] [--gt-k=100]
  convert --in=FILE --out=FILE [--max-rows=N]
                               convert between .fvecs/.bvecs/.fbin/.u8bin (vectors)
                               or .ivecs/.ibin (neighbors)
  groundtruth --dataset=NAME   compute and cache exact neighbors for a (sub)set
      [--k=100] [--verify=N]   --verify re-checks N queries of the shipped ground truth
  build --dataset=NAME --index=TYPE --out=FILE [--build=k=v,...]
  search --dataset=NAME --index-file=FILE [--k=10] [--search=k=v,...]
  membw [--size=2G] [--threads=1,4,10] [--repeats=5]
                               streaming read bandwidth (the roofline for brute force)
  memlat [--max=1G]            latency of dependent random loads by working-set size (caches, DRAM)
  iobench [--size=1G] [--block=4096] [--depths=1,2,4,...] [--file=data/iobench.tmp]
                               SSD random-read IOPS and latency, file cache bypassed (temp file removed)
  filter --dataset=NAME [--index=hnsw] [--mode=random|near|far] [--selectivity=0.5,0.1,0.01,0.001]
                               filtered search: pre-filter, in-filter, post-filter and adaptive strategies
  churn --dataset=NAME [--index=vamana] [--rounds=10] [--churn=0.1] [--consolidate-every=1]
                               delete + insert rounds; recall vs. a fresh rebuild after each round
  hybrid --dataset=NAME [--index=flat] [--depth=100] [--weights=0.3,0.5,0.7]
                               BM25, vector, RRF and linear fusion scored on relevance judgments
  walbench [--records=2000] [--modes=none,fsync,fullfsync] [--groups=1,10,100]
                               write-ahead-log append cost per durability level
  serve --vectors=F.fbin --ids=F.ibin [--index=hnsw] [--metric=l2] [--cores=1] [--port=0]
                               run one shard server (prints "ready PORT")
  cluster --dataset=NAME [--experiment=sharding,shardk,scaling,tail,failover] [--shards=1,2,4,8]
                               distributed search on a local cluster of shard-server processes
  adaptive --dataset=NAME [--experiment=effort,difficulty] [--ef0=16] [--target=1.0]
                               per-query search effort on HNSW: fixed ef, patience, learned ef, oracle
  routing --dataset=NAME [--partitions=8,32]
                               which partitions hold a query's neighbors: centroids vs. a learned router
  bench --dataset=NAME --index=TYPE  full benchmark: recall, QPS, latency, memory
      [--build=k=v,...]        index build parameters
      [--search=k=v1|v2,...]   search parameter sweep (cartesian product)
      [--k=10] [--repeats=3] [--warmup=1] [--latency-queries=1000] [--latency-threads=1]
      [--qos=default|interactive|background] [--save-index=FILE] [--index-file=FILE]
      [--csv=results/<dataset>.csv] [--jsonl=FILE] [--no-csv] [--per-query=FILE]

common options:
  --data-dir=DIR     dataset root (default: $VS_DATA_DIR or ./data)
  --threads=N        worker threads, 0 = all (default 0)
  --max-base=N       use only the first N base vectors (accepts 10k, 1M, ..., or all).
                     Default: $VS_MAX_BASE if set, otherwise 10000
  --max-queries=N    use only the first N queries
  --dims=N           keep the first N dimensions of every vector (Matryoshka truncation);
                     recall is still measured against the full-dimension ground truth
  --stream           bench: do not load the base set, stream it into the index
                     (datasets with base_url= always stream) [--stream-train=1M] [--stream-chunk=1M]
)";

fs::path data_dir(const Args& args) {
    if (args.has("data-dir")) return args.get("data-dir");
    if (const char* env = std::getenv("VS_DATA_DIR")) return env;
    return "data";
}

std::string require(const Args& args, const std::string& key) {
    auto value = args.get(key);
    if (value.empty()) throw std::invalid_argument("missing required option --" + key);
    return value;
}

vs::LoadOptions load_options(const Args& args, bool need_groundtruth) {
    vs::LoadOptions o;
    // Every run uses at most 10,000 base vectors unless told otherwise (--max-base or
    // $VS_MAX_BASE; "all" lifts the cap).
    o.max_base = args.get_size("max-base", vs::cli::default_max_base());
    if (o.max_base != vs::kAllRows && !args.has("max-base"))
        std::cerr << "[cap] using at most " << o.max_base << " base vectors (set --max-base=N or VS_MAX_BASE=N; 'all' for no cap)\n";
    o.max_queries = args.get_size("max-queries", vs::kAllRows);
    o.threads = args.get_size("threads", 0);
    o.compute_groundtruth = need_groundtruth;
    o.dims = args.get_size("dims", 0);
    o.stream = args.flag("stream");
    return o;
}

int cmd_info(const Args& args) {
    const auto dir = data_dir(args);
    args.finish();
    const auto sys = vs::system_info();
    std::cout << "system\n"
              << "  cpu         " << sys.cpu << "\n"
              << "  cores       " << sys.logical_cpus << " logical";
    if (sys.performance_cores)
        std::cout << " (" << sys.performance_cores << " performance + " << sys.efficiency_cores << " efficiency)";
    std::cout << "\n  memory      " << vs::format_bytes(static_cast<double>(sys.memory_bytes)) << "\n"
              << "  os          " << sys.os << "\n"
              << "  git commit  " << sys.git_commit << "\n\nindexes\n";
    for (const auto& info : vs::list_indexes()) {
        std::cout << "  " << info.name << "  " << info.description << "\n"
                  << "      build params:  " << info.build_params << "\n"
                  << "      search params: " << info.search_params << "\n";
    }
    std::cout << "\ndatasets in " << fs::absolute(dir).string() << "\n";
    const auto datasets = vs::list_datasets(dir);
    if (datasets.empty()) std::cout << "  (none - run scripts/fetch_datasets.sh or `vsearch generate`)\n";
    for (const auto& m : datasets) {
        std::cout << "  " << m.name << "  metric=" << vs::to_string(m.metric);
        try {
            if (!m.base_url.empty()) std::cout << "  base=" << m.base_rows << " (streamed)";
            else std::cout << "  base=" << std::min(vs::count_rows(m.dir / m.base), m.base_rows ? m.base_rows : vs::kAllRows);
            std::cout << "  queries=" << vs::count_rows(m.dir / m.queries);
        } catch (const std::exception&) {
            std::cout << "  (files missing)";
        }
        if (!m.description.empty()) std::cout << "  " << m.description;
        std::cout << "\n";
    }
    return 0;
}

int cmd_generate(const Args& args) {
    vs::SyntheticSpec spec;
    const auto name = require(args, "name");
    spec.kind = args.get("kind", spec.kind);
    spec.n = args.get_size("n", spec.n);
    spec.nq = args.get_size("nq", spec.nq);
    spec.dim = args.get_size("dim", spec.dim);
    spec.clusters = args.get_size("clusters", spec.clusters);
    spec.cluster_spread = args.get_double("spread", spec.cluster_spread);
    spec.seed = args.get_size("seed", spec.seed);
    spec.metric = vs::parse_metric(args.get("metric", "l2"));
    const auto gt_k = args.get_size("gt-k", 100);
    const auto threads = args.get_size("threads", 0);
    const auto dir = data_dir(args);
    args.finish();

    vs::Timer t;
    vs::write_synthetic_dataset(dir, name, spec, gt_k, threads);
    std::cout << "wrote " << (dir / name).string() << " in " << t.seconds() << " s\n";
    return 0;
}

int cmd_convert(const Args& args) {
    const fs::path in = require(args, "in");
    const fs::path out = require(args, "out");
    const auto max_rows = args.get_size("max-rows", vs::kAllRows);
    args.finish();
    const auto ext = in.extension().string();
    if (ext == ".ivecs" || ext == ".ibin") {
        const auto m = vs::load_neighbors(in, max_rows);
        vs::save_neighbors(out, m);
        std::cout << "wrote " << m.rows() << " x " << m.dim() << " neighbors to " << out.string() << "\n";
    } else {
        const auto m = vs::load_vectors(in, max_rows);
        vs::save_vectors(out, m);
        std::cout << "wrote " << m.rows() << " x " << m.dim() << " vectors to " << out.string() << "\n";
    }
    return 0;
}

int cmd_groundtruth(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, true);
    options.gt_k = args.get_size("k", 100);
    const auto verify = args.get_size("verify", 0);
    const auto dir = data_dir(args);
    args.finish();

    const auto ds = vs::load_dataset(dir, name, options);
    std::cout << "ground truth: " << ds.groundtruth.rows() << " queries x " << ds.groundtruth.dim() << " neighbors\n";
    if (verify > 0) {
        // Recompute exact neighbors for a few queries and compare with the stored ground truth.
        const auto nq = std::min(verify, ds.queries.rows());
        const auto k = std::min<std::size_t>(ds.groundtruth.dim(), 10);
        const auto fresh = vs::compute_groundtruth(ds.base, ds.queries.view().slice(0, nq), ds.metric, k, options.threads);
        vs::SearchResult as_result(nq, k);
        for (std::size_t i = 0; i < nq * k; ++i) as_result.labels[i] = fresh.data()[i];
        const double agreement = vs::recall_at_k(as_result, ds.groundtruth, k);
        std::cout << "verify: recomputed top-" << k << " for " << nq << " queries, agreement with stored = " << agreement
                  << (agreement > 0.999 ? "  OK" : "  MISMATCH (ties or wrong metric/file?)") << "\n";
        if (agreement <= 0.999) return 2;
    }
    return 0;
}

int cmd_build(const Args& args) {
    const auto name = require(args, "dataset");
    const auto type = require(args, "index");
    const fs::path out = require(args, "out");
    const auto options = load_options(args, false);
    const auto spec = args.get("build");
    const auto dir = data_dir(args);
    args.finish();

    const auto ds = vs::load_dataset(dir, name, options);
    vs::IndexConfig config{ds.metric, ds.base.dim(), options.threads, vs::Params::parse(spec)};
    vs::Timer t;
    auto index = vs::make_index(type, config);
    index->build(ds.base);
    const auto seconds = t.seconds();
    index->save(out);
    std::cout << "built " << type << " over " << index->size() << " vectors in " << seconds << " s, saved to "
              << out.string() << " (" << vs::format_bytes(static_cast<double>(fs::file_size(out))) << ")\n";
    return 0;
}

int cmd_membw(const Args& args) {
    const auto bytes = args.get_size("size", 2'000'000'000);
    const auto repeats = args.get_size("repeats", 5);
    const auto list = args.get("threads", "1,2,4,6,8,10");
    args.finish();
    std::cout << "streaming read bandwidth over " << vs::format_bytes(static_cast<double>(bytes)) << "\n"
              << "threads  best GB/s  mean GB/s\n";
    std::size_t start = 0;
    while (start <= list.size()) {
        const auto comma = list.find(',', start);
        const auto item = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const auto r = vs::measure_read_bandwidth(bytes, std::stoul(item), repeats);
        std::printf("%7zu  %9.1f  %9.1f\n", r.threads, r.best_gbps, r.mean_gbps);
        std::fflush(stdout);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return 0;
}

int cmd_memlat(const Args& args) {
    const auto max_bytes = args.get_size("max", 1'000'000'000);
    const auto accesses = args.get_size("accesses", 20'000'000);
    args.finish();
    std::cout << "dependent random loads (pointer chasing), 128-byte lines\n"
              << "working set   ns/access\n";
    for (const auto& p : vs::memory_latency(16 * 1024, max_bytes, accesses))
        std::printf("%11s   %9.2f\n", vs::format_bytes(static_cast<double>(p.working_set_bytes)).c_str(), p.ns_per_access);
    return 0;
}

int cmd_iobench(const Args& args) {
    const std::string path = args.get("file", "data/iobench.tmp");
    const auto size = args.get_size("size", 1'000'000'000);
    const auto block = args.get_size("block", 4096);
    const auto seconds = args.get_double("seconds", 3.0);
    const auto list = args.get("depths", "1,2,4,8,16,32,64");
    args.finish();
    std::vector<std::size_t> depths;
    for (std::size_t start = 0; start <= list.size();) {
        const auto comma = list.find(',', start);
        depths.push_back(std::stoul(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    const bool created = !fs::exists(path) || fs::file_size(path) < size;
    if (created) {  // random content, so no layer can compress or deduplicate it
        std::vector<std::uint8_t> data(size);
        std::mt19937_64 rng(3);
        for (std::size_t i = 0; i + 8 <= size; i += 8) {
            const auto v = rng();
            std::memcpy(data.data() + i, &v, 8);
        }
        vs::write_file(path, data);
    }
    std::cout << "random " << block << "-byte reads, file cache bypassed, " << vs::format_bytes(static_cast<double>(size))
              << " file\nqueue depth      IOPS     MB/s   mean us    p50 us    p99 us\n";
    for (const auto& p : vs::ssd_random_reads(path, block, depths, seconds))
        std::printf("%11zu  %8.0f  %7.1f  %8.1f  %8.1f  %8.1f\n", p.queue_depth, p.iops, p.mb_per_s, p.mean_us, p.p50_us, p.p99_us);
    if (created) fs::remove(path);
    return 0;
}

std::vector<double> parse_doubles(const std::string& list) {
    std::vector<double> out;
    for (std::size_t start = 0; start <= list.size();) {
        const auto comma = list.find(',', start);
        out.push_back(std::stod(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

std::vector<std::string> parse_words(const std::string& list) {
    std::vector<std::string> out;
    for (std::size_t start = 0; start <= list.size();) {
        const auto comma = list.find(',', start);
        out.push_back(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

/// Shared tail of the experiment commands: print, then append to a CSV unless --no-csv.
int report(const std::vector<vs::ExperimentRow>& rows, const Args& args, const std::string& default_csv) {
    std::cout << "\n" << vs::format_rows(rows);
    if (!args.flag("no-csv")) {
        const fs::path csv = args.get("csv", default_csv);
        vs::append_rows_csv(csv, rows);
        std::cout << "\nappended " << rows.size() << " row(s) to " << csv.string() << "\n";
    }
    return 0;
}

int cmd_filter(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, false);
    vs::FilterOptions o;
    o.selectivities = parse_doubles(args.get("selectivity", "0.5,0.1,0.01,0.001"));
    o.mode = args.get("mode", o.mode);
    o.index_type = args.get("index", o.index_type);
    o.build_spec = args.get("build");
    o.search_spec = args.get("search", o.search_spec);
    o.k = args.get_size("k", o.k);
    o.threads = options.threads;
    o.latency_queries = args.get_size("latency-queries", o.latency_queries);
    o.adaptive_threshold = args.get_double("adaptive-threshold", o.adaptive_threshold);
    const auto dir = data_dir(args);
    const auto rows = vs::run_filter_experiment(vs::load_dataset(dir, name, options), o);
    const auto status = report(rows, args, "results/filter.csv");
    args.finish();
    return status;
}

int cmd_churn(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, false);
    vs::ChurnOptions o;
    o.index_type = args.get("index", o.index_type);
    o.build_spec = args.get("build");
    o.search_spec = args.get("search", o.search_spec);
    o.initial_fraction = args.get_double("initial", o.initial_fraction);
    o.churn_fraction = args.get_double("churn", o.churn_fraction);
    o.rounds = args.get_size("rounds", o.rounds);
    o.consolidate_every = args.get_size("consolidate-every", o.consolidate_every);
    o.compare_rebuild = !args.flag("no-rebuild");
    o.k = args.get_size("k", o.k);
    o.threads = options.threads;
    const auto dir = data_dir(args);
    const auto rows = vs::run_churn_experiment(vs::load_dataset(dir, name, options), o);
    const auto status = report(rows, args, "results/churn.csv");
    args.finish();
    return status;
}

int cmd_hybrid(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, false);
    vs::HybridOptions o;
    o.index_type = args.get("index", o.index_type);
    o.build_spec = args.get("build");
    o.search_spec = args.get("search");
    o.depth = args.get_size("depth", o.depth);
    o.weights = parse_doubles(args.get("weights", "0.3,0.5,0.7"));
    o.threads = options.threads;
    const auto dir = data_dir(args);
    auto ds = vs::load_dataset(dir, name, options);
    const auto rows = vs::run_hybrid_experiment(dir, name, ds, o);
    const auto status = report(rows, args, "results/hybrid.csv");
    args.finish();
    return status;
}

int cmd_walbench(const Args& args) {
    vs::WalBenchOptions o;
    o.records = args.get_size("records", o.records);
    o.dim = args.get_size("dim", o.dim);
    o.modes = parse_words(args.get("modes", "none,fsync,fullfsync"));
    std::vector<std::size_t> groups;
    for (const double g : parse_doubles(args.get("groups", "1,10,100"))) groups.push_back(static_cast<std::size_t>(g));
    o.groups = groups;
    o.path = args.get("file", o.path);
    const auto rows = vs::run_wal_benchmark(o);
    const auto status = report(rows, args, "results/walbench.csv");
    args.finish();
    return status;
}

int cmd_serve(const Args& args) {
    const auto vectors = vs::load_vectors(require(args, "vectors"));
    const auto ids = vs::load_neighbors(require(args, "ids"));
    const auto metric = vs::parse_metric(args.get("metric", "l2"));
    const auto type = args.get("index", "hnsw");
    const auto build = args.get("build");
    const auto cores = args.get_size("cores", 1);
    const auto port = static_cast<std::uint16_t>(args.get_size("port", 0));
    const auto threads = args.get_size("threads", 0);
    args.finish();
    auto index = vs::make_index(type, {metric, vectors.dim(), threads, vs::Params::parse(build)});
    index->build(vectors);
    std::vector<vs::label_t> global(ids.data(), ids.data() + ids.rows() * ids.dim());
    std::signal(SIGPIPE, SIG_IGN);
    vs::cluster::ShardServer server(std::move(index), std::move(global), cores);
    std::cout << "ready " << server.start(port) << std::endl;
    server.wait();
    return 0;
}

int cmd_cluster(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, true);
    vs::ClusterOptions o;
    o.index_type = args.get("index", o.index_type);
    o.build_spec = args.get("build");
    o.search_spec = args.get("search", o.search_spec);
    o.shard_counts.clear();
    for (const double s : parse_doubles(args.get("shards", "1,2,4,8"))) o.shard_counts.push_back(static_cast<std::size_t>(s));
    o.k = args.get_size("k", o.k);
    o.clients = args.get_size("clients", 0);
    o.duration_s = args.get_double("duration", o.duration_s);
    o.straggler_prob = args.get_double("straggler-prob", o.straggler_prob);
    o.straggler_ms = args.get_double("straggler-ms", o.straggler_ms);
    o.exe = vs::cluster::current_executable();
    o.work_dir = args.get("work-dir", (data_dir(args) / "cluster-tmp").string());
    const auto experiments = parse_words(args.get("experiment", "sharding,shardk,scaling,tail,failover"));
    const std::string prefix = args.get("csv-prefix", "results/cluster-");
    const bool csv = !args.flag("no-csv");
    const auto dir = data_dir(args);
    args.finish();
    const auto ds = vs::load_dataset(dir, name, options);
    for (const auto& experiment : experiments) {
        std::cerr << "[cluster] " << experiment << "\n";
        const auto rows = vs::run_cluster_experiment(ds, experiment, o);
        std::cout << "\n" << experiment << "\n" << vs::format_rows(rows);
        if (csv) {
            const fs::path path = prefix + experiment + ".csv";
            vs::append_rows_csv(path, rows);
            std::cout << "appended " << rows.size() << " row(s) to " << path.string() << "\n";
        }
    }
    std::filesystem::remove_all(o.work_dir);
    return 0;
}

int cmd_adaptive(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, true);
    vs::AdaptiveExperimentOptions o;
    o.build_spec = args.get("build");
    o.k = args.get_size("k", o.k);
    o.ef0 = args.get_size("ef0", o.ef0);
    o.target = args.get_double("target", o.target);
    o.threads = options.threads;
    const auto experiments = parse_words(args.get("experiment", "effort,difficulty"));
    const std::string prefix = args.get("csv-prefix", "results/adaptive-");
    const bool csv = !args.flag("no-csv");
    const auto dir = data_dir(args);
    args.finish();
    const auto ds = vs::load_dataset(dir, name, options);
    const auto results = vs::run_adaptive_experiments(ds, experiments, o);
    for (std::size_t i = 0; i < experiments.size(); ++i) {
        const auto& experiment = experiments[i];
        const auto& rows = results[i];
        std::cout << "\n" << experiment << "\n" << vs::format_rows(rows);
        if (csv) {
            const fs::path path = prefix + experiment + ".csv";
            vs::append_rows_csv(path, rows);
            std::cout << "appended " << rows.size() << " row(s) to " << path.string() << "\n";
        }
    }
    return 0;
}

int cmd_routing(const Args& args) {
    const auto name = require(args, "dataset");
    auto options = load_options(args, true);
    vs::RoutingOptions o;
    o.partitions.clear();
    for (const double p : parse_doubles(args.get("partitions", "8,32"))) o.partitions.push_back(static_cast<std::size_t>(p));
    o.k = args.get_size("k", o.k);
    o.hidden = args.get_size("hidden", o.hidden);
    o.epochs = args.get_size("epochs", o.epochs);
    o.threads = options.threads;
    const auto dir = data_dir(args);
    const auto ds = vs::load_dataset(dir, name, options);
    const auto rows = vs::run_routing_experiment(ds, o);
    const auto status = report(rows, args, "results/routing.csv");
    args.finish();
    return status;
}

int cmd_bench(const Args& args, bool quick) {
    const auto name = require(args, "dataset");
    const auto options = load_options(args, true);
    vs::BenchOptions o;
    o.k = args.get_size("k", 10);
    o.threads = options.threads;
    o.search_spec = args.get("search");
    if (quick) {
        o.index_file = require(args, "index-file");
        o.repeats = 1;
        o.warmup = 0;
        o.latency_queries = 0;
    } else {
        o.index_file = args.get("index-file");
        o.index_type = o.index_file.empty() ? require(args, "index") : args.get("index", "");
        o.build_spec = args.get("build");
        o.repeats = args.get_size("repeats", o.repeats);
        o.warmup = args.get_size("warmup", o.warmup);
        o.latency_queries = args.get_size("latency-queries", o.latency_queries);
        o.latency_threads = args.get_size("latency-threads", o.latency_threads);
        o.release_base = true;  // the CLI never needs the base vectors after the build
        o.qos = args.get("qos", o.qos);
        if (args.has("save-index")) o.save_index = fs::path(args.get("save-index"));
        o.per_query = args.get("per-query");
        o.stream_train = args.get_size("stream-train", o.stream_train);
        o.stream_chunk = args.get_size("stream-chunk", o.stream_chunk);
    }
    const bool no_csv = !quick && args.flag("no-csv");
    const fs::path csv = quick ? fs::path() : fs::path(args.get("csv", "results/" + name + ".csv"));
    const fs::path jsonl = quick ? fs::path() : fs::path(args.get("jsonl"));
    const auto dir = data_dir(args);
    args.finish();
    vs::set_thread_qos(o.qos);  // validate early, before loading data

#if !defined(__OPTIMIZE__)
    std::cerr << "warning: this is an unoptimized build; timings are not meaningful (use -DCMAKE_BUILD_TYPE=Release)\n";
#endif
    auto ds = vs::load_dataset(dir, name, options);
    const std::size_t n = ds.size(), dim = ds.dim();
    const auto rows = vs::run_benchmark(ds, o);
    std::cout << "\n" << ds.name << "  n=" << n << "  dim=" << dim << "  nq=" << ds.queries.rows()
              << "  k=" << o.k << "  threads=" << vs::resolve_threads(o.threads) << "\n\n"
              << vs::format_table(rows);
    if (!quick && !no_csv) {
        vs::append_csv(csv, rows);
        std::cout << "\nappended " << rows.size() << " row(s) to " << csv.string() << "\n";
    }
    if (!jsonl.empty()) vs::append_jsonl(jsonl, rows);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << kUsage;
        return 1;
    }
    const std::string command = argv[1];
    try {
        const Args args(argc, argv, 2);
        if (!args.positional().empty()) throw std::invalid_argument("unexpected argument '" + args.positional().front() + "'");
        if (command == "help" || command == "--help" || command == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (command == "info") return cmd_info(args);
        if (command == "generate") return cmd_generate(args);
        if (command == "convert") return cmd_convert(args);
        if (command == "groundtruth") return cmd_groundtruth(args);
        if (command == "build") return cmd_build(args);
        if (command == "search") return cmd_bench(args, true);
        if (command == "bench") return cmd_bench(args, false);
        if (command == "membw") return cmd_membw(args);
        if (command == "memlat") return cmd_memlat(args);
        if (command == "iobench") return cmd_iobench(args);
        if (command == "filter") return cmd_filter(args);
        if (command == "churn") return cmd_churn(args);
        if (command == "hybrid") return cmd_hybrid(args);
        if (command == "walbench") return cmd_walbench(args);
        if (command == "serve") return cmd_serve(args);
        if (command == "cluster") return cmd_cluster(args);
        if (command == "adaptive") return cmd_adaptive(args);
        if (command == "routing") return cmd_routing(args);
        std::cerr << "unknown command '" << command << "'\n\n" << kUsage;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
