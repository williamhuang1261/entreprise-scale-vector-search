#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

#include "vs/cluster.hpp"
#include "vs/experiments.hpp"
#include "vs/kmeans.hpp"
#include "vs/metrics.hpp"
#include "vs/system.hpp"

namespace vs {
namespace {

using namespace cluster;

std::string f(double v, int precision = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return buf;
}

struct Partition {
    std::vector<Matrix<float>> vectors;
    std::vector<std::vector<label_t>> ids;
    Matrix<float> centroids;  ///< cluster sharding only
};

/// random: a shuffled, perfectly balanced split. cluster: one k-means region per shard.
Partition partition(const Dataset& ds, std::size_t shards, const std::string& strategy, std::uint64_t seed) {
    const std::size_t n = ds.base.rows(), d = ds.base.dim();
    std::vector<std::uint32_t> owner(n);
    Partition p;
    if (strategy == "random") {
        std::vector<std::uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937_64 rng(seed);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (std::size_t i = 0; i < n; ++i) owner[perm[i]] = static_cast<std::uint32_t>(i % shards);
    } else if (strategy == "cluster") {
        Matrix<float> data = ds.base;
        if (ds.metric == Metric::Cosine) normalize_rows(data);
        KMeansOptions km;
        km.k = shards;
        km.seed = seed;
        km.spherical = ds.metric == Metric::Cosine;
        p.centroids = kmeans(data, km).centroids;
        if (ds.metric == Metric::Cosine) normalize_rows(p.centroids);
        assign_nearest(data, p.centroids, 0, owner);
    } else {
        throw std::invalid_argument("sharding must be random or cluster");
    }
    std::vector<std::vector<std::uint32_t>> rows(shards);
    for (std::size_t i = 0; i < n; ++i) rows[owner[i]].push_back(static_cast<std::uint32_t>(i));
    for (std::size_t s = 0; s < shards; ++s) {
        Matrix<float> m(rows[s].size(), d);
        std::vector<label_t> ids;
        for (std::size_t i = 0; i < rows[s].size(); ++i) {
            std::copy_n(ds.base.row(rows[s][i]), d, m.row(i));
            ids.push_back(rows[s][i]);
        }
        p.vectors.push_back(std::move(m));
        p.ids.push_back(std::move(ids));
    }
    return p;
}

double query_recall(const QueryResult& r, const Matrix<std::int32_t>& gt, std::size_t q, std::size_t k) {
    std::size_t hit = 0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            if (r.labels[i] >= 0 && r.labels[i] == gt.row(q)[j]) ++hit;
    return static_cast<double>(hit) / static_cast<double>(k);
}

LocalClusterSpec spec_for(const Dataset& ds, const ClusterOptions& o, const std::string& index_type, std::size_t replicas) {
    LocalClusterSpec spec;
    spec.exe = o.exe;
    spec.work_dir = o.work_dir;
    spec.metric = ds.metric;
    spec.index_type = index_type;
    spec.build_spec = index_type == o.index_type ? o.build_spec : "";
    spec.replicas = replicas;
    spec.cores = 1;
    return spec;
}

CoordinatorConfig coordinator_for(const LocalCluster& c, const Partition& p, const Dataset& ds, const std::string& search_spec,
                                  std::size_t probe) {
    CoordinatorConfig cfg;
    cfg.shards = c.ports();
    cfg.metric = ds.metric;
    cfg.search_spec = search_spec;
    if (!p.centroids.empty()) {
        cfg.centroids = p.centroids;
        cfg.probe = probe;
    }
    return cfg;
}

/// Queries one at a time from a single client, cycling through the query set `passes` times.
struct SequentialRun {
    std::vector<double> latency;
    double recall = 0, shards = 0, dist = 0, server_ms = 0, requests = 0, hedges = 0, retries = 0, partial = 0;
    std::vector<std::size_t> shard_load;
};
SequentialRun run_sequential(Coordinator& coord, const Dataset& ds, std::size_t k, std::size_t shards, std::size_t passes = 1,
                             std::size_t first = 0, std::size_t count = 0) {
    SequentialRun out;
    out.shard_load.assign(shards, 0);
    const std::size_t nq = ds.queries.rows(), total = count ? count : nq * passes;
    for (std::size_t i = 0; i < total; ++i) {
        const std::size_t q = (first + i) % nq;
        Timer t;
        const auto r = coord.search(ds.queries.row(q), ds.queries.dim(), k);
        out.latency.push_back(t.seconds());
        out.recall += query_recall(r, ds.groundtruth, q, k);
        out.shards += static_cast<double>(r.shards);
        out.dist += static_cast<double>(r.distance_computations);
        out.server_ms += r.server_seconds * 1e3;
        out.requests += static_cast<double>(r.requests);
        out.hedges += static_cast<double>(r.hedges);
        out.retries += static_cast<double>(r.retries);
        out.partial += r.failed_shards > 0;
        for (const auto s : r.shard_ids) ++out.shard_load[s];
    }
    const double n = static_cast<double>(total);
    for (double* v : {&out.recall, &out.shards, &out.dist, &out.server_ms, &out.requests, &out.hedges, &out.retries, &out.partial})
        *v /= n;
    return out;
}

double imbalance(const std::vector<std::size_t>& v) {
    const double mean = static_cast<double>(std::accumulate(v.begin(), v.end(), std::size_t{0})) / static_cast<double>(v.size());
    return mean > 0 ? static_cast<double>(*std::max_element(v.begin(), v.end())) / mean : 0;
}

std::vector<ExperimentRow> sharding(const Dataset& ds, const ClusterOptions& o) {
    std::vector<ExperimentRow> rows;
    for (const std::size_t shards : o.shard_counts)
        for (const std::string strategy : {"random", "cluster"}) {
            if (shards == 1 && strategy == "cluster") continue;
            const auto p = partition(ds, shards, strategy, o.seed);
            LocalCluster c(spec_for(ds, o, o.index_type, 1), p.vectors, p.ids);
            std::vector<std::size_t> sizes;
            for (const auto& v : p.vectors) sizes.push_back(v.rows());
            std::vector<std::size_t> probes{shards};
            if (strategy == "cluster") {
                probes.clear();
                for (std::size_t pr = 1; pr <= shards; pr *= 2) probes.push_back(pr);
            }
            for (const auto probe : probes) {
                Coordinator coord(coordinator_for(c, p, ds, o.search_spec, probe));
                (void)run_sequential(coord, ds, o.k, shards, 1, 0, std::min<std::size_t>(200, ds.queries.rows()));  // warm-up
                const auto r = run_sequential(coord, ds, o.k, shards);
                const auto lat = latency_stats(r.latency);
                rows.push_back({{"dataset", ds.name}, {"index", o.index_type}, {"search", o.search_spec},
                                {"shards", std::to_string(shards)}, {"sharding", strategy}, {"probe", std::to_string(probe)},
                                {"recall@10", f(r.recall)}, {"shards_per_query", f(r.shards, 2)},
                                {"dist_per_query", f(r.dist, 1)}, {"server_ms_per_query", f(r.server_ms, 4)},
                                {"lat_p50_ms", f(lat.p50_ms, 4)}, {"lat_p99_ms", f(lat.p99_ms, 4)},
                                {"size_imbalance", f(imbalance(sizes), 3)}, {"load_imbalance", f(imbalance(r.shard_load), 3)}});
            }
        }
    return rows;
}

/// P(the i-th global neighbor is among the top k' of its shard) under random sharding: its
/// rank inside the shard is 1 + Binomial(i - 1, 1/S).
double predicted_recall(std::size_t k, std::size_t shard_k, std::size_t shards) {
    const double p = 1.0 / static_cast<double>(shards);
    double total = 0;
    for (std::size_t i = 1; i <= k; ++i) {
        double prob = 0;
        for (std::size_t j = 0; j < std::min(shard_k, i); ++j) {
            // C(i-1, j) p^j (1-p)^(i-1-j)
            double c = 1;
            for (std::size_t t = 0; t < j; ++t) c = c * static_cast<double>(i - 1 - t) / static_cast<double>(t + 1);
            prob += c * std::pow(p, static_cast<double>(j)) * std::pow(1 - p, static_cast<double>(i - 1 - j));
        }
        total += prob;
    }
    return total / static_cast<double>(k);
}

std::vector<ExperimentRow> shard_k(const Dataset& ds, const ClusterOptions& o) {
    std::vector<ExperimentRow> rows;
    const std::size_t shards = o.shard_counts.back();
    for (const std::string strategy : {"random", "cluster"}) {
        const auto p = partition(ds, shards, strategy, o.seed);
        LocalCluster c(spec_for(ds, o, "flat", 1), p.vectors, p.ids);  // exact shards isolate the merge
        for (const std::size_t sk : {1, 2, 3, 4, 5, 6, 8, 10}) {
            if (sk > o.k) continue;
            auto cfg = coordinator_for(c, p, ds, "", shards);
            cfg.shard_k = sk;
            Coordinator coord(cfg);
            const auto r = run_sequential(coord, ds, o.k, shards);
            rows.push_back({{"dataset", ds.name}, {"shards", std::to_string(shards)}, {"sharding", strategy},
                            {"shard_k", std::to_string(sk)}, {"recall@10", f(r.recall)},
                            {"predicted_random", f(predicted_recall(o.k, sk, shards))},
                            {"results_transferred", std::to_string(sk * shards)}});
        }
    }
    return rows;
}

/// Closed loop: `clients` threads, each with its own coordinator, each sending its next query as
/// soon as the previous one returns.
struct LoadRun {
    double qps = 0, recall = 0, server_ms = 0, server_cpu_ms = 0, client_cpu_ms = 0;
    double hot_share = 0;  ///< fraction of all shard requests that went to the busiest shard
    LatencyStats lat;
};
LoadRun run_load(const LocalCluster& cluster, const CoordinatorConfig& base_cfg, const Dataset& ds, std::size_t k,
                 std::size_t clients, double seconds) {
    std::atomic<bool> go{false}, stop{false}, measure{false};
    std::vector<std::vector<double>> lat(clients);
    std::vector<double> recall(clients, 0), server(clients, 0);
    std::vector<std::vector<std::size_t>> load(clients, std::vector<std::size_t>(base_cfg.shards.size(), 0));
    std::vector<std::thread> threads;
    std::atomic<std::size_t> ready{0};
    for (std::size_t t = 0; t < clients; ++t)
        threads.emplace_back([&, t] {
            auto cfg = base_cfg;
            cfg.seed = base_cfg.seed + t;
            Coordinator coord(cfg);
            ++ready;
            while (!go) std::this_thread::yield();
            for (std::size_t i = t * 7919; !stop; ++i) {
                const std::size_t q = i % ds.queries.rows();
                Timer one;
                const auto r = coord.search(ds.queries.row(q), ds.queries.dim(), k);
                if (!measure) continue;
                lat[t].push_back(one.seconds());
                recall[t] += query_recall(r, ds.groundtruth, q, k);
                server[t] += r.server_seconds;
                for (const auto sh : r.shard_ids) ++load[t][sh];
            }
        });
    while (ready < clients) std::this_thread::yield();
    go = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // warm-up
    const double server_cpu0 = cluster.cpu_seconds(), client_cpu0 = process_cpu_seconds();
    measure = true;
    Timer timer;
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    measure = false;
    const double elapsed = timer.seconds();
    const double server_cpu = cluster.cpu_seconds() - server_cpu0, client_cpu = process_cpu_seconds() - client_cpu0;
    stop = true;
    for (auto& th : threads) th.join();
    LoadRun out;
    std::vector<double> all;
    double rsum = 0, ssum = 0;
    std::vector<std::size_t> shard_load(base_cfg.shards.size(), 0);
    for (std::size_t t = 0; t < clients; ++t) {
        for (std::size_t sh = 0; sh < shard_load.size(); ++sh) shard_load[sh] += load[t][sh];
        all.insert(all.end(), lat[t].begin(), lat[t].end());
        rsum += recall[t];
        ssum += server[t];
    }
    const double n = static_cast<double>(std::max<std::size_t>(1, all.size()));
    out.qps = static_cast<double>(all.size()) / elapsed;
    out.recall = rsum / n;
    out.server_ms = ssum / n * 1e3;
    // The CPU windows are slightly wider than the measured queries (in-flight ones at either end).
    out.server_cpu_ms = server_cpu / n * 1e3;
    out.client_cpu_ms = client_cpu / n * 1e3;
    out.lat = latency_stats(all);
    const auto total = std::accumulate(shard_load.begin(), shard_load.end(), std::size_t{0});
    out.hot_share = total ? static_cast<double>(*std::max_element(shard_load.begin(), shard_load.end())) / static_cast<double>(total) : 0;
    return out;
}

std::vector<ExperimentRow> scaling(const Dataset& ds, const ClusterOptions& o) {
    std::vector<ExperimentRow> rows;
    struct Config {
        std::string kind;
        std::size_t shards, replicas;
    };
    std::vector<Config> configs;
    for (const auto r : o.shard_counts) configs.push_back({"replicas", 1, r});
    for (const auto s : o.shard_counts)
        if (s > 1) configs.push_back({"random", s, 1});
    for (const auto s : o.shard_counts)
        if (s > 1) configs.push_back({"cluster", s, 1});
    for (const auto& cfg : configs) {
        const auto p = partition(ds, cfg.shards, cfg.kind == "cluster" ? "cluster" : "random", o.seed);
        LocalCluster c(spec_for(ds, o, o.index_type, cfg.replicas), p.vectors, p.ids);
        const std::size_t servers = cfg.shards * cfg.replicas;
        const std::size_t clients = o.clients ? o.clients : std::min<std::size_t>(48, 4 * servers);
        const auto r = run_load(c, coordinator_for(c, p, ds, o.search_spec, 1), ds, o.k, clients, o.duration_s);
        // Throughput if every server's search core were busy all the time, and if all of the
        // machine's cores were spent on this workload (search, networking and coordination).
        const double bound = static_cast<double>(servers) / (r.server_ms / 1e3);
        const double machine = static_cast<double>(system_info().logical_cpus) / ((r.server_cpu_ms + r.client_cpu_ms) / 1e3);
        // The busiest shard saturates first: its replicas (one search core each) serve hot_share of
        // all shard requests. Networking runs on other threads and is not limited to that core.
        const double hot = static_cast<double>(cfg.replicas) / (r.hot_share * r.server_ms / 1e3);
        rows.push_back({{"dataset", ds.name}, {"index", o.index_type}, {"search", o.search_spec}, {"layout", cfg.kind},
                        {"shards", std::to_string(cfg.shards)}, {"replicas", std::to_string(cfg.replicas)},
                        {"servers", std::to_string(servers)}, {"clients", std::to_string(clients)}, {"qps", f(r.qps, 0)},
                        {"lat_p50_ms", f(r.lat.p50_ms, 4)}, {"lat_p99_ms", f(r.lat.p99_ms, 4)}, {"recall@10", f(r.recall)},
                        {"search_ms_per_query", f(r.server_ms, 4)}, {"server_cpu_ms_per_query", f(r.server_cpu_ms, 4)},
                        {"client_cpu_ms_per_query", f(r.client_cpu_ms, 4)}, {"search_bound_qps", f(bound, 0)},
                        {"machine_bound_qps", f(machine, 0)}, {"hot_shard_share", f(r.hot_share, 3)},
                        {"hot_shard_bound_qps", f(hot, 0)}});
    }
    return rows;
}

std::vector<ExperimentRow> tail(const Dataset& ds, const ClusterOptions& o) {
    std::vector<ExperimentRow> rows;
    const std::size_t passes = std::max<std::size_t>(1, 5000 / ds.queries.rows());
    Faults faults;
    faults.straggler_prob = o.straggler_prob;
    faults.straggler_us = o.straggler_ms * 1e3;
    for (const std::size_t shards : {std::size_t{1}, o.shard_counts.back()}) {
        const auto p = partition(ds, shards, "random", o.seed);
        LocalCluster c(spec_for(ds, o, o.index_type, 2), p.vectors, p.ids);
        struct Case {
            bool faults;
            double hedge_ms;
        };
        std::vector<Case> cases{{false, 0}, {true, 0}};
        if (shards > 1)
            for (const double h : {0.5, 1.0, 2.0}) cases.push_back({true, h});
        for (const auto& cs : cases) {
            c.set_faults(cs.faults ? faults : Faults{});
            auto cfg = coordinator_for(c, p, ds, o.search_spec, shards);
            cfg.hedge_after_us = cs.hedge_ms * 1e3;
            Coordinator coord(cfg);
            (void)run_sequential(coord, ds, o.k, shards, 1, 0, std::min<std::size_t>(200, ds.queries.rows()));
            const auto r = run_sequential(coord, ds, o.k, shards, passes);
            std::vector<double> sorted = r.latency;
            std::sort(sorted.begin(), sorted.end());
            const auto lat = latency_stats(r.latency);
            rows.push_back({{"dataset", ds.name}, {"shards", std::to_string(shards)}, {"replicas", "2"},
                            {"stragglers", cs.faults ? f(o.straggler_prob * 100, 1) + "% x " + f(o.straggler_ms, 0) + " ms" : "none"},
                            {"hedge_after_ms", cs.hedge_ms > 0 ? f(cs.hedge_ms, 1) : "off"}, {"queries", std::to_string(r.latency.size())},
                            {"lat_p50_ms", f(lat.p50_ms, 3)}, {"lat_p95_ms", f(lat.p95_ms, 3)}, {"lat_p99_ms", f(lat.p99_ms, 3)},
                            {"lat_p999_ms", f(quantile(sorted, 0.999) * 1e3, 3)}, {"lat_max_ms", f(lat.max_ms, 3)},
                            {"extra_requests_pct", f(r.hedges / r.shards * 100, 2)}, {"recall@10", f(r.recall)}});
        }
    }
    return rows;
}

std::vector<ExperimentRow> failover(const Dataset& ds, const ClusterOptions& o) {
    std::vector<ExperimentRow> rows;
    const std::size_t shards = std::min<std::size_t>(4, o.shard_counts.back());
    const std::size_t half = std::min<std::size_t>(1000, ds.queries.rows());
    for (const std::size_t replicas : {1, 2}) {
        const auto p = partition(ds, shards, "random", o.seed);
        LocalCluster c(spec_for(ds, o, o.index_type, replicas), p.vectors, p.ids);
        Coordinator coord(coordinator_for(c, p, ds, o.search_spec, shards));
        for (const std::string phase : {"healthy", "after crash"}) {
            if (phase != "healthy") c.kill(0, 0);
            const auto r = run_sequential(coord, ds, o.k, shards, 1, 0, half);
            const auto lat = latency_stats(r.latency);
            rows.push_back({{"dataset", ds.name}, {"shards", std::to_string(shards)}, {"replicas", std::to_string(replicas)},
                            {"phase", phase}, {"queries", std::to_string(half)}, {"recall@10", f(r.recall)},
                            {"partial_results_pct", f(r.partial * 100, 1)}, {"retries", f(r.retries * static_cast<double>(half), 0)},
                            {"live_servers", std::to_string(coord.live_replicas())}, {"lat_p50_ms", f(lat.p50_ms, 4)},
                            {"lat_p99_ms", f(lat.p99_ms, 4)}, {"lat_max_ms", f(lat.max_ms, 4)}});
        }
    }
    return rows;
}

}  // namespace

std::vector<ExperimentRow> run_cluster_experiment(const Dataset& ds, const std::string& experiment, const ClusterOptions& o) {
    if (ds.groundtruth.empty()) throw std::invalid_argument("cluster: the dataset needs ground truth");
    if (experiment == "sharding") return sharding(ds, o);
    if (experiment == "shardk") return shard_k(ds, o);
    if (experiment == "scaling") return scaling(ds, o);
    if (experiment == "tail") return tail(ds, o);
    if (experiment == "failover") return failover(ds, o);
    throw std::invalid_argument("cluster: unknown experiment '" + experiment + "' (sharding, shardk, scaling, tail, failover)");
}

}  // namespace vs
