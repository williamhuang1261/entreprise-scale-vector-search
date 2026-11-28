#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/cluster.hpp"
#include "vs/dataset.hpp"
#include "vs/flat_index.hpp"
#include "vs/synthetic.hpp"

#include <chrono>
#include <filesystem>
#include <memory>

using namespace vs;
using namespace vs::cluster;

namespace {

struct TestCluster {
    Matrix<float> base, queries;
    std::vector<std::vector<std::unique_ptr<ShardServer>>> servers;  // [shard][replica]
    std::vector<std::vector<std::uint16_t>> ports;

    TestCluster(std::size_t shards, std::size_t replicas, std::size_t n = 2000, std::size_t dim = 16) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = dim;
        spec.clusters = 20;
        spec.seed = 3;
        base = generate_vectors(spec, n, 1);
        queries = generate_vectors(spec, 30, 2);
        servers.resize(shards);
        ports.resize(shards);
        for (std::size_t s = 0; s < shards; ++s) {
            // Shard s holds rows s, s + shards, s + 2 * shards, ...
            std::vector<label_t> ids;
            for (std::size_t i = s; i < n; i += shards) ids.push_back(static_cast<label_t>(i));
            Matrix<float> part(ids.size(), dim);
            for (std::size_t i = 0; i < ids.size(); ++i) std::copy_n(base.row(static_cast<std::size_t>(ids[i])), dim, part.row(i));
            for (std::size_t r = 0; r < replicas; ++r) {
                auto index = std::make_unique<FlatIndex>(IndexConfig{Metric::L2, dim, 1, {}});
                index->build(part);
                servers[s].push_back(std::make_unique<ShardServer>(std::move(index), ids, 1, 4));
                ports[s].push_back(servers[s].back()->start());
            }
        }
    }

    CoordinatorConfig config() const {
        CoordinatorConfig c;
        c.shards = ports;
        return c;
    }

    std::vector<label_t> exact(std::size_t q, std::size_t k) const {
        FlatIndex flat({Metric::L2, base.dim(), 1, {}});
        flat.build(base);
        const auto r = flat.search(queries.view().slice(q, q + 1), k, {1, {}});
        return r.labels;
    }
};

double elapsed_ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

TEST_CASE("cluster: frames, info and errors over the wire") {
    TestCluster c(1, 1, 100);
    Client client(c.ports[0][0]);
    CHECK(client.info_size() == 100);
    Frame bad{kSearch, 0, {1, 2, 3}};
    CHECK_THROWS(client.call(bad));  // malformed payload: an error response, the connection survives
    CHECK(client.info_size() == 100);
    CHECK_THROWS(client.call({99, 0, {}}));
}

TEST_CASE("cluster: scatter-gather over exact shards equals exact search; per-shard k trades recall") {
    TestCluster c(4, 1);
    Coordinator coord(c.config());
    for (std::size_t q = 0; q < c.queries.rows(); ++q) {
        const auto r = coord.search(c.queries.row(q), c.queries.dim(), 10);
        CHECK(r.labels == c.exact(q, 10));
        CHECK(r.shards == 4);
        CHECK(r.requests == 4);
        CHECK(r.failed_shards == 0);
        CHECK(r.distance_computations == 2000);
    }
    auto cfg = c.config();
    cfg.shard_k = 1;  // only each shard's best: at most 4 of the global top 10
    Coordinator thin(cfg);
    const auto r = thin.search(c.queries.row(0), c.queries.dim(), 10);
    CHECK(std::count_if(r.labels.begin(), r.labels.end(), [](label_t l) { return l >= 0; }) == 4);
}

TEST_CASE("cluster: routing with centroids queries only the nearest shards") {
    TestCluster c(4, 1);
    auto cfg = c.config();
    cfg.centroids = Matrix<float>(4, c.base.dim());
    for (std::size_t s = 0; s < 4; ++s) std::copy_n(c.base.row(s), c.base.dim(), cfg.centroids.row(s));
    cfg.probe = 2;
    Coordinator coord(cfg);
    const auto r = coord.search(c.queries.row(0), c.queries.dim(), 10);
    CHECK(r.shards == 2);
    CHECK(r.shard_ids == coord.route(c.queries.row(0), c.queries.dim()));
    CHECK(r.distance_computations == 1000);
}

TEST_CASE("cluster: a dead replica fails over; a dead shard gives partial results") {
    TestCluster c(2, 2);
    Coordinator coord(c.config());
    CHECK(coord.live_replicas() == 4);
    c.servers[0][0]->stop();
    c.servers[0][0].reset();
    for (std::size_t q = 0; q < 6; ++q) {  // rotation reaches the dead replica within two queries
        const auto r = coord.search(c.queries.row(q), c.queries.dim(), 10);
        CHECK(r.labels == c.exact(q, 10));
        CHECK(r.failed_shards == 0);
    }
    CHECK(coord.live_replicas() == 3);
    c.servers[0][1]->stop();
    c.servers[0][1].reset();
    const auto r = coord.search(c.queries.row(0), c.queries.dim(), 10);
    CHECK(r.failed_shards == 1);
    for (const auto l : r.labels)
        if (l >= 0) CHECK(l % 2 == 1);  // only shard 1's vectors are left
}

TEST_CASE("cluster: hedged requests route around a straggler") {
    TestCluster c(1, 2, 500);
    Faults slow;
    slow.straggler_prob = 1.0;
    slow.straggler_us = 300000;  // replica 0 always takes 300 ms
    c.servers[0][0]->set_faults(slow);
    auto cfg = c.config();
    cfg.hedge_after_us = 5000;
    Coordinator hedged(cfg);
    for (std::size_t q = 0; q < 4; ++q) {
        const auto t = std::chrono::steady_clock::now();
        const auto r = hedged.search(c.queries.row(q), c.queries.dim(), 10);
        CHECK(elapsed_ms(t) < 150);
        CHECK(r.labels == c.exact(q, 10));
    }
    cfg.hedge_after_us = 0;
    cfg.seed = 0;  // start on the slow replica
    Coordinator plain(cfg);
    const auto t = std::chrono::steady_clock::now();
    (void)plain.search(c.queries.row(0), c.queries.dim(), 10);
    CHECK(elapsed_ms(t) >= 250);
}

TEST_CASE("cluster: the running executable can be found (servers are started from it)") {
    CHECK(std::filesystem::exists(current_executable()));
}
