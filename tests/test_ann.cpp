#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/dataset.hpp"
#include "vs/ivf_index.hpp"
#include "vs/kdtree_index.hpp"
#include "vs/kmeans.hpp"
#include "vs/lsh_index.hpp"
#include "vs/metrics.hpp"
#include "vs/synthetic.hpp"

#include <algorithm>
#include <set>

using namespace vs;

namespace {

struct Fixture {
    Matrix<float> base, queries;
    Matrix<std::int32_t> gt;
    Fixture(Metric metric, std::size_t n = 4000, std::size_t dim = 24) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = dim;
        spec.clusters = 40;
        spec.seed = 7;
        base = generate_vectors(spec, n, 1);
        queries = generate_vectors(spec, 60, 2);
        gt = compute_groundtruth(base, queries, metric, 10);
    }
};

double recall(Index& index, const Fixture& f, const char* spec, std::size_t threads = 4) {
    return recall_at_k(index.search(f.queries, 10, {threads, Params::parse(spec)}), f.gt, 10);
}

}  // namespace

TEST_CASE("k-means finds planted clusters and its objective never increases") {
    // Three well separated blobs.
    Matrix<float> data(300, 2);
    for (std::size_t i = 0; i < 300; ++i) {
        const float cx = static_cast<float>(i % 3) * 100.0f;
        data.row(i)[0] = cx + static_cast<float>(i % 7) * 0.1f;
        data.row(i)[1] = static_cast<float>(i % 5) * 0.1f;
    }
    for (const char* init : {"random", "kmeans++"}) {
        KMeansOptions o;
        o.k = 3;
        o.iterations = 10;
        o.init = init;
        const auto r = kmeans(data, o);
        REQUIRE(r.objective.size() == 11);
        for (std::size_t i = 1; i < r.objective.size(); ++i) CHECK(r.objective[i] <= r.objective[i - 1] + 1e-6);
        std::set<int> centers;
        for (std::size_t j = 0; j < 3; ++j) centers.insert(static_cast<int>(std::lround(r.centroids.row(j)[0] / 100.0f)));
        CHECK(centers == std::set<int>{0, 1, 2});
        CHECK(r.objective.back() < 1.0);
    }
    KMeansOptions mb;
    mb.k = 3;
    mb.iterations = 50;
    mb.minibatch = true;
    mb.batch_size = 64;
    mb.init = "kmeans++";
    CHECK(kmeans(data, mb).objective.back() < 1.0);

    KMeansOptions bad;
    bad.k = 400;
    CHECK_THROWS(kmeans(data, bad));
}

TEST_CASE("k-means repairs empty clusters") {
    // Many identical points: random init picks duplicate centroids, leaving clusters empty.
    Matrix<float> data(200, 4);
    for (std::size_t i = 0; i < 200; ++i) data.row(i)[0] = i < 190 ? 0.0f : static_cast<float>(i);
    KMeansOptions o;
    o.k = 8;
    o.iterations = 5;
    const auto r = kmeans(data, o);
    CHECK(r.empty_cluster_splits > 0);
    std::vector<std::uint32_t> a;
    assign_nearest(data, r.centroids, 0, a);
    CHECK(a.size() == 200);
}

TEST_CASE("IVF: probing every list is exact, recall grows with nprobe") {
    for (auto metric : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        INFO(to_string(metric));
        Fixture f(metric);
        IvfIndex index({metric, 24, 0, Params::parse("nlist=32")});
        index.build(f.base);
        CHECK(index.size() == 4000);
        CHECK(index.nlist() == 32);
        CHECK(recall(index, f, "nprobe=32") == Catch::Approx(1.0).margin(0.002));
        CHECK(recall(index, f, "nprobe=32,strategy=grouped,gemm_min=2") == Catch::Approx(1.0).margin(0.002));
        CHECK(recall(index, f, "nprobe=32,strategy=grouped,kernel=scalar,gemm_min=1000") ==
              Catch::Approx(1.0).margin(0.002));
        const double r1 = recall(index, f, "nprobe=1"), r4 = recall(index, f, "nprobe=4");
        CHECK(r1 <= r4 + 1e-9);
        CHECK(r4 > 0.5);
        // Single-threaded and grouped searches return the same neighbors as per-query.
        const auto a = index.search(f.queries, 10, {1, Params::parse("nprobe=4,topk=heap")});
        const auto b = index.search(f.queries, 10, {4, Params::parse("nprobe=4,strategy=grouped,gemm_min=1")});
        CHECK(recall_at_k(b, f.gt, 10) == Catch::Approx(recall_at_k(a, f.gt, 10)).margin(0.01));
        CHECK(a.distance_computations < static_cast<std::uint64_t>(60) * 4000);
    }
}

TEST_CASE("IVF: add, fp16, stats and save/load") {
    Fixture f(Metric::L2);
    IvfIndex index({Metric::L2, 24, 0, Params::parse("nlist=16,storage=fp16,train_size=1000")});
    index.build(f.base.view().slice(0, 2500));
    index.add(f.base.view().slice(2500, 4000));
    CHECK(index.size() == 4000);
    CHECK(recall(index, f, "nprobe=16") > 0.97);
    const auto s = index.stats();
    CHECK(s.at("nlist") == 16);
    CHECK(s.at("imbalance") >= 1.0);
    CHECK(s.at("train_points") == 1000);

    test::TempDir tmp;
    index.save(tmp.path() / "ivf.vsi");
    const auto loaded = load_index(tmp.path() / "ivf.vsi");
    CHECK(loaded->type() == "ivf");
    CHECK(loaded->search(f.queries, 10, {0, Params::parse("nprobe=4")}).labels ==
          index.search(f.queries, 10, {0, Params::parse("nprobe=4")}).labels);

    CHECK_THROWS(IvfIndex({Metric::L2, 24, 0, Params::parse("nlist=10000")}).build(f.base));
    CHECK_THROWS(index.search(f.queries, 10, {0, Params::parse("nprobe=4,strategy=magic")}));
    CHECK_THROWS(index.search(f.queries, 10, {0, Params::parse("nprob=4")}));
}

TEST_CASE("k-d tree: exact without a leaf budget, approximate with one") {
    for (auto metric : {Metric::L2, Metric::Cosine}) {
        INFO(to_string(metric));
        Fixture f(metric, 3000, 8);
        KdTreeIndex index({metric, 8, 0, Params::parse("leaf_size=8")});
        index.build(f.base);
        CHECK(recall(index, f, "") == Catch::Approx(1.0).margin(0.002));
        const auto exact = index.search(f.queries, 10, {});
        CHECK(exact.distance_computations < static_cast<std::uint64_t>(60) * 3000);  // pruning works in 8-d
        const double budget = recall(index, f, "max_leaves=2");
        CHECK(budget < 1.0);
        CHECK(budget > 0.2);
        CHECK(index.stats().at("leaves") > 100);
    }
    CHECK_THROWS(KdTreeIndex({Metric::InnerProduct, 8, 0, {}}));

    Fixture f(Metric::L2, 1000, 8);
    KdTreeIndex index({Metric::L2, 8, 0, {}});
    index.build(f.base.view().slice(0, 600));
    CHECK_THROWS(index.add(test::random_matrix(3, 9)));  // wrong dimension is rejected
    index.add(f.base.view().slice(600, 1000));
    test::TempDir tmp;
    index.save(tmp.path() / "kd.vsi");
    CHECK(load_index(tmp.path() / "kd.vsi")->search(f.queries, 10, {}).labels == index.search(f.queries, 10, {}).labels);
}

TEST_CASE("LSH: more tables and probes raise recall") {
    for (auto metric : {Metric::L2, Metric::Cosine}) {
        INFO(to_string(metric));
        Fixture f(metric);
        LshIndex few({metric, 24, 0, Params::parse("tables=2,bits=12")});
        LshIndex many({metric, 24, 0, Params::parse("tables=16,bits=12")});
        few.build(f.base);
        many.build(f.base);
        const double r_few = recall(few, f, "");
        const double r_many = recall(many, f, "");
        const double r_probe = recall(many, f, "probes=8");
        CHECK(r_few <= r_many + 1e-9);
        CHECK(r_many <= r_probe + 1e-9);
        CHECK(r_probe > 0.6);
        CHECK(many.stats().at("tables") == 16);
    }
    Fixture f(Metric::L2);
    LshIndex index({Metric::L2, 24, 0, Params::parse("family=simhash,tables=4,bits=10")});
    index.build(f.base);
    test::TempDir tmp;
    index.save(tmp.path() / "lsh.vsi");
    CHECK(load_index(tmp.path() / "lsh.vsi")->search(f.queries, 10, {}).labels == index.search(f.queries, 10, {}).labels);
    CHECK_THROWS(LshIndex({Metric::L2, 24, 0, Params::parse("bits=65")}));
    CHECK_THROWS(LshIndex({Metric::L2, 24, 0, Params::parse("family=minhash")}));
}
