#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/dataset.hpp"
#include "vs/hnsw_index.hpp"
#include "vs/metrics.hpp"
#include "vs/synthetic.hpp"
#include "vs/kernels.hpp"
#include "vs/vamana_index.hpp"

#include <numeric>

using namespace vs;

namespace {

struct Fixture {
    Matrix<float> base, queries;
    Matrix<std::int32_t> gt;
    explicit Fixture(Metric metric, std::size_t n = 5000) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = 32;
        spec.clusters = 50;
        spec.seed = 11;
        base = generate_vectors(spec, n, 1);
        queries = generate_vectors(spec, 100, 2);
        gt = compute_groundtruth(base, queries, metric, 10);
    }
};

double recall(const Index& index, const Fixture& f, const std::string& spec, std::size_t threads = 4) {
    return recall_at_k(index.search(f.queries, 10, {threads, Params::parse(spec)}), f.gt, 10);
}

}  // namespace

TEST_CASE("HNSW: recall rises with ef and reaches ~1, for every metric") {
    for (auto metric : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        INFO(to_string(metric));
        Fixture f(metric);
        HnswIndex index({metric, 32, 4, Params::parse("M=12,ef_construction=100")});
        index.build(f.base);
        CHECK(index.size() == 5000);
        const double low = recall(index, f, "ef=10"), high = recall(index, f, "ef=200");
        CHECK(low <= high + 1e-9);
        CHECK(high > 0.97);
        const auto s = index.stats();
        // Under inner product, low-norm vectors are rarely anyone's nearest neighbor, so they
        // get few in-edges and some become unreachable; they are also rarely the answer.
        CHECK(s.at("reachable") > (metric == Metric::InnerProduct ? 0.8 : 0.99));
        CHECK(s.at("mean_degree") <= 24.0);
        CHECK(s.at("levels") >= 2);
    }
}

TEST_CASE("HNSW: ablations, threads, incremental add, per-query counts, save/load") {
    Fixture f(Metric::L2);
    // Built on one thread so the graphs are deterministic. Without the diversity heuristic,
    // plain nearest-neighbor edges can leave clusters weakly connected, hence a lower bar.
    for (const char* spec : {"heuristic=0", "hierarchy=0", "heuristic=0,hierarchy=0"}) {
        INFO(spec);
        HnswIndex index({Metric::L2, 32, 1, Params::parse(std::string("M=12,ef_construction=100,") + spec)});
        index.build(f.base);
        CHECK(recall(index, f, "ef=200") > (std::string(spec).find("heuristic=0") != std::string::npos ? 0.75 : 0.95));
    }
    HnswIndex flat({Metric::L2, 32, 4, Params::parse("hierarchy=0")});
    flat.build(f.base);
    CHECK(flat.stats().at("levels") == 1);

    // Built one thread vs many: both good (the graphs differ, the quality should not).
    HnswIndex serial({Metric::L2, 32, 1, Params::parse("M=12")});
    serial.build(f.base);
    CHECK(recall(serial, f, "ef=100") > 0.97);

    HnswIndex grown({Metric::L2, 32, 4, Params::parse("M=12")});
    grown.build(f.base.view().slice(0, 2500));
    grown.add(f.base.view().slice(2500, 5000));
    CHECK(grown.size() == 5000);
    CHECK(recall(grown, f, "ef=100") > 0.97);

    const auto r = grown.search(f.queries, 10, {2, Params::parse("ef=50")});
    REQUIRE(r.query_distances.size() == 100);
    CHECK(std::accumulate(r.query_distances.begin(), r.query_distances.end(), std::uint64_t{0}) == r.distance_computations);
    CHECK(r.distance_computations < static_cast<std::uint64_t>(100) * 5000);

    test::TempDir tmp;
    grown.save(tmp.path() / "hnsw.vsi");
    const auto loaded = load_index(tmp.path() / "hnsw.vsi");
    CHECK(loaded->type() == "hnsw");
    CHECK(loaded->search(f.queries, 10, {0, Params::parse("ef=50")}).labels == r.labels);
    CHECK_THROWS(grown.search(f.queries, 10, {0, Params::parse("nprobe=4")}));
}

TEST_CASE("Vamana: recall, alpha, connectivity, save/load") {
    for (auto metric : {Metric::L2, Metric::Cosine}) {
        INFO(to_string(metric));
        Fixture f(metric);
        VamanaIndex index({metric, 32, 4, Params::parse("R=24,L=64")});
        index.build(f.base);
        CHECK(recall(index, f, "ef=10") <= recall(index, f, "ef=200") + 1e-9);
        CHECK(recall(index, f, "ef=200") > 0.97);
        CHECK(index.stats().at("reachable") > 0.99);
        CHECK(index.stats().at("mean_degree") <= 24.0);
    }
    Fixture f(Metric::L2);
    VamanaIndex one_pass({Metric::L2, 32, 4, Params::parse("R=24,L=64,passes=1,alpha=1.0")});
    one_pass.build(f.base);
    CHECK(recall(one_pass, f, "ef=200") > 0.9);
    CHECK_THROWS(VamanaIndex({Metric::L2, 32, 0, Params::parse("alpha=0.5")}));

    test::TempDir tmp;
    one_pass.save(tmp.path() / "v.vsi");
    CHECK(load_index(tmp.path() / "v.vsi")->search(f.queries, 10, {0, Params::parse("ef=40")}).labels ==
          one_pass.search(f.queries, 10, {0, Params::parse("ef=40")}).labels);
}

TEST_CASE("graphs stay connected when the data contains exact duplicates") {
    // Every vector appears twice. A non-strict pruning test used to keep only the twin of
    // each node, turning every pair into an island.
    const auto unique = vs::test::random_matrix(1500, 16, 21);
    Matrix<float> base(3000, 16);
    for (std::size_t i = 0; i < 3000; ++i) std::copy_n(unique.row(i % 1500), 16, base.row(i));
    const auto queries = vs::test::random_matrix(50, 16, 22);
    const auto gt = compute_groundtruth(base, queries, Metric::L2, 10);
    HnswIndex hnsw({Metric::L2, 16, 1, Params::parse("M=8")});
    hnsw.build(base);
    CHECK(hnsw.stats().at("mean_degree") > 4.0);
    CHECK(hnsw.stats().at("reachable") > 0.99);
    VamanaIndex vamana({Metric::L2, 16, 1, Params::parse("R=16,L=50")});
    vamana.build(base);
    CHECK(vamana.stats().at("mean_degree") > 4.0);
    CHECK(vamana.stats().at("reachable") > 0.99);
    // Duplicates tie on distance, so compare distances rather than labels.
    for (const Index* index : {static_cast<const Index*>(&hnsw), static_cast<const Index*>(&vamana)}) {
        const auto r = index->search(queries, 10, {1, Params::parse("ef=64")});
        const auto exact = compute_groundtruth(base, queries, Metric::L2, 10);
        std::size_t close = 0;
        for (std::size_t q = 0; q < 50; ++q) {
            const float want = kernels::l2_scalar(queries.row(q), base.row(static_cast<std::size_t>(exact.row(q)[9])), 16);
            close += r.distances_row(q)[9] <= want * 1.0001f + 1e-6f;
        }
        CHECK(close >= 35);  // a sanity check on search quality, not the regression itself
    }
    (void)gt;
}
