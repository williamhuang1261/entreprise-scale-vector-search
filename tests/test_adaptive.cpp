#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vs/adaptive.hpp"
#include "vs/dataset.hpp"
#include "vs/experiments.hpp"
#include "vs/hnsw_index.hpp"
#include "vs/metrics.hpp"
#include "vs/synthetic.hpp"

#include <random>

using namespace vs;

namespace {
struct Data {
    Matrix<float> base, queries;
    Matrix<std::int32_t> gt;
    Data(std::size_t n = 3000, std::size_t dim = 24, std::size_t nq = 60) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = dim;
        spec.clusters = 30;
        spec.seed = 11;
        base = generate_vectors(spec, n, 1);
        queries = generate_vectors(spec, nq, 2);
        gt = compute_groundtruth(base, queries, Metric::L2, 10);
    }
};
}  // namespace

TEST_CASE("adaptive search: one stage equals the ordinary search; widening resumes it; patience saves work") {
    Data d;
    HnswIndex index({Metric::L2, 24, 4, Params::parse("M=8,ef_construction=64")});
    index.build(d.base);
    AdaptiveOptions one;
    one.ef0 = 32;
    const auto a = index.search_adaptive(d.queries, 10, one, 1);
    const auto plain = index.search(d.queries, 10, {1, Params::parse("ef=32")});
    CHECK(a.result.labels == plain.labels);
    CHECK(a.result.distance_computations == plain.distance_computations);
    REQUIRE(a.features.size() == d.queries.rows());
    CHECK(a.features[0].v[7] == Catch::Approx(5.0));  // log2(32)
    CHECK(a.features[0].v[8] == 1.0);                  // first checkpoint: everything is new

    // Widening from 16 to 128 must do at least as well as a fresh search at 16, at a cost far
    // below searching at 16 and then again from scratch at 128.
    AdaptiveOptions widen;
    widen.ef0 = 16;
    widen.choose_ef = [](const QueryFeatures&) { return std::size_t{128}; };
    const auto w = index.search_adaptive(d.queries, 10, widen, 1);
    const auto fresh128 = index.search(d.queries, 10, {1, Params::parse("ef=128")});
    const auto fresh16 = index.search(d.queries, 10, {1, Params::parse("ef=16")});
    CHECK(recall_at_k(w.result, d.gt, 10) >= recall_at_k(fresh128, d.gt, 10) - 0.02);
    CHECK(w.result.distance_computations < fresh128.distance_computations + fresh16.distance_computations);
    CHECK(w.chosen_ef[0] == 128);

    // The trace widens step by step; cost never decreases and the last step matches the widest search.
    AdaptiveOptions trace;
    trace.ef0 = 16;
    trace.trace = {16, 32, 64, 128};
    const auto t = index.search_adaptive(d.queries, 10, trace, 1);
    for (std::size_t q = 0; q < d.queries.rows(); ++q) {
        REQUIRE(t.trace_cost[q].size() == 4);
        REQUIRE(t.trace_features[q].size() == 4);
        for (std::size_t i = 1; i < 4; ++i) CHECK(t.trace_cost[q][i] >= t.trace_cost[q][i - 1]);
        CHECK(t.trace_labels[q].back() == std::vector<label_t>(w.result.labels_row(q), w.result.labels_row(q) + 10));
    }

    // Progressive: a policy that always asks for more climbs to the last step; one that never
    // does stops at ef0.
    AdaptiveOptions more = trace;
    more.trace.clear();
    more.steps = {16, 32, 64, 128};
    more.choose_ef = [](const QueryFeatures&) { return std::size_t{100000}; };
    CHECK(index.search_adaptive(d.queries, 10, more, 1).chosen_ef[0] == 128);
    more.choose_ef = [](const QueryFeatures&) { return std::size_t{1}; };
    CHECK(index.search_adaptive(d.queries, 10, more, 1).chosen_ef[0] == 16);

    // Patience: same beam bound, fewer distance computations.
    const auto patient = index.search(d.queries, 10, {1, Params::parse("ef=256,patience=4")});
    const auto full = index.search(d.queries, 10, {1, Params::parse("ef=256")});
    CHECK(patient.distance_computations < full.distance_computations);
}

TEST_CASE("EffortModel recovers a linear relationship") {
    std::mt19937 rng(3);
    std::normal_distribution<double> n;
    std::vector<QueryFeatures> x;
    std::vector<double> y;
    for (int i = 0; i < 500; ++i) {
        QueryFeatures f;
        for (auto& v : f.v) v = n(rng);
        x.push_back(f);
        y.push_back(3.0 + 2.0 * f.v[0] - 1.5 * f.v[3]);
    }
    EffortModel m;
    m.fit(x, y, 1e-9);
    CHECK(m.w[0] == Catch::Approx(3.0).margin(1e-3));
    CHECK(m.w[1] == Catch::Approx(2.0).margin(1e-3));
    CHECK(m.w[4] == Catch::Approx(-1.5).margin(1e-3));
    CHECK(m.predict(x[0]) == Catch::Approx(y[0]).margin(1e-3));
}

TEST_CASE("routing experiment: probing every partition finds everything; the learned router trains") {
    Data d(2000, 16, 40);
    Dataset ds;
    ds.name = "synthetic";
    ds.metric = Metric::L2;
    ds.base = d.base;
    ds.queries = d.queries;
    ds.groundtruth = d.gt;
    RoutingOptions o;
    o.partitions = {4};
    o.epochs = 5;
    o.hidden = 32;
    const auto rows = run_routing_experiment(ds, o);
    REQUIRE_FALSE(rows.empty());
    auto get = [](const ExperimentRow& r, const std::string& key) {
        for (const auto& [k, v] : r)
            if (k == key) return v;
        return std::string();
    };
    bool saw_all = false;
    for (const auto& r : rows) {
        const double recall = std::stod(get(r, "recall@10")), fanout = std::stod(get(r, "fanout"));
        CHECK(recall >= 0);
        CHECK(recall <= 1);
        CHECK(fanout >= 1);
        CHECK(fanout <= 4);
        if (get(r, "setting") == "p=4") {
            CHECK(recall == 1.0);
            saw_all = true;
        }
    }
    CHECK(saw_all);
}
