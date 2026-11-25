#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vs/distance.hpp"
#include "vs/parallel.hpp"
#include "vs/topk.hpp"

#include <atomic>
#include <limits>
#include <stdexcept>

using namespace vs;
using Catch::Approx;

TEST_CASE("distance kernels") {
    const float a[] = {1, 2, 3};
    const float b[] = {4, 6, 3};
    CHECK(l2_sqr(a, b, 3) == 25.0f);
    CHECK(dot(a, b, 3) == 25.0f);
    CHECK(distance(Metric::L2, a, b, 3) == 25.0f);
    CHECK(distance(Metric::InnerProduct, a, b, 3) == -25.0f);
}

TEST_CASE("metric names round-trip") {
    for (auto m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) CHECK(parse_metric(to_string(m)) == m);
    CHECK(parse_metric("angular") == Metric::Cosine);
    CHECK(parse_metric("Euclidean") == Metric::L2);
    CHECK_THROWS_AS(parse_metric("manhattan"), std::invalid_argument);
}

TEST_CASE("normalize") {
    float v[] = {3, 4};
    normalize(v, 2);
    CHECK(v[0] == Approx(0.6f));
    CHECK(v[1] == Approx(0.8f));
    float zero[] = {0, 0};
    normalize(zero, 2);
    CHECK(zero[0] == 0.0f);
}

TEST_CASE("TopK keeps the k smallest in order") {
    TopK top(3);
    const float d[] = {5, 1, 4, 2, 8, 3};
    for (label_t i = 0; i < 6; ++i) top.push(d[i], i);
    CHECK(top.threshold() == 3.0f);
    float dist[3];
    label_t lab[3];
    top.write_sorted(dist, lab);
    CHECK(lab[0] == 1);
    CHECK(lab[1] == 3);
    CHECK(lab[2] == 5);
    CHECK(dist[0] == 1.0f);
}

TEST_CASE("TopK pads missing results and breaks ties by label") {
    TopK top(4);
    top.push(1.0f, 7);
    top.push(1.0f, 2);
    float dist[4];
    label_t lab[4];
    top.write_sorted(dist, lab);
    CHECK(lab[0] == 2);
    CHECK(lab[1] == 7);
    CHECK(lab[2] == -1);
    CHECK(dist[3] == std::numeric_limits<float>::infinity());

    TopK tie(1);
    tie.push(1.0f, 9);
    tie.push(1.0f, 3);  // same distance, smaller label wins
    tie.write_sorted(dist, lab);
    CHECK(lab[0] == 3);
}

TEST_CASE("parallel_for visits every index once and propagates exceptions") {
    std::vector<std::atomic<int>> hits(1000);
    parallel_for(hits.size(), 8, [&](std::size_t i) { hits[i]++; }, 7);
    for (auto& h : hits) CHECK(h == 1);

    CHECK_THROWS_AS(parallel_for(100, 4, [](std::size_t i) {
                        if (i == 50) throw std::runtime_error("boom");
                    }),
                    std::runtime_error);
    CHECK_THROWS(set_thread_qos("turbo"));
    CHECK_NOTHROW(set_thread_qos("default"));
}

TEST_CASE("parallel_for workers run with the caller's QoS class") {
    REQUIRE_NOTHROW(set_thread_qos("utility"));
    const unsigned caller = detail::capture_qos();
    std::vector<unsigned> seen(64);
    parallel_for(seen.size(), 8, [&](std::size_t i) { seen[i] = detail::capture_qos(); });
    for (unsigned q : seen) CHECK(q == caller);
    set_thread_qos("default");
}
