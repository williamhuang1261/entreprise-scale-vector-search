#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "vs/metrics.hpp"

using namespace vs;
using Catch::Approx;

TEST_CASE("recall@k counts set overlap, ignoring order") {
    SearchResult r(2, 3);
    r.labels = {5, 1, 2, /* q1 */ 9, -1, -1};
    Matrix<std::int32_t> gt(2, 4, {1, 2, 5, 7, /* q1 */ 9, 8, 7, 6});
    CHECK(recall_at_k(r, gt, 3) == Approx(4.0 / 6.0));  // q0: 3/3, q1: 1/3
    CHECK(recall_at_k(r, gt, 1) == Approx(0.5));         // q0: 5 vs 1 miss, q1: hit
    CHECK_THROWS(recall_at_k(r, gt, 4));                 // result too shallow
    CHECK_THROWS(recall_at_k(r, Matrix<std::int32_t>(2, 2), 3));
}

TEST_CASE("latency and summary statistics") {
    CHECK(quantile({1, 2, 3, 4, 5}, 0.5) == 3.0);
    CHECK(quantile({1, 2}, 0.5) == 1.5);
    const auto s = latency_stats({0.004, 0.001, 0.002, 0.003});
    CHECK(s.p50_ms == Approx(2.5));
    CHECK(s.max_ms == Approx(4.0));
    CHECK(s.mean_ms == Approx(2.5));
    const auto ms = mean_std({2, 4, 4, 4, 5, 5, 7, 9});
    CHECK(ms.mean == Approx(5.0));
    CHECK(ms.stddev == Approx(2.138).epsilon(1e-3));
}
