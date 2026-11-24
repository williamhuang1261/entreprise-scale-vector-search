#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/flat_index.hpp"

#include <algorithm>
#include <numeric>

using namespace vs;

namespace {

/// Straightforward reference: sort all distances.
std::vector<label_t> reference_topk(const Matrix<float>& base, const float* q, std::size_t k, Metric metric) {
    std::vector<label_t> ids(base.rows());
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> d(base.rows());
    std::vector<float> qn(q, q + base.dim());
    if (metric == Metric::Cosine) normalize(qn.data(), qn.size());
    for (std::size_t i = 0; i < base.rows(); ++i) {
        std::vector<float> x(base.row(i), base.row(i) + base.dim());
        if (metric == Metric::Cosine) normalize(x.data(), x.size());
        d[i] = distance(metric, qn.data(), x.data(), base.dim());
    }
    std::stable_sort(ids.begin(), ids.end(), [&](label_t a, label_t b) { return d[a] < d[b]; });
    ids.resize(k);
    return ids;
}

}  // namespace

TEST_CASE("flat index matches a sort-everything reference for every metric") {
    const auto base = vs::test::random_matrix(500, 16, 1);
    const auto queries = vs::test::random_matrix(20, 16, 2);
    for (auto metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        FlatIndex index({metric, 16, 0, {}});
        index.build(base);
        REQUIRE(index.size() == 500);
        const auto result = index.search(queries, 10, {});
        for (std::size_t q = 0; q < queries.rows(); ++q) {
            const auto expected = reference_topk(base, queries.row(q), 10, metric);
            CHECK(std::equal(expected.begin(), expected.end(), result.labels_row(q)));
            CHECK(std::is_sorted(result.distances_row(q), result.distances_row(q) + 10));
        }
    }
}

TEST_CASE("flat index: add appends labels, threads do not change results") {
    const auto base = vs::test::random_matrix(300, 8, 3);
    FlatIndex index({Metric::L2, 8, 0, {}});
    index.build(base.view().slice(0, 100));
    index.add(base.view().slice(100, 300));
    CHECK(index.size() == 300);
    const auto self = index.search(base.view().slice(250, 251), 1, {});
    CHECK(self.labels[0] == 250);  // a vector is its own nearest neighbor

    const auto queries = vs::test::random_matrix(50, 8, 4);
    const auto one = index.search(queries, 5, {1, {}});
    const auto many = index.search(queries, 5, {8, {}});
    CHECK(one.labels == many.labels);
}

TEST_CASE("flat index: k larger than the index pads with -1") {
    FlatIndex index({Metric::L2, 4, 0, {}});
    index.build(vs::test::random_matrix(3, 4));
    const auto r = index.search(vs::test::random_matrix(2, 4, 9), 5, {});
    CHECK(r.labels_row(0)[2] != -1);
    CHECK(r.labels_row(0)[3] == -1);
}

TEST_CASE("flat index rejects bad input") {
    FlatIndex index({Metric::L2, 4, 0, {}});
    CHECK_THROWS(index.add(vs::test::random_matrix(3, 5)));
    index.build(vs::test::random_matrix(3, 4));
    CHECK_THROWS(index.search(vs::test::random_matrix(1, 5), 1, {}));
    CHECK_THROWS(index.search(vs::test::random_matrix(1, 4), 1, {0, Params::parse("nprobe=2")}));
    CHECK_THROWS(FlatIndex({Metric::L2, 4, 0, Params::parse("M=16")}));
}

TEST_CASE("indexes save, load and come out of the registry") {
    vs::test::TempDir tmp;
    const auto base = vs::test::random_matrix(200, 12, 5);
    const auto queries = vs::test::random_matrix(10, 12, 6);
    auto index = make_index("flat", {Metric::Cosine, 12, 0, {}});
    index->build(base);
    const auto path = tmp.path() / "flat.vsi";
    index->save(path);

    const auto loaded = load_index(path);
    CHECK(loaded->type() == "flat");
    CHECK(loaded->metric() == Metric::Cosine);
    CHECK(loaded->size() == 200);
    CHECK(loaded->search(queries, 7, {}).labels == index->search(queries, 7, {}).labels);

    CHECK_THROWS(make_index("nope", {Metric::L2, 4, 0, {}}));
    CHECK_THROWS(make_index("flat", {Metric::L2, 0, 0, {}}));
    CHECK_THROWS(load_index(tmp.path() / "missing.vsi"));
    CHECK_FALSE(list_indexes().empty());
}
