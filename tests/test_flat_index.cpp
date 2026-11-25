#include <catch2/catch_approx.hpp>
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

namespace {
double label_agreement(const SearchResult& a, const SearchResult& b) {
    std::size_t same = 0;
    for (std::size_t i = 0; i < a.labels.size(); ++i) same += a.labels[i] == b.labels[i];
    return static_cast<double>(same) / static_cast<double>(a.labels.size());
}
}  // namespace

TEST_CASE("every strategy, kernel and collector returns the exact neighbors") {
    const auto base = vs::test::random_matrix(3000, 40, 21);
    const auto queries = vs::test::random_matrix(37, 40, 22);  // not a multiple of any block size
    for (auto metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        FlatIndex index({metric, 40, 0, {}});
        index.build(base);
        const auto reference = index.search(queries, 10, {1, Params::parse("kernel=scalar")});
        for (const char* spec : {"strategy=query,kernel=autovec", "strategy=query,kernel=neon,topk=buffer",
                                 "strategy=query,topk=select", "strategy=database,topk=buffer",
                                 "strategy=database,kernel=scalar,topk=select",
                                 "strategy=blocked,qblock=5,dblock=128", "strategy=blocked,topk=buffer,dblock=1000"}) {
            for (std::size_t threads : {1, 4}) {
                INFO(spec << " threads=" << threads << " metric=" << to_string(metric));
                const auto r = index.search(queries, 10, {threads, Params::parse(spec)});
                // Reassociated sums can flip near-ties, so allow a tiny disagreement.
                CHECK(label_agreement(r, reference) >= 0.99);
            }
        }
        // GEMM computes L2 as |q|^2 + |x|^2 - 2 q.x, so rounding differs a little more.
        for (const char* spec : {"strategy=gemm", "strategy=gemm,topk=buffer,qblock=7,dblock=500",
                                 "strategy=gemm,blas=multi"}) {
            INFO(spec);
            const auto r = index.search(queries, 10, {4, Params::parse(spec)});
            CHECK(label_agreement(r, reference) >= 0.98);
            CHECK(r.distances[0] == Catch::Approx(reference.distances[0]).epsilon(1e-3).margin(1e-3));
        }
    }
}

TEST_CASE("fp16 storage halves memory and keeps recall high") {
    const auto base = vs::test::random_matrix(2000, 64, 31);
    const auto queries = vs::test::random_matrix(20, 64, 32);
    FlatIndex f32({Metric::L2, 64, 0, {}});
    FlatIndex f16({Metric::L2, 64, 0, Params::parse("storage=fp16")});
    f32.build(base);
    f16.build(base);
    CHECK(f16.memory_bytes() < f32.memory_bytes() * 0.6);
    const auto exact = f32.search(queries, 10, {});
    for (const char* spec : {"", "strategy=gemm", "strategy=blocked,kernel=autovec"}) {
        INFO(spec);
        CHECK(label_agreement(f16.search(queries, 10, {0, Params::parse(spec)}), exact) >= 0.9);
    }

    vs::test::TempDir tmp;
    f16.save(tmp.path() / "f16.vsi");
    const auto loaded = load_index(tmp.path() / "f16.vsi");
    CHECK(loaded->memory_bytes() == f16.memory_bytes());
    CHECK(loaded->search(queries, 10, {}).labels == f16.search(queries, 10, {}).labels);
}

TEST_CASE("build_owned adopts the matrix and matches build") {
    auto base = vs::test::random_matrix(500, 16, 41);
    const auto queries = vs::test::random_matrix(5, 16, 42);
    FlatIndex copied({Metric::Cosine, 16, 0, {}});
    copied.build(base);
    FlatIndex owned({Metric::Cosine, 16, 0, {}});
    owned.build_owned(std::move(base));
    CHECK(owned.size() == 500);
    CHECK(owned.search(queries, 5, {}).labels == copied.search(queries, 5, {}).labels);
    CHECK(base.empty());  // NOLINT(bugprone-use-after-move): moved-from matrices are defined to be empty

    auto base16 = vs::test::random_matrix(500, 16, 43);
    FlatIndex half({Metric::L2, 16, 0, Params::parse("storage=fp16")});
    half.build_owned(std::move(base16));
    CHECK(half.size() == 500);
    CHECK(base16.empty());  // NOLINT(bugprone-use-after-move): the float32 copy is released after conversion
}

TEST_CASE("flat search parameter validation") {
    FlatIndex index({Metric::L2, 8, 0, {}});
    index.build(vs::test::random_matrix(100, 8));
    const auto q = vs::test::random_matrix(2, 8, 5);
    CHECK_THROWS(index.search(q, 3, {0, Params::parse("strategy=magic")}));
    CHECK_THROWS(index.search(q, 3, {0, Params::parse("strategy=blocked,topk=select")}));
    CHECK_THROWS(index.search(q, 3, {0, Params::parse("strategy=gemm,kernel=neon")}));  // gemm ignores kernel
    CHECK_THROWS(index.search(q, 3, {0, Params::parse("strategy=query,qblock=4")}));    // only for blocked/gemm
    CHECK_THROWS(index.search(q, 3, {0, Params::parse("strategy=blocked,dblock=0")}));
    CHECK_THROWS(FlatIndex({Metric::L2, 8, 0, Params::parse("storage=int8")}));
}
