#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/dataset.hpp"
#include "vs/synthetic.hpp"

#include <fstream>

using namespace vs;
using vs::test::TempDir;

TEST_CASE("synthetic dataset is deterministic and loads with ground truth") {
    TempDir tmp;
    SyntheticSpec spec;
    spec.kind = "clustered";
    spec.n = 2000;
    spec.nq = 50;
    spec.dim = 16;
    spec.clusters = 10;
    write_synthetic_dataset(tmp.path(), "synth", spec, 20, 0);

    const auto manifests = list_datasets(tmp.path());
    REQUIRE(manifests.size() == 1);
    CHECK(manifests[0].name == "synth");

    LoadOptions quiet;
    quiet.verbose = false;
    const auto ds = load_dataset(tmp.path(), "synth", quiet);
    CHECK(ds.base.rows() == 2000);
    CHECK(ds.queries.rows() == 50);
    CHECK(ds.groundtruth.dim() == 20);

    const auto again = generate_vectors(spec, 2000, 1);
    CHECK(std::equal(again.data(), again.data() + 2000 * 16, ds.base.data()));
    CHECK_THROWS(generate_vectors({.kind = "uniform"}, 1, 1));
}

TEST_CASE("truncating the base set recomputes and caches ground truth") {
    TempDir tmp;
    SyntheticSpec spec;
    spec.n = 1000;
    spec.nq = 20;
    spec.dim = 8;
    write_synthetic_dataset(tmp.path(), "g", spec, 10, 0);

    LoadOptions o;
    o.verbose = false;
    o.max_base = 300;
    o.max_queries = 5;
    o.gt_k = 10;
    const auto ds = load_dataset(tmp.path(), "g", o);
    CHECK(ds.base.rows() == 300);
    CHECK(ds.queries.rows() == 5);
    const auto cache = tmp.path() / "g" / "gt.n300.q5.k10.l2.ibin";
    CHECK(std::filesystem::exists(cache));
    for (std::size_t i = 0; i < ds.groundtruth.rows() * ds.groundtruth.dim(); ++i) CHECK(ds.groundtruth.data()[i] < 300);

    // Second load hits the cache and agrees.
    const auto again = load_dataset(tmp.path(), "g", o);
    CHECK(std::equal(again.groundtruth.data(), again.groundtruth.data() + 50, ds.groundtruth.data()));

    // Full base set uses the shipped ground truth, only truncated by queries.
    o.max_base = kAllRows;
    CHECK(load_dataset(tmp.path(), "g", o).groundtruth.rows() == 5);
}

TEST_CASE("manifest parsing") {
    TempDir tmp;
    std::filesystem::create_directories(tmp.path() / "d");
    {
        std::ofstream out(tmp.path() / "d" / "dataset.ini");
        out << "# comment\nmetric = cosine\nbase=b.fvecs\nqueries=q.fvecs\n";
    }
    const auto m = read_manifest(tmp.path() / "d");
    CHECK(m.name == "d");
    CHECK(m.metric == Metric::Cosine);
    CHECK(m.groundtruth.empty());
    {
        std::ofstream out(tmp.path() / "d" / "dataset.ini");
        out << "metric=l2\n";
    }
    CHECK_THROWS(read_manifest(tmp.path() / "d"));
    CHECK_THROWS(read_manifest(tmp.path() / "nothing"));
}
