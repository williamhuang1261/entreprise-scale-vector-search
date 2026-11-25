#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/bench.hpp"
#include "vs/synthetic.hpp"

#include <fstream>

using namespace vs;
using vs::test::TempDir;

namespace {
Dataset small_dataset(const std::filesystem::path& dir) {
    SyntheticSpec spec;
    spec.n = 1000;
    spec.nq = 30;
    spec.dim = 8;
    write_synthetic_dataset(dir, "b", spec, 10, 0);
    LoadOptions o;
    o.verbose = false;
    return load_dataset(dir, "b", o);
}
}  // namespace

TEST_CASE("flat benchmark reports perfect recall and writes CSV/JSONL") {
    TempDir tmp;
    auto ds = small_dataset(tmp.path());
    BenchOptions o;
    o.k = 10;
    o.repeats = 2;
    o.latency_queries = 5;
    o.save_index = tmp.path() / "flat.vsi";
    const auto rows = run_benchmark(ds, o, false);
    REQUIRE(rows.size() == 1);
    CHECK(rows[0].recall.at(1) == Catch::Approx(1.0));
    CHECK(rows[0].recall.at(10) == Catch::Approx(1.0));
    CHECK_FALSE(rows[0].recall.contains(100));
    CHECK(rows[0].qps_runs.size() == 2);
    CHECK(rows[0].qps_mean > 0);
    CHECK(rows[0].disk_bytes > ds.base.rows() * ds.base.dim() * sizeof(float));  // vectors + header
    CHECK(rows[0].latency.p50_ms > 0);

    const auto csv = tmp.path() / "out.csv";
    append_csv(csv, rows);
    append_csv(csv, rows);
    std::ifstream in(csv);
    std::size_t lines = 0;
    for (std::string line; std::getline(in, line);) ++lines;
    CHECK(lines == 3);  // header + 2 rows

    append_jsonl(tmp.path() / "out.jsonl", rows);
    CHECK(std::filesystem::file_size(tmp.path() / "out.jsonl") > 0);
    CHECK(format_table(rows).find("flat") != std::string::npos);

    // Benchmark a saved index file instead of building.
    BenchOptions from_file = o;
    from_file.save_index.reset();
    from_file.index_file = tmp.path() / "flat.vsi";
    from_file.latency_queries = 0;
    CHECK(run_benchmark(ds, from_file, false)[0].recall.at(10) == Catch::Approx(1.0));

    // Moving the base set into the index gives the same recall and empties the dataset.
    BenchOptions moved;
    moved.repeats = 1;
    moved.latency_queries = 3;
    moved.latency_threads = 2;
    moved.release_base = true;
    moved.search_spec = "strategy=database|gemm";
    const auto moved_rows = run_benchmark(ds, moved, false);
    REQUIRE(moved_rows.size() == 2);
    CHECK(moved_rows[0].n == 1000);
    CHECK(moved_rows[0].latency_threads == 2);
    CHECK(moved_rows[1].recall.at(10) > 0.99);
    CHECK(ds.base.empty());
}

TEST_CASE("benchmark validates its inputs") {
    TempDir tmp;
    auto ds = small_dataset(tmp.path());
    BenchOptions o;
    o.k = 50;  // deeper than the ground truth
    CHECK_THROWS(run_benchmark(ds, o, false));
    o.k = 10;
    o.search_spec = "nprobe=1|2";  // flat has no search parameters
    o.latency_queries = 0;
    CHECK_THROWS(run_benchmark(ds, o, false));
    o.search_spec = "";
    o.build_spec = "M=8";
    CHECK_THROWS(run_benchmark(ds, o, false));
}
