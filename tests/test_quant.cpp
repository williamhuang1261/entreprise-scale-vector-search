#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/bench.hpp"
#include "vs/dataset.hpp"
#include "vs/ivfpq_index.hpp"
#include "vs/kernels.hpp"
#include "vs/metrics.hpp"
#include "vs/quant_index.hpp"
#include "vs/quantizers.hpp"
#include "vs/stream.hpp"
#include "vs/synthetic.hpp"

#include <cmath>
#include <numeric>

using namespace vs;

namespace {

Matrix<float> clustered(std::size_t n, std::size_t dim, std::uint64_t stream, std::uint64_t seed = 5) {
    SyntheticSpec spec;
    spec.kind = "clustered";
    spec.dim = dim;
    spec.clusters = 30;
    spec.seed = seed;
    return generate_vectors(spec, n, stream);
}

double correlation(const std::vector<double>& a, const std::vector<double>& b) {
    const double ma = std::accumulate(a.begin(), a.end(), 0.0) / a.size(), mb = std::accumulate(b.begin(), b.end(), 0.0) / b.size();
    double sab = 0, saa = 0, sbb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

}  // namespace

TEST_CASE("quantizers: estimates track true distances; ADC equals distance to the decoded vector") {
    const std::size_t d = 32;
    const auto train = clustered(4000, d, 1), data = clustered(300, d, 2), queries = clustered(10, d, 3);
    struct Case {
        const char* kind;
        const char* params;
        double min_corr;
        bool exact_adc;  // estimate == |q - decode(x)|^2
    };
    for (const Case c : {Case{"sq8", "", 0.99, true}, Case{"sq4", "", 0.9, true}, Case{"pq", "M=8", 0.9, true},
                         Case{"pq", "M=8,nbits=4", 0.8, true}, Case{"opq", "M=8,opq_iters=3", 0.9, true},
                         Case{"rabitq", "", 0.6, false}, Case{"bin", "", 0.3, false}}) {
        INFO(c.kind << " " << c.params);
        auto q = make_quantizer(c.kind, d, Params::parse(c.params));
        q->train(train, 0);
        std::vector<std::uint8_t> codes(data.rows() * q->code_size());
        q->encode(data, codes.data(), 0);
        std::vector<double> est, truth;
        std::vector<float> out(data.rows()), decoded(d);
        for (std::size_t qi = 0; qi < queries.rows(); ++qi) {
            const auto scorer = q->scorer(queries.row(qi));
            scorer->distances(codes.data(), data.rows(), out.data());
            for (std::size_t i = 0; i < data.rows(); ++i) {
                est.push_back(out[i]);
                truth.push_back(kernels::l2_scalar(queries.row(qi), data.row(i), d));
                if (c.exact_adc) {
                    q->decode(codes.data() + i * q->code_size(), decoded.data());
                    const float to_decoded = kernels::l2_scalar(queries.row(qi), decoded.data(), d);
                    CHECK(out[i] == Catch::Approx(to_decoded).epsilon(1e-3).margin(1e-2));
                }
            }
        }
        CHECK(correlation(est, truth) > c.min_corr);
    }
    CHECK_THROWS(make_quantizer("pq", 30, Params::parse("M=8")));  // 8 does not divide 30
    CHECK_THROWS(make_quantizer("lattice", 32, {}));
}

TEST_CASE("RaBitQ's inner-product estimate is unbiased") {
    const std::size_t d = 64;
    const auto train = test::random_matrix(2000, d, 7), data = test::random_matrix(500, d, 8), queries = test::random_matrix(20, d, 9);
    auto q = make_quantizer("rabitq", d, {});
    q->train(train, 0);
    std::vector<std::uint8_t> codes(data.rows() * q->code_size());
    q->encode(data, codes.data(), 0);
    double error = 0, scale = 0;
    std::vector<float> out(data.rows());
    for (std::size_t qi = 0; qi < queries.rows(); ++qi) {
        q->scorer(queries.row(qi))->distances(codes.data(), data.rows(), out.data());
        for (std::size_t i = 0; i < data.rows(); ++i) {
            const float truth = kernels::l2_scalar(queries.row(qi), data.row(i), d);
            error += out[i] - truth;
            scale += truth;
        }
    }
    CHECK(std::fabs(error / scale) < 0.02);  // mean signed error within 2% of the mean distance
}

TEST_CASE("fast-scan lookups match plain table sums") {
    const std::size_t m = 6, n = 70;  // not a multiple of 32
    std::mt19937 rng(3);
    std::vector<std::uint8_t> blocks(fastscan::blocks_for(n) * fastscan::block_bytes(m), 0), codes(n * m), lut(m * 16);
    for (auto& c : codes) c = static_cast<std::uint8_t>(rng() % 16);
    for (auto& v : lut) v = static_cast<std::uint8_t>(rng() % 256);
    for (std::size_t i = 0; i < n; ++i) fastscan::put(blocks.data(), m, i, codes.data() + i * m);
    std::vector<std::uint16_t> out(fastscan::blocks_for(n) * 32);
    fastscan::scan(blocks.data(), fastscan::blocks_for(n), m, lut.data(), out.data());
    for (std::size_t i = 0; i < n; ++i) {
        unsigned expected = 0;
        for (std::size_t j = 0; j < m; ++j) expected += lut[j * 16 + codes[i * m + j]];
        CHECK(out[i] == expected);
    }
    std::vector<float> table(m * 16);
    for (auto& t : table) t = static_cast<float>(rng() % 1000) / 10.0f;
    float bias, scale;
    fastscan::quantize_table(table.data(), m, lut.data(), bias, scale);
    float approx = bias, exact = 0;
    for (std::size_t j = 0; j < m; ++j) {
        approx += scale * lut[j * 16 + 3];
        exact += table[j * 16 + 3];
    }
    CHECK(std::fabs(approx - exact) <= static_cast<float>(m) * scale);
}

TEST_CASE("quant index: re-ranking recovers recall, save/load, validation") {
    const std::size_t d = 32;
    const auto base = clustered(3000, d, 1), queries = clustered(40, d, 2);
    const auto gt = compute_groundtruth(base, queries, Metric::L2, 10);
    for (const char* spec : {"q=sq8", "q=pq,M=8", "q=pq,M=16,nbits=4", "q=rabitq", "q=bin"}) {
        INFO(spec);
        QuantIndex index({Metric::L2, d, 0, Params::parse(std::string(spec) + ",train_size=2000")});
        index.build(base);
        const double plain = recall_at_k(index.search(queries, 10, {}), gt, 10);
        const double reranked = recall_at_k(index.search(queries, 10, {0, Params::parse("rerank=20")}), gt, 10);
        CHECK(reranked >= plain - 1e-9);
        CHECK(reranked > 0.9);
    }
    QuantIndex sq({Metric::Cosine, d, 0, Params::parse("q=sq8")});
    sq.build(base.view().slice(0, 2000));
    sq.add(base.view().slice(2000, 3000));
    CHECK(sq.size() == 3000);
    CHECK(sq.stats().at("compression") == Catch::Approx(4.0));
    test::TempDir tmp;
    sq.save(tmp.path() / "q.vsi");
    CHECK(load_index(tmp.path() / "q.vsi")->search(queries, 10, {0, Params::parse("rerank=5")}).labels ==
          sq.search(queries, 10, {0, Params::parse("rerank=5")}).labels);

    QuantIndex codes_only({Metric::L2, d, 0, Params::parse("q=pq,M=8,keep_raw=0")});
    codes_only.build(base);
    CHECK_THROWS(codes_only.search(queries, 10, {0, Params::parse("rerank=4")}));
    CHECK(codes_only.memory_bytes() == 3000 * 8);
}

TEST_CASE("IVF-PQ: exact with full probes + re-rank, streaming adds, both table paths, save/load") {
    const std::size_t d = 32;
    const auto base = clustered(6000, d, 1), queries = clustered(50, d, 2);
    for (auto metric : {Metric::L2, Metric::Cosine}) {
        INFO(to_string(metric));
        const auto gt = compute_groundtruth(base, queries, metric, 10);
        for (const char* spec : {"nlist=16,M=8,keep_raw=1", "nlist=16,M=16,nbits=4,keep_raw=1", "nlist=16,M=8,keep_raw=1,precompute_mb=0"}) {
            INFO(spec);
            IvfPqIndex index({metric, d, 0, Params::parse(spec)});
            index.build(base);
            CHECK(recall_at_k(index.search(queries, 10, {0, Params::parse("nprobe=16,rerank=30")}), gt, 10) > 0.97);
            // Without re-ranking, recall is bounded by the codes (4-bit fast-scan is the coarsest).
            const double floor = std::string(spec).find("nbits=4") != std::string::npos ? 0.25 : 0.4;
            CHECK(recall_at_k(index.search(queries, 10, {0, Params::parse("nprobe=16")}), gt, 10) > floor);
        }
    }
    const auto gt = compute_groundtruth(base, queries, Metric::L2, 10);
    IvfPqIndex streamed({Metric::L2, d, 0, Params::parse("nlist=16,M=8")});
    streamed.train(base.view().slice(0, 2000));
    streamed.reserve(6000);
    for (std::size_t b = 0; b < 6000; b += 1500) streamed.add(base.view().slice(b, b + 1500));
    CHECK(streamed.size() == 6000);
    CHECK(recall_at_k(streamed.search(queries, 10, {0, Params::parse("nprobe=16")}), gt, 10) > 0.4);
    CHECK(streamed.stats().at("code_bytes") == 8);

    test::TempDir tmp;
    streamed.save(tmp.path() / "ivfpq.vsi");
    CHECK(load_index(tmp.path() / "ivfpq.vsi")->search(queries, 10, {0, Params::parse("nprobe=4")}).labels ==
          streamed.search(queries, 10, {0, Params::parse("nprobe=4")}).labels);
    CHECK_THROWS(IvfPqIndex({Metric::L2, d, 0, Params::parse("M=5")}));
    IvfPqIndex untrained({Metric::L2, d, 0, Params::parse("nlist=4")});
    CHECK_THROWS(untrained.add(base.view().slice(0, 10)));
    CHECK_THROWS(streamed.search(queries, 10, {0, Params::parse("rerank=2")}));  // no raw vectors kept
}

TEST_CASE("vector streams read files in chunks") {
    test::TempDir tmp;
    const auto m = test::random_matrix(1000, 12, 4);
    write_bin<float>(tmp.path() / "a.fbin", m);
    write_fvecs(tmp.path() / "a.fvecs", m);
    Matrix<std::uint8_t> bytes(1000, 12);
    for (std::size_t i = 0; i < bytes.rows() * 12; ++i) bytes.data()[i] = static_cast<std::uint8_t>(i % 251);
    write_bin<std::uint8_t>(tmp.path() / "a.u8bin", bytes);
    for (const char* name : {"a.fbin", "a.fvecs"}) {
        VectorStream s((tmp.path() / name).string(), 900);
        CHECK(s.rows() == 900);
        CHECK(s.dim() == 12);
        Matrix<float> chunk;
        std::size_t total = 0;
        while (s.read(chunk, 256) > 0) {
            for (std::size_t r = 0; r < chunk.rows(); ++r) CHECK(chunk.row(r)[5] == m.row(total + r)[5]);
            total += chunk.rows();
        }
        CHECK(total == 900);
    }
    VectorStream u8((tmp.path() / "a.u8bin").string(), kAllRows);
    Matrix<float> all;
    CHECK(u8.read(all, 5000) == 1000);
    CHECK(all.row(999)[11] == static_cast<float>((999 * 12 + 11) % 251));
    CHECK_THROWS(VectorStream((tmp.path() / "missing.fbin").string(), 10));
    CHECK(VectorStream::is_url("https://example.com/x.u8bin"));
}

TEST_CASE("streamed datasets: GT for a capped stream, dimension truncation, streaming bench") {
    test::TempDir tmp;
    SyntheticSpec spec;
    spec.kind = "clustered";
    spec.n = 4000;
    spec.nq = 30;
    spec.dim = 16;
    spec.clusters = 20;
    write_synthetic_dataset(tmp.path(), "s", spec, 20, 0);

    LoadOptions o;
    o.verbose = false;
    o.stream = true;
    o.max_base = 3000;
    o.gt_k = 10;
    const auto ds = load_dataset(tmp.path(), "s", o);
    CHECK(ds.streamed());
    CHECK(ds.base.empty());
    CHECK(ds.size() == 3000);
    LoadOptions in_memory = o;
    in_memory.stream = false;
    std::filesystem::remove_all(tmp.path() / "s" / "gt.n3000.q30.k10.l2.ibin");
    const auto loaded = load_dataset(tmp.path(), "s", in_memory);
    CHECK(std::equal(ds.groundtruth.data(), ds.groundtruth.data() + 300, loaded.groundtruth.data()));

    LoadOptions cut = in_memory;
    cut.dims = 8;
    const auto truncated = load_dataset(tmp.path(), "s", cut);
    CHECK(truncated.base.dim() == 8);
    CHECK(truncated.queries.dim() == 8);
    CHECK(std::equal(truncated.groundtruth.data(), truncated.groundtruth.data() + 300, loaded.groundtruth.data()));

    auto streamed = load_dataset(tmp.path(), "s", o);
    BenchOptions b;
    b.index_type = "ivfpq";
    b.build_spec = "nlist=8,M=4";
    b.search_spec = "nprobe=8";
    b.repeats = 1;
    b.latency_queries = 0;
    b.stream_train = 1000;
    b.stream_chunk = 700;
    const auto rows = run_benchmark(streamed, b, false);
    REQUIRE(rows.size() == 1);
    CHECK(rows[0].n == 3000);
    CHECK(rows[0].recall.at(10) > 0.3);
    b.index_type = "flat";
    b.build_spec = "";
    b.search_spec = "";
    CHECK_THROWS(run_benchmark(streamed, b, false));  // flat cannot be built from a stream
}
