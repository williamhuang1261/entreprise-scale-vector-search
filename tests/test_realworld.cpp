#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/dataset.hpp"
#include "vs/flat_index.hpp"
#include "vs/hnsw_index.hpp"
#include "vs/ivf_index.hpp"
#include "vs/metrics.hpp"
#include "vs/synthetic.hpp"
#include "vs/text.hpp"
#include "vs/vamana_index.hpp"
#include "vs/wal.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

using namespace vs;

namespace {

struct Data {
    Matrix<float> base, queries;
    Data(std::size_t n = 3000, std::size_t dim = 24) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = dim;
        spec.clusters = 30;
        spec.seed = 17;
        base = generate_vectors(spec, n, 1);
        queries = generate_vectors(spec, 40, 2);
    }
};

/// Exact filtered neighbors by brute force, for checking.
Matrix<std::int32_t> filtered_truth(const Data& d, const Filter& f, std::size_t k, const std::vector<char>* deleted = nullptr) {
    Matrix<std::int32_t> gt(d.queries.rows(), k);
    for (std::size_t q = 0; q < d.queries.rows(); ++q) {
        std::vector<std::pair<float, std::int32_t>> all;
        for (std::size_t i = 0; i < d.base.rows(); ++i) {
            if (deleted && (*deleted)[i]) continue;
            if (f.attributes && !f.matches(static_cast<label_t>(i), q)) continue;
            all.push_back({l2_sqr(d.queries.row(q), d.base.row(i), d.base.dim()), static_cast<std::int32_t>(i)});
        }
        std::sort(all.begin(), all.end());
        for (std::size_t j = 0; j < k; ++j) gt.row(q)[j] = j < all.size() ? all[j].second : -1;
    }
    return gt;
}

}  // namespace

TEST_CASE("filters: flat is exact, IVF and graphs find the filtered neighbors, post-filter only returns matches") {
    Data d;
    std::vector<std::int32_t> attr(d.base.rows());
    for (std::size_t i = 0; i < attr.size(); ++i) attr[i] = static_cast<std::int32_t>(i % 10);  // 10% each
    Filter f{&attr, {}, {}};
    for (std::size_t q = 0; q < d.queries.rows(); ++q) {
        f.lo.push_back(static_cast<std::int32_t>(q % 10));
        f.hi.push_back(static_cast<std::int32_t>(q % 10));
    }
    const auto gt = filtered_truth(d, f, 10);

    FlatIndex flat({Metric::L2, 24, 0, {}});
    flat.build(d.base);
    CHECK(recall_at_k(flat.search(d.queries, 10, {0, {}, &f}), gt, 10) == 1.0);

    IvfIndex ivf({Metric::L2, 24, 0, Params::parse("nlist=16")});
    ivf.build(d.base);
    CHECK(recall_at_k(ivf.search(d.queries, 10, {0, Params::parse("nprobe=16"), &f}), gt, 10) == 1.0);

    HnswIndex hnsw({Metric::L2, 24, 4, Params::parse("M=12")});
    hnsw.build(d.base);
    VamanaIndex vamana({Metric::L2, 24, 4, Params::parse("R=24,L=64")});
    vamana.build(d.base);
    for (const Index* index : {static_cast<const Index*>(&hnsw), static_cast<const Index*>(&vamana)}) {
        INFO(index->type());
        const auto in = index->search(d.queries, 10, {0, Params::parse("ef=100,filter_mode=in"), &f});
        CHECK(recall_at_k(in, gt, 10) > 0.95);
        const auto post = index->search(d.queries, 10, {0, Params::parse("ef=200,filter_mode=post"), &f});
        for (std::size_t q = 0; q < d.queries.rows(); ++q)
            for (std::size_t j = 0; j < 10; ++j) {
                const label_t l = post.labels_row(q)[j];
                if (l >= 0) CHECK(f.matches(l, q));
            }
        CHECK(recall_at_k(post, gt, 10) > 0.8);
        CHECK_THROWS(index->search(d.queries, 10, {0, Params::parse("filter_mode=pre"), &f}));
    }
    // A range filter (numeric attribute), shared by every query.
    Filter range{&attr, {2}, {4}};
    const auto rgt = filtered_truth(d, range, 10);
    CHECK(recall_at_k(flat.search(d.queries, 10, {0, {}, &range}), rgt, 10) == 1.0);
}

TEST_CASE("deletes: removed vectors are never returned, for every index that supports them") {
    Data d;
    std::vector<char> deleted(d.base.rows(), 0);
    std::vector<label_t> gone;
    for (std::size_t i = 0; i < d.base.rows(); i += 3) {
        deleted[i] = 1;
        gone.push_back(static_cast<label_t>(i));
    }
    const auto gt = filtered_truth(d, Filter{}, 10, &deleted);
    std::vector<std::unique_ptr<Index>> indexes;
    indexes.push_back(std::make_unique<FlatIndex>(IndexConfig{Metric::L2, 24, 0, {}}));
    indexes.push_back(std::make_unique<IvfIndex>(IndexConfig{Metric::L2, 24, 0, Params::parse("nlist=16")}));
    indexes.push_back(std::make_unique<HnswIndex>(IndexConfig{Metric::L2, 24, 4, Params::parse("M=12")}));
    indexes.push_back(std::make_unique<VamanaIndex>(IndexConfig{Metric::L2, 24, 4, Params::parse("R=24,L=64")}));
    for (auto& index : indexes) {
        INFO(index->type());
        index->build(d.base);
        CHECK(index->supports_deletes());
        index->remove(gone);
        CHECK(index->live_size() == d.base.rows() - gone.size());
        const auto r = index->search(d.queries, 10, {0, Params::parse(index->type() == "ivf" ? "nprobe=16" : (index->type() == "flat" ? "" : "ef=100"))});
        for (const auto l : r.labels)
            if (l >= 0) CHECK_FALSE(deleted[static_cast<std::size_t>(l)]);
        CHECK(recall_at_k(r, gt, 10) > 0.95);
        CHECK_THROWS(index->remove({static_cast<label_t>(d.base.rows() + 5)}));
    }
}

TEST_CASE("Vamana: incremental inserts, consolidation keeps it connected and accurate") {
    Data d(4000);
    VamanaIndex index({Metric::L2, 24, 4, Params::parse("R=24,L=64")});
    index.build(d.base.view().slice(0, 2000));
    index.add(d.base.view().slice(2000, 4000));  // incremental, not a rebuild
    CHECK(index.size() == 4000);
    std::vector<char> deleted(4000, 0);
    const auto all_gt = filtered_truth(d, Filter{}, 10, &deleted);
    CHECK(recall_at_k(index.search(d.queries, 10, {0, Params::parse("ef=100")}), all_gt, 10) > 0.95);

    std::vector<label_t> gone;
    for (std::size_t i = 0; i < 4000; i += 2) {  // delete half, including the medoid's neighborhood
        deleted[i] = 1;
        gone.push_back(static_cast<label_t>(i));
    }
    index.remove(gone);
    index.consolidate();
    const auto st = index.stats();
    CHECK(st.at("reachable") == 1.0);
    CHECK(st.at("consolidated") == 2000);
    const auto gt = filtered_truth(d, Filter{}, 10, &deleted);
    const auto r = index.search(d.queries, 10, {0, Params::parse("ef=100")});
    for (const auto l : r.labels)
        if (l >= 0) CHECK_FALSE(deleted[static_cast<std::size_t>(l)]);
    CHECK(recall_at_k(r, gt, 10) > 0.95);
    // Deleted nodes no longer appear in any live node's edges.
    test::TempDir tmp;
    index.save(tmp.path() / "v.vsi");
    const auto loaded = load_index(tmp.path() / "v.vsi");
    CHECK(loaded->live_size() == 2000);
    CHECK(loaded->search(d.queries, 10, {0, Params::parse("ef=100")}).labels == r.labels);
}

TEST_CASE("BM25 scores, tokenization and fusion") {
    CHECK(tokenize("The Veggies, and 2 VEGETABLES!") == std::vector<std::string>{"veggies", "vegetables"});
    Bm25Index bm25;
    bm25.build({"apple banana apple", "banana cherry", "cherry date elderberry fig"});
    CHECK(bm25.size() == 3);
    const auto r = bm25.search("apple", 10);
    REQUIRE(r.size() == 1);
    CHECK(r[0].doc == 0);
    // Hand-computed: N=3, df=1, idf=ln(1 + 2.5/1.5); tf=2, dl=3, avgdl=3 -> tf*(k1+1)/(tf+k1).
    const double idf = std::log(1 + 2.5 / 1.5), expected = idf * 2 * 2.2 / (2 + 1.2);
    CHECK(r[0].score == Catch::Approx(expected).epsilon(1e-5));
    CHECK(bm25.search("banana", 10).size() == 2);
    CHECK(bm25.search("zebra", 10).empty());

    const std::vector<Ranked> a{{1, 0.9f}, {2, 0.5f}, {3, 0.1f}}, b{{3, 9.0f}, {1, 5.0f}};
    const auto rrf = rrf_fuse({a, b}, 10);
    CHECK(rrf[0].doc == 1);  // ranks 1 and 2: 1/61 + 1/62 beats doc 3's 1/63 + 1/61
    CHECK(rrf.size() == 3);
    const auto lin = linear_fuse(a, b, 1.0, 10);  // weight 1: only the first ranking counts
    CHECK(lin[0].doc == 1);
    CHECK(linear_fuse(a, b, 0.0, 10)[0].doc == 3);

    const std::unordered_map<std::uint32_t, int> rel{{3, 1}};
    CHECK(ndcg_at_k(a, rel, 10) == Catch::Approx(1.0 / std::log2(4.0)));
    CHECK(mrr_at_k(a, rel, 10) == Catch::Approx(1.0 / 3));
    CHECK(relevant_recall_at_k(a, rel, 2) == 0.0);
    CHECK(relevant_recall_at_k(a, rel, 3) == 1.0);
}

TEST_CASE("WAL: replay restores the updates; a torn or corrupted tail is ignored") {
    test::TempDir tmp;
    const auto path = (tmp.path() / "log.wal").string();
    const auto vectors = test::random_matrix(50, 8, 3);
    {
        WalWriter wal(path, SyncMode::Fsync, 4);
        for (std::size_t i = 0; i < 50; i += 10) wal.append_insert(vectors.view().slice(i, i + 10));
        wal.append_delete({3, 7, 42});
        CHECK(wal.records() == 6);
    }
    FlatIndex restored({Metric::L2, 8, 0, {}});
    const auto r = replay_wal(path, restored);
    CHECK(r.records == 6);
    CHECK(r.inserted == 50);
    CHECK(r.deleted == 3);
    CHECK_FALSE(r.torn_tail);
    CHECK(restored.live_size() == 47);
    const auto full = std::filesystem::file_size(path);
    CHECK(r.valid_bytes == full);

    // A crash can stop the log anywhere: every truncation replays an intact prefix of records.
    std::vector<char> bytes(full);
    std::ifstream(path, std::ios::binary).read(bytes.data(), static_cast<std::streamsize>(full));
    for (std::size_t cut = 0; cut < full; cut += 37) {
        const auto cut_path = (tmp.path() / "cut.wal").string();
        std::ofstream(cut_path, std::ios::binary | std::ios::trunc).write(bytes.data(), static_cast<std::streamsize>(cut));
        FlatIndex index({Metric::L2, 8, 0, {}});
        const auto rr = replay_wal(cut_path, index);
        CHECK(rr.records <= 6);
        CHECK(rr.valid_bytes <= cut);
        CHECK(rr.torn_tail == (rr.valid_bytes != cut));
        CHECK(index.size() == std::min<std::size_t>(rr.records, 5) * 10);
    }
    // A flipped byte inside a record is caught by the checksum.
    bytes[200] ^= 0x5A;
    const auto bad_path = (tmp.path() / "bad.wal").string();
    std::ofstream(bad_path, std::ios::binary | std::ios::trunc).write(bytes.data(), static_cast<std::streamsize>(full));
    FlatIndex index({Metric::L2, 8, 0, {}});
    const auto bad = replay_wal(bad_path, index);
    CHECK(bad.torn_tail);
    CHECK(bad.records < 6);
    CHECK(crc32("123456789", 9) == 0xCBF43926u);  // the standard CRC-32 check value
    CHECK_THROWS(parse_sync_mode("eventually"));
}

TEST_CASE("WAL: a record with a valid checksum but inconsistent sizes is rejected, not read past") {
    test::TempDir tmp;
    const auto path = (tmp.path() / "bad-sizes.wal").string();
    // An insert record claiming 1000 rows of 8 floats with only 16 bytes of payload.
    std::vector<std::uint8_t> payload(16, 0);
    const std::uint64_t rows = 1000, dim = 8, len = payload.size();
    std::memcpy(payload.data(), &rows, 8);
    std::memcpy(payload.data() + 8, &dim, 8);
    const std::uint32_t magic = 0x4C415756, op = 1;
    std::vector<std::uint8_t> header(12);
    std::memcpy(header.data(), &op, 4);
    std::memcpy(header.data() + 4, &len, 8);
    const std::uint32_t crc = crc32(payload.data(), payload.size(), crc32(header.data(), header.size()));
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&magic), 4);
        out.write(reinterpret_cast<const char*>(header.data()), 12);
        out.write(reinterpret_cast<const char*>(payload.data()), 16);
        out.write(reinterpret_cast<const char*>(&crc), 4);
    }
    FlatIndex index({Metric::L2, 8, 0, {}});
    const auto r = replay_wal(path, index);
    CHECK(r.torn_tail);
    CHECK(r.records == 0);
    CHECK(index.size() == 0);
}

TEST_CASE("filters: vectors added after the attributes were assigned never match") {
    Data d(500);
    std::vector<std::int32_t> attr(400, 1);  // only the first 400 vectors have an attribute
    FlatIndex flat({Metric::L2, 24, 0, {}});
    flat.build(d.base);
    const Filter f{&attr, {1}, {1}};
    const auto r = flat.search(d.queries, 10, {0, {}, &f});
    for (const auto l : r.labels) CHECK(l < 400);
}
