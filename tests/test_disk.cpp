#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/dataset.hpp"
#include "vs/disk.hpp"
#include "vs/diskann_index.hpp"
#include "vs/ivfpq_index.hpp"
#include "vs/metrics.hpp"
#include "vs/synthetic.hpp"
#include "vs/vamana_index.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <thread>

using namespace vs;

TEST_CASE("BlockFile: reads, batches (sync, parallel, pool), counters, cache bypass, mmap") {
    test::TempDir tmp;
    const auto path = (tmp.path() / "f.bin").string();
    std::vector<std::uint8_t> data(64 * 1024);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i * 7 + 3);
    write_file(path, data);
    BlockFile f(path);
    CHECK(f.size() == data.size());
    for (bool bypass : {false, true}) {
        f.set_bypass_cache(bypass);
        std::vector<std::uint8_t> buf(4096);
        f.read(8192, 4096, buf.data());
        CHECK(std::memcmp(buf.data(), data.data() + 8192, 4096) == 0);
        std::vector<std::vector<std::uint8_t>> bufs(12, std::vector<std::uint8_t>(4096));
        std::vector<BlockFile::Request> reqs;
        for (std::size_t i = 0; i < bufs.size(); ++i) reqs.push_back({(i * 5 % 16) * 4096, 4096, bufs[i].data()});
        for (int mode = 0; mode < 3; ++mode) {
            for (auto& b : bufs) std::fill(b.begin(), b.end(), 0);
            if (mode == 2) f.read_batch_pool(reqs.data(), reqs.size());
            else f.read_batch(reqs.data(), reqs.size(), mode == 1);
            for (std::size_t i = 0; i < bufs.size(); ++i)
                CHECK(std::memcmp(bufs[i].data(), data.data() + reqs[i].offset, 4096) == 0);
        }
    }
    CHECK(f.reads() == 2 * (1 + 3 * 12));
    CHECK(f.bytes_read() == f.reads() * 4096);
    const std::uint8_t* m = f.map();
    REQUIRE(m != nullptr);
    CHECK(m[12345] == data[12345]);
    CHECK_THROWS(BlockFile((tmp.path() / "missing").string()));
}

TEST_CASE("BlockFile pool survives many concurrent callers") {
    test::TempDir tmp;
    const auto path = (tmp.path() / "g.bin").string();
    std::vector<std::uint8_t> data(256 * 1024);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i % 253);
    write_file(path, data);
    BlockFile f(path);
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            std::vector<std::vector<std::uint8_t>> bufs(6, std::vector<std::uint8_t>(4096));
            for (int round = 0; round < 200; ++round) {
                std::vector<BlockFile::Request> reqs;
                for (std::size_t i = 0; i < bufs.size(); ++i) reqs.push_back({((t * 31 + round * 7 + i * 13) % 64) * 4096, 4096, bufs[i].data()});
                f.read_batch_pool(reqs.data(), reqs.size());
                for (std::size_t i = 0; i < bufs.size(); ++i)
                    if (std::memcmp(bufs[i].data(), data.data() + reqs[i].offset, 4096) != 0) ++bad;
            }
        });
    for (auto& th : threads) th.join();
    CHECK(bad == 0);
}

namespace {
struct Fixture {
    Matrix<float> base, queries;
    Matrix<std::int32_t> gt;
    Fixture(Metric metric, std::size_t dim) {
        SyntheticSpec spec;
        spec.kind = "clustered";
        spec.dim = dim;
        spec.clusters = 40;
        spec.seed = 13;
        base = generate_vectors(spec, 3000, 1);
        queries = generate_vectors(spec, 50, 2);
        gt = compute_groundtruth(base, queries, metric, 10);
    }
};
}  // namespace

TEST_CASE("DiskANN: recall like in-memory Vamana; layout, I/O mode and cache never change the answers") {
    // 128-d records with 512-byte sectors span two sectors, exercising the multi-sector path.
    for (auto [metric, dim] : {std::pair{Metric::L2, std::size_t{32}}, std::pair{Metric::Cosine, std::size_t{128}}}) {
        INFO(to_string(metric) << " dim=" << dim);
        Fixture f(metric, dim);
        SearchResult reference;
        for (const char* layout : {"pack", "id", "bfs", "cluster"}) {
            INFO(layout);
            // Well-separated clusters in 128 dimensions need several entry points (see the graph test).
            const std::string extra = dim == 128 ? ",M=32,sector=512,entries=64" : ",M=8";
            DiskAnnIndex index({metric, dim, 4, Params::parse("R=24,L=64" + extra + ",layout=" + layout)});
            index.build(f.base);
            CHECK(index.size() == 3000);
            if (dim == 128) CHECK(index.stats().at("sectors_per_node") == 2);
            const auto r = index.search(f.queries, 10, {1, Params::parse("ef=64,beam=4")});
            CHECK(recall_at_k(r, f.gt, 10) > (dim == 128 ? 0.85 : 0.95));
            CHECK(r.io_reads > 0);
            CHECK(r.io_rounds > 0);
            CHECK(r.io_reads <= static_cast<std::uint64_t>(50) * 100);  // bounded by the expansions
            if (reference.labels.empty()) reference = r;
            for (const char* spec : {"ef=64,beam=4,io=sync", "ef=64,beam=4,io=pool", "ef=64,beam=4,io=mmap",
                                     "ef=64,beam=4,cache=os", "ef=64,beam=4,cache_nodes=300", "ef=64,beam=4,reuse=0"}) {
                INFO(spec);
                CHECK(index.search(f.queries, 10, {1, Params::parse(spec)}).labels == r.labels);
            }
            const auto cached = index.search(f.queries, 10, {1, Params::parse("ef=64,beam=4,cache_nodes=3000")});
            CHECK(cached.io_reads == 0);  // everything served from RAM
            (void)index.search(f.queries, 10, {1, Params::parse("cache_nodes=0")});  // drop the node cache again
            CHECK(index.stats().at("ram_bytes_per_vector") < index.stats().at("disk_bytes_per_vector"));
        }
    }
}

TEST_CASE("DiskANN: save/load keeps the SSD file; validation") {
    Fixture f(Metric::L2, 16);
    test::TempDir tmp;
    const auto file = (tmp.path() / "graph.bin").string();
    {
        DiskAnnIndex index({Metric::L2, 16, 0, Params::parse("R=16,L=40,M=4,file=" + file)});
        index.build(f.base);
        index.save(tmp.path() / "d.vsi");
        const auto loaded = load_index(tmp.path() / "d.vsi");
        CHECK(loaded->search(f.queries, 10, {0, Params::parse("ef=32")}).labels ==
              index.search(f.queries, 10, {0, Params::parse("ef=32")}).labels);
        CHECK_THROWS(index.add(f.base.view().slice(0, 10)));
        CHECK_THROWS(index.search(f.queries, 10, {0, Params::parse("io=uring")}));
    }
    CHECK(std::filesystem::exists(file));
    CHECK_THROWS(DiskAnnIndex({Metric::InnerProduct, 16, 0, {}}));
    CHECK_THROWS(DiskAnnIndex({Metric::L2, 16, 0, Params::parse("layout=hilbert")}));
    CHECK_THROWS(DiskAnnIndex({Metric::L2, 16, 0, Params::parse("sector=1000")}));
}

TEST_CASE("IVF-PQ: re-ranking from SSD gives the same answers as from RAM") {
    Fixture f(Metric::L2, 32);
    IvfPqIndex ram({Metric::L2, 32, 0, Params::parse("nlist=16,M=8,keep_raw=1")});
    IvfPqIndex ssd({Metric::L2, 32, 0, Params::parse("nlist=16,M=8,keep_raw=1,raw=disk")});
    ram.build(f.base);
    ssd.build(f.base);
    const auto a = ram.search(f.queries, 10, {0, Params::parse("nprobe=8,rerank=10")});
    for (const char* io : {"parallel", "pool", "sync"}) {
        INFO(io);
        const auto b = ssd.search(f.queries, 10, {0, Params::parse(std::string("nprobe=8,rerank=10,io=") + io)});
        CHECK(b.labels == a.labels);
        CHECK(b.io_reads == 50 * 100);  // one read per re-ranked candidate
        CHECK(b.io_rounds == 50);       // one batch per query
    }
    CHECK(ssd.memory_bytes() < ram.memory_bytes());
    test::TempDir tmp;
    ssd.save(tmp.path() / "ssd.vsi");
    CHECK(load_index(tmp.path() / "ssd.vsi")->search(f.queries, 10, {0, Params::parse("nprobe=8,rerank=10")}).labels == a.labels);
}

TEST_CASE("Vamana on well-separated clusters: repair keeps every node reachable, entry points restore recall") {
    // In 128 dimensions every cluster-mate looks equally diverse, so each node's edge list fills
    // with cluster-mates and pruning cuts all edges between clusters: islands.
    SyntheticSpec spec;
    spec.kind = "clustered";
    spec.dim = 128;
    spec.clusters = 40;
    spec.seed = 13;
    const auto base = generate_vectors(spec, 3000, 1), queries = generate_vectors(spec, 50, 2);
    const auto gt = compute_groundtruth(base, queries, Metric::L2, 10);
    VamanaIndex islands({Metric::L2, 128, 4, Params::parse("repair=0")});
    islands.build(base);
    CHECK(islands.stats().at("reachable") < 0.1);
    VamanaIndex repaired({Metric::L2, 128, 4, {}});
    repaired.build(base);
    CHECK(repaired.stats().at("reachable") == 1.0);
    VamanaIndex entries({Metric::L2, 128, 4, Params::parse("entries=64")});
    entries.build(base);
    CHECK(entries.stats().at("reachable") == 1.0);
    const double single = recall_at_k(repaired.search(queries, 10, {0, Params::parse("ef=64")}), gt, 10);
    const double many = recall_at_k(entries.search(queries, 10, {0, Params::parse("ef=64")}), gt, 10);
    CHECK(many > 0.9);
    CHECK(many > single + 0.5);
    test::TempDir tmp;
    entries.save(tmp.path() / "v.vsi");
    CHECK(load_index(tmp.path() / "v.vsi")->search(queries, 10, {0, Params::parse("ef=64")}).labels ==
          entries.search(queries, 10, {0, Params::parse("ef=64")}).labels);
}
