#include "vs/index.hpp"

#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

#include "vs/diskann_index.hpp"
#include "vs/flat_index.hpp"
#include "vs/hnsw_index.hpp"
#include "vs/ivf_index.hpp"
#include "vs/ivfpq_index.hpp"
#include "vs/kdtree_index.hpp"
#include "vs/lsh_index.hpp"
#include "vs/quant_index.hpp"
#include "vs/vamana_index.hpp"

namespace vs {
namespace {

constexpr std::uint32_t kIndexMagic = 0x58495356;  // "VSIX" little-endian
constexpr std::uint32_t kIndexVersion = 1;

struct Registry;
void register_builtin_indexes(Registry& r);

struct Registry {
    Registry() { register_builtin_indexes(*this); }
    std::mutex mutex;
    std::map<std::string, std::pair<IndexInfo, IndexFactory>, std::less<>> entries;
};

void register_builtin_indexes(Registry& r) {
    auto add = [&r](IndexInfo info, IndexFactory factory) {
        auto name = info.name;
        r.entries.emplace(std::move(name), std::make_pair(std::move(info), std::move(factory)));
    };
    // Add one line per new index type here.
    add({"flat", "Exact brute-force search (baseline and ground truth)", "storage=fp32|fp16",
         "strategy=query|database|blocked|gemm, kernel, topk, qblock, dblock, blas"},
        [](const IndexConfig& c) { return std::make_unique<FlatIndex>(c); });
    add({"ivf", "Inverted file: k-means clusters, scan the nprobe nearest (IVF-Flat)",
         "nlist, train_size, iterations, init=random|kmeans++, minibatch, seed, storage=fp32|fp16",
         "nprobe, strategy=query|grouped, topk, kernel, gemm_min"},
        [](const IndexConfig& c) { return std::make_unique<IvfIndex>(c); });
    add({"kdtree", "k-d tree, best-bin-first; exact unless max_leaves is set", "leaf_size", "max_leaves"},
        [](const IndexConfig& c) { return std::make_unique<KdTreeIndex>(c); });
    add({"lsh", "Locality-sensitive hashing (simhash / p-stable) with multi-probe",
         "family=simhash|pstable, tables, bits, w_factor, seed", "probes, prefetch, topk"},
        [](const IndexConfig& c) { return std::make_unique<LshIndex>(c); });
    add({"hnsw", "Hierarchical navigable small world graph", "M, ef_construction, heuristic=0|1, hierarchy=0|1, seed",
         "ef"},
        [](const IndexConfig& c) { return std::make_unique<HnswIndex>(c); });
    add({"vamana", "Vamana graph (DiskANN): single layer, RobustPrune, medoid entry", "R, L, alpha, passes, seed, repair, entries", "ef"},
        [](const IndexConfig& c) { return std::make_unique<VamanaIndex>(c); });
    add({"quant", "Brute force over compressed codes (SQ, binary, PQ, OPQ, RaBitQ, 4-bit fast-scan), optional re-rank",
         "q=sq8|sq4|bin|pq|opq|rabitq, M, nbits=8|4, iterations, opq_iters, train_size, keep_raw, seed", "rerank"},
        [](const IndexConfig& c) { return std::make_unique<QuantIndex>(c); });
    add({"ivfpq", "Inverted file with product-quantized residuals (IVF-PQ), streaming builds",
         "nlist, M, nbits=8|4, train_size, iterations, pq_iterations, keep_raw, seed", "nprobe, rerank"},
        [](const IndexConfig& c) { return std::make_unique<IvfPqIndex>(c); });
    add({"diskann", "SSD-resident Vamana graph: PQ codes in RAM, vectors and edges in 4 KB sectors (DiskANN)",
         "R, L, alpha, seed, repair, entries, M, layout=pack|bfs|cluster|id, sector, file",
         "ef, beam, io=parallel|pool|sync|mmap, cache=nocache|os, cache_nodes, reuse"},
        [](const IndexConfig& c) { return std::make_unique<DiskAnnIndex>(c); });
}

Registry& registry() {
    static Registry r;
    return r;
}

}  // namespace

SearchResult::SearchResult(std::size_t nq_, std::size_t k_)
    : nq(nq_), k(k_), labels(nq_ * k_, -1), distances(nq_ * k_, std::numeric_limits<float>::infinity()) {}

void Index::check_dim(std::size_t dim, std::string_view what) const {
    if (dim != config_.dim) {
        throw std::invalid_argument(std::string(what) + ": dimension " + std::to_string(dim) +
                                    " does not match index dimension " + std::to_string(config_.dim));
    }
}

void Index::remove(const std::vector<label_t>&) {
    throw std::invalid_argument("index type '" + std::string(type()) + "' does not support deletes");
}

void Index::train(MatrixView<float>) {
    throw std::invalid_argument("index type '" + std::string(type()) + "' does not support streaming builds");
}

void Index::save(const std::filesystem::path& path) const {
    BinaryWriter out(path);
    out.pod(kIndexMagic);
    out.pod(kIndexVersion);
    out.string(std::string(type()));
    out.pod(static_cast<std::uint32_t>(config_.metric));
    out.pod(static_cast<std::uint64_t>(config_.dim));
    out.string(config_.params.to_string());
    save_payload(out);
    out.close();
}

std::unique_ptr<Index> load_index(const std::filesystem::path& path, std::size_t threads) {
    BinaryReader in(path);
    if (in.pod<std::uint32_t>() != kIndexMagic) throw std::runtime_error("'" + path.string() + "' is not an index file");
    const auto version = in.pod<std::uint32_t>();
    if (version != kIndexVersion)
        throw std::runtime_error("'" + path.string() + "': unsupported index version " + std::to_string(version));
    const auto type = in.string();
    IndexConfig config;
    const auto metric = in.pod<std::uint32_t>();
    if (metric > static_cast<std::uint32_t>(Metric::Cosine)) throw std::runtime_error("corrupt metric in index file");
    config.metric = static_cast<Metric>(metric);
    config.dim = static_cast<std::size_t>(in.pod<std::uint64_t>());
    config.params = Params::parse(in.string());
    config.threads = threads;
    auto index = make_index(type, config);
    index->load_payload(in);
    return index;
}

void register_index(IndexInfo info, IndexFactory factory) {
    auto& r = registry();
    std::lock_guard lock(r.mutex);
    auto name = info.name;
    if (!r.entries.emplace(name, std::make_pair(std::move(info), std::move(factory))).second)
        throw std::invalid_argument("index type '" + name + "' is already registered");
}

std::unique_ptr<Index> make_index(std::string_view name, const IndexConfig& config) {
    auto& r = registry();
    IndexFactory factory;
    {
        std::lock_guard lock(r.mutex);
        const auto it = r.entries.find(name);
        if (it == r.entries.end()) {
            std::string known;
            for (const auto& [n, e] : r.entries) known += (known.empty() ? "" : ", ") + n;
            throw std::invalid_argument("unknown index type '" + std::string(name) + "' (known: " + known + ")");
        }
        factory = it->second.second;
    }
    if (config.dim == 0) throw std::invalid_argument("index dimension must be > 0");
    return factory(config);
}

std::vector<IndexInfo> list_indexes() {
    auto& r = registry();
    std::lock_guard lock(r.mutex);
    std::vector<IndexInfo> out;
    for (const auto& [name, entry] : r.entries) out.push_back(entry.first);
    return out;
}

}  // namespace vs
