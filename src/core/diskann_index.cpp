#include "vs/diskann_index.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>

#include "graph_common.hpp"
#include "vs/kernels.hpp"
#include "vs/kmeans.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"
#include "vs/topk.hpp"
#include "vs/vamana_index.hpp"

namespace vs {
namespace {

/// Page-aligned buffer (reads that bypass the file cache prefer aligned destinations).
struct AlignedBuffer {
    std::uint8_t* data = nullptr;
    std::size_t bytes = 0;
    explicit AlignedBuffer(std::size_t n) : bytes(n) {
        void* p = nullptr;
        if (posix_memalign(&p, 16384, n) != 0) throw std::bad_alloc();
        data = static_cast<std::uint8_t*>(p);
    }
    ~AlignedBuffer() { std::free(data); }
    AlignedBuffer(AlignedBuffer&& o) noexcept : data(std::exchange(o.data, nullptr)), bytes(o.bytes) {}
    AlignedBuffer(const AlignedBuffer&) = delete;
};

std::string temp_path() {
    std::random_device rd;
    return (std::filesystem::temp_directory_path() / ("vsearch-diskann-" + std::to_string(rd()) + std::to_string(rd()) + ".bin")).string();
}

}  // namespace

DiskAnnIndex::DiskAnnIndex(IndexConfig config) : Index(std::move(config)) {
    if (metric() == Metric::InnerProduct) throw std::invalid_argument("diskann: inner product is not supported (use l2 or cosine)");
    const Params& p = config_.params;
    for (const char* key : {"R", "L", "alpha", "seed", "repair", "entries"})
        if (p.has(key)) graph_params_.set(key, p.get_string(key, ""));
    std::size_t default_m = std::max<std::size_t>(1, dim() / 4);
    while (dim() % default_m != 0) --default_m;
    m_ = p.get_size("M", default_m);
    layout_ = p.get_string("layout", "pack");
    sector_ = p.get_size("sector", 4096);
    file_param_ = p.get_string("file", "");
    p.require_all_used("diskann build");
    if (layout_ != "pack" && layout_ != "bfs" && layout_ != "cluster" && layout_ != "id")
        throw std::invalid_argument("diskann: layout must be pack, bfs, cluster or id");
    if (sector_ < 512 || (sector_ & (sector_ - 1)) != 0) throw std::invalid_argument("diskann: sector must be a power of two >= 512");
    pq_ = std::make_unique<ProductQuantizer>(dim(), m_, 8, 25, 1234);  // validates M
}

DiskAnnIndex::~DiskAnnIndex() {
    file_.close();
    if (temporary_file_ && !path_.empty()) std::filesystem::remove(path_);
}

std::size_t DiskAnnIndex::memory_bytes() const {
    return codes_.size() + position_.size() * 4 + bfs_order_.size() * 4 + cache_records_.size() + cache_slot_.size() * 4 +
           m_ * 256 * pq_->dsub() * sizeof(float);
}

std::map<std::string, double> DiskAnnIndex::stats() const {
    return {{"ram_bytes_per_vector", n_ ? static_cast<double>(memory_bytes()) / static_cast<double>(n_) : 0},
            {"disk_bytes_per_vector", n_ ? static_cast<double>(file_.size()) / static_cast<double>(n_) : 0},
            {"record_bytes", static_cast<double>(record_bytes_)},
            {"nodes_per_sector", static_cast<double>(nodes_per_sector_)},
            {"sectors_per_node", static_cast<double>(sectors_per_node_)},
            {"graph_s", graph_seconds_},
            {"layout_s", layout_seconds_}};
}

DiskAnnIndex::Location DiskAnnIndex::locate(std::uint32_t node) const {
    const std::uint64_t slot = position_[node];
    if (nodes_per_sector_ > 0) {
        const std::uint64_t sector = slot / nodes_per_sector_;
        return {sector * sector_, static_cast<std::uint32_t>(sector_),
                static_cast<std::uint32_t>((slot % nodes_per_sector_) * record_bytes_)};
    }
    return {slot * sectors_per_node_ * sector_, static_cast<std::uint32_t>(sectors_per_node_ * sector_), 0};
}

void DiskAnnIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void DiskAnnIndex::build_owned(Matrix<float>&& base) {
    check_dim(base.dim(), "diskann build");
    Timer t;
    // 1. Graph, built in memory with Vamana (it normalizes cosine data).
    VamanaIndex graph({metric(), dim(), config_.threads, graph_params_});
    graph.build_owned(std::move(base));
    graph_seconds_ = t.seconds();
    t.reset();
    const auto& vectors = graph.vectors();
    n_ = graph.size();
    medoid_ = graph.medoid();
    entries_ = graph.entries();
    max_degree_ = graph.max_degree();

    // 2. PQ codes for navigation, kept in RAM.
    {
        const std::size_t train = std::min<std::size_t>(n_, 65536);
        pq_->train(vectors.view().slice(0, train), config_.threads);
        codes_.resize(n_ * m_);
        pq_->encode(vectors, codes_.data(), config_.threads);
    }

    // 3. Node order on disk.
    bfs_order_.clear();
    {
        std::vector<char> seen(n_, 0);
        std::vector<std::uint32_t> queue{medoid_};
        seen[medoid_] = 1;
        for (std::size_t h = 0; h < queue.size(); ++h)
            for (const std::uint32_t v : graph.neighbors(queue[h]))
                if (!seen[v]) {
                    seen[v] = 1;
                    queue.push_back(v);
                }
        for (std::uint32_t i = 0; i < n_; ++i)  // unreachable nodes, if any, go last
            if (!seen[i]) queue.push_back(i);
        bfs_order_ = std::move(queue);
    }
    record_bytes_ = dim() * sizeof(float) + 4 + 4 * max_degree_;
    nodes_per_sector_ = record_bytes_ <= sector_ ? sector_ / record_bytes_ : 0;
    sectors_per_node_ = nodes_per_sector_ ? 0 : (record_bytes_ + sector_ - 1) / sector_;
    std::vector<std::uint32_t> order;  // order[slot] = node
    if (layout_ == "id") {
        order.resize(n_);
        std::iota(order.begin(), order.end(), 0u);
    } else if (layout_ == "bfs") {
        order = bfs_order_;
    } else if (layout_ == "pack") {
        // Fill each sector with a node and as many of its not-yet-placed neighbors as fit.
        std::vector<char> placed(n_, 0);
        const std::size_t per = std::max<std::size_t>(1, nodes_per_sector_);
        for (const std::uint32_t u : bfs_order_) {
            if (placed[u]) continue;
            placed[u] = 1;
            order.push_back(u);
            for (const std::uint32_t v : graph.neighbors(u)) {
                if (order.size() % per == 0) break;
                if (!placed[v]) {
                    placed[v] = 1;
                    order.push_back(v);
                }
            }
            while (order.size() % per != 0) {  // pad the sector with the next unplaced BFS nodes
                bool any = false;
                for (const std::uint32_t w : bfs_order_)
                    if (!placed[w]) {
                        placed[w] = 1;
                        order.push_back(w);
                        any = true;
                        break;
                    }
                if (!any) break;
            }
        }
    } else {  // cluster: k-means with about one cluster per sector, nearby vectors together
        KMeansOptions o;
        o.k = std::max<std::size_t>(1, std::min(n_ / 2, n_ / std::max<std::size_t>(1, nodes_per_sector_)));
        o.iterations = 10;
        o.threads = config_.threads;
        const auto km = kmeans(vectors, o);
        std::vector<std::uint32_t> assign;
        assign_nearest(vectors, km.centroids, config_.threads, assign);
        order.resize(n_);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return assign[a] < assign[b]; });
    }
    position_.assign(n_, 0);
    for (std::size_t slot = 0; slot < order.size(); ++slot) position_[order[slot]] = static_cast<std::uint32_t>(slot);

    // 4. Write the SSD file: [vector][degree][neighbors, padded to R] per node.
    const std::uint64_t file_bytes = nodes_per_sector_ ? ((n_ + nodes_per_sector_ - 1) / nodes_per_sector_) * sector_
                                                       : static_cast<std::uint64_t>(n_) * sectors_per_node_ * sector_;
    std::vector<std::uint8_t> image(file_bytes, 0);
    for (std::uint32_t node = 0; node < n_; ++node) {
        const Location loc = locate(node);
        std::uint8_t* rec = image.data() + loc.offset + loc.within;
        std::memcpy(rec, vectors.row(node), dim() * sizeof(float));
        const auto nb = graph.neighbors(node);
        const auto degree = static_cast<std::uint32_t>(nb.size());
        std::memcpy(rec + dim() * sizeof(float), &degree, 4);
        std::memcpy(rec + dim() * sizeof(float) + 4, nb.data(), nb.size() * 4);
    }
    file_.close();
    if (temporary_file_ && !path_.empty()) std::filesystem::remove(path_);
    path_ = file_param_.empty() ? temp_path() : file_param_;
    temporary_file_ = file_param_.empty();
    write_file(path_, image);
    file_.open(path_);
    mapping_ = nullptr;
    layout_seconds_ = t.seconds();
    std::lock_guard lock(cache_mutex_);
    cache_records_.clear();
    cache_slot_.assign(n_, -1);
    cached_ = 0;
}

void DiskAnnIndex::add(MatrixView<float>) {
    throw std::invalid_argument("diskann: inserts into the SSD layout are not supported; rebuild instead");
}

void DiskAnnIndex::set_cache_nodes(std::size_t count) const {
    std::lock_guard lock(cache_mutex_);
    count = std::min(count, n_);
    if (count == cached_) return;
    cache_records_.assign(count * record_bytes_, 0);
    cache_slot_.assign(n_, -1);
    AlignedBuffer buf(std::max<std::size_t>(sector_, sectors_per_node_ * sector_));
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t node = bfs_order_[i];
        const Location loc = locate(node);
        file_.read(loc.offset, loc.bytes, buf.data);
        std::memcpy(cache_records_.data() + i * record_bytes_, buf.data + loc.within, record_bytes_);
        cache_slot_[node] = static_cast<std::int32_t>(i);
    }
    cached_ = count;
}

SearchResult DiskAnnIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const Params& p = sp.params;
    const std::size_t ef = std::max(p.get_size("ef", 64), k);
    const std::size_t beam = std::max<std::size_t>(1, p.get_size("beam", 4));
    const std::string io = p.get_string("io", "parallel");
    const std::string cache = p.get_string("cache", "nocache");
    const std::size_t cache_nodes = p.get_size("cache_nodes", 0);
    const bool reuse = p.get_int("reuse", 1) != 0;
    p.require_all_used("diskann search");
    if (io != "parallel" && io != "sync" && io != "mmap" && io != "pool")
        throw std::invalid_argument("diskann: io must be parallel, pool, sync or mmap");
    if (cache != "nocache" && cache != "os") throw std::invalid_argument("diskann: cache must be nocache or os");
    check_dim(queries.dim, "diskann search");
    SearchResult result(queries.rows, k);
    result.query_distances.assign(queries.rows, 0);
    if (k == 0 || queries.rows == 0 || n_ == 0) return result;

    file_.set_bypass_cache(cache == "nocache");
    set_cache_nodes(cache_nodes);
    if (io == "mmap" && mapping_ == nullptr) {
        mapping_ = file_.map();
        if (!mapping_) throw std::runtime_error("diskann: mmap failed");
    }

    const std::size_t d = dim();
    const bool cosine = metric() == Metric::Cosine;
    const std::uint64_t reads_before = file_.reads(), bytes_before = file_.bytes_read();
    const auto faults_before = page_faults();
    std::atomic<std::uint64_t> ndis{0}, rounds{0};

    parallel_chunks(queries.rows, sp.threads, 1, [&](std::size_t begin, std::size_t end) {
        detail::VisitedSet visited(n_);
        std::vector<float> qn(d), table(m_ * 256);
        struct Cand {
            float dist;
            std::uint32_t id;
            bool expanded;
        };
        std::vector<Cand> cand;
        std::vector<detail::Candidate> exact;
        std::vector<AlignedBuffer> buffers;
        std::vector<std::pair<std::uint64_t, std::size_t>> read_sectors;  // aligned offset -> buffer index
        std::vector<BlockFile::Request> requests;
        std::vector<std::uint32_t> picked;
        std::vector<const std::uint8_t*> records;
        std::uint64_t local = 0, local_rounds = 0;
        for (std::size_t qi = begin; qi < end; ++qi) {
            std::copy_n(queries.row(qi), d, qn.begin());
            if (cosine) normalize(qn.data(), d);
            pq_->compute_table(qn.data(), table.data());
            auto pq_dist = [&](std::uint32_t node) {
                const std::uint8_t* c = codes_.data() + static_cast<std::size_t>(node) * m_;
                float s = 0;
                for (std::size_t j = 0; j < m_; ++j) s += table[j * 256 + c[j]];
                return s;
            };
            visited.next();
            cand.clear();
            exact.clear();
            read_sectors.clear();
            std::size_t buffers_used = 0;
            std::uint64_t count = 0;
            for (const std::uint32_t e : entries_) {  // entry points are scored from RAM (PQ), no I/O
                if (visited.test_and_set(e)) continue;
                cand.push_back({pq_dist(e), e, false});
                ++count;
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
            if (cand.size() > ef) cand.resize(ef);
            while (true) {
                picked.clear();
                for (auto& c : cand) {
                    if (!c.expanded) {
                        picked.push_back(c.id);
                        c.expanded = true;
                        if (picked.size() == beam) break;
                    }
                }
                if (picked.empty()) break;
                // Fetch the records of the picked nodes: node cache, mmap, or one batch of sector reads.
                records.assign(picked.size(), nullptr);
                requests.clear();
                std::vector<std::pair<std::size_t, std::size_t>> pending;  // (picked index, buffer index)
                for (std::size_t i = 0; i < picked.size(); ++i) {
                    const std::uint32_t node = picked[i];
                    if (cached_ > 0 && cache_slot_[node] >= 0) {
                        records[i] = cache_records_.data() + static_cast<std::size_t>(cache_slot_[node]) * record_bytes_;
                        continue;
                    }
                    const Location loc = locate(node);
                    if (io == "mmap") {
                        records[i] = mapping_ + loc.offset + loc.within;
                        continue;
                    }
                    std::size_t buffer = SIZE_MAX;
                    for (const auto& [offset, b] : read_sectors)
                        if (offset == loc.offset) {
                            buffer = b;
                            break;
                        }
                    if (buffer == SIZE_MAX || !reuse) {
                        if (buffers_used == buffers.size()) buffers.emplace_back(std::max<std::size_t>(sector_, sectors_per_node_ * sector_));
                        buffer = buffers_used++;
                        requests.push_back({loc.offset, loc.bytes, buffers[buffer].data});
                        read_sectors.emplace_back(loc.offset, buffer);
                    }
                    pending.emplace_back(i, buffer);
                }
                if (!requests.empty() || (io == "mmap" && !picked.empty())) ++local_rounds;
                if (io == "pool") file_.read_batch_pool(requests.data(), requests.size());
                else file_.read_batch(requests.data(), requests.size(), io == "parallel");
                for (const auto& [i, b] : pending) records[i] = buffers[b].data + locate(picked[i]).within;
                // Exact distance of each expanded node; PQ distances for its neighbors.
                for (std::size_t i = 0; i < picked.size(); ++i) {
                    const std::uint8_t* rec = records[i];
                    const auto* vec = reinterpret_cast<const float*>(rec);
                    exact.push_back({kernels::distance<kBestKernel, true>(qn.data(), vec, d), picked[i]});
                    ++count;
                    std::uint32_t degree;
                    std::memcpy(&degree, rec + d * sizeof(float), 4);
                    const auto* nb = reinterpret_cast<const std::uint32_t*>(rec + d * sizeof(float) + 4);
                    for (std::uint32_t j = 0; j < degree; ++j) {
                        std::uint32_t v;
                        std::memcpy(&v, nb + j, 4);
                        if (visited.test_and_set(v)) continue;
                        const float dv = pq_dist(v);
                        ++count;
                        if (cand.size() >= ef && dv >= cand.back().dist) continue;
                        const Cand c{dv, v, false};
                        cand.insert(std::upper_bound(cand.begin(), cand.end(), c, [](const Cand& a, const Cand& b) { return a.dist < b.dist; }), c);
                        if (cand.size() > ef) cand.pop_back();
                    }
                }
            }
            std::sort(exact.begin(), exact.end());
            for (std::size_t j = 0; j < k && j < exact.size(); ++j) {
                result.labels_row(qi)[j] = exact[j].id;
                result.distances_row(qi)[j] = cosine ? exact[j].dist / 2 - 1 : exact[j].dist;
            }
            result.query_distances[qi] = static_cast<std::uint32_t>(count);
            local += count;
        }
        ndis += local;
        rounds += local_rounds;
    });
    result.distance_computations = ndis.load();
    result.io_rounds = rounds.load();
    if (io == "mmap") {  // page faults stand in for reads (process-wide, so measure with nothing else running)
        const auto faults = page_faults();
        result.io_reads = (faults.first - faults_before.first) + (faults.second - faults_before.second);
        result.io_bytes = result.io_reads * 16384;
    } else {
        result.io_reads = file_.reads() - reads_before;
        result.io_bytes = file_.bytes_read() - bytes_before;
    }
    return result;
}

void DiskAnnIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(n_));
    out.pod(static_cast<std::uint64_t>(record_bytes_));
    out.pod(static_cast<std::uint64_t>(nodes_per_sector_));
    out.pod(static_cast<std::uint64_t>(sectors_per_node_));
    out.pod(static_cast<std::uint64_t>(max_degree_));
    out.pod(medoid_);
    pq_->save(out);
    out.array(codes_.data(), codes_.size());
    out.array(position_.data(), position_.size());
    out.array(bfs_order_.data(), bfs_order_.size());
    out.pod(static_cast<std::uint64_t>(entries_.size()));
    out.array(entries_.data(), entries_.size());
    out.string(std::filesystem::absolute(path_).string());
    const_cast<DiskAnnIndex*>(this)->temporary_file_ = false;  // a saved index keeps its SSD file
}

void DiskAnnIndex::load_payload(BinaryReader& in) {
    n_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    record_bytes_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    nodes_per_sector_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    sectors_per_node_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    max_degree_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    medoid_ = in.pod<std::uint32_t>();
    pq_->load(in);
    codes_.resize(n_ * m_);
    in.array(codes_.data(), codes_.size());
    position_.resize(n_);
    in.array(position_.data(), n_);
    bfs_order_.resize(n_);
    in.array(bfs_order_.data(), n_);
    entries_.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(entries_.data(), entries_.size());
    path_ = in.string();
    temporary_file_ = false;
    file_.open(path_);
    cache_slot_.assign(n_, -1);
}

}  // namespace vs
