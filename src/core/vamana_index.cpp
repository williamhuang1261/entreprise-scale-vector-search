#include "vs/vamana_index.hpp"

#include <atomic>
#include <numeric>
#include <random>
#include <stdexcept>

#include "graph_common.hpp"
#include "vs/flat_index.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"

namespace vs {

using detail::Candidate;

VamanaIndex::VamanaIndex(IndexConfig config) : Index(std::move(config)) {
    const Params& p = config_.params;
    r_ = std::max<std::size_t>(2, p.get_size("R", 32));
    l_ = std::max<std::size_t>(1, p.get_size("L", 100));
    alpha_ = static_cast<float>(p.get_double("alpha", 1.2));
    passes_ = std::max<std::size_t>(1, p.get_size("passes", 2));
    seed_ = static_cast<std::uint64_t>(p.get_int("seed", 7));
    p.require_all_used("vamana build");
    if (alpha_ < 1.0f) throw std::invalid_argument("vamana: alpha must be >= 1");
    locks_ = std::make_unique<detail::LockStripes>();
    visited_ = std::make_unique<detail::VisitedPool>();
}

VamanaIndex::~VamanaIndex() = default;

detail::GraphSpace VamanaIndex::space() const { return {data_.data(), dim(), metric() != Metric::InnerProduct}; }

std::size_t VamanaIndex::memory_bytes() const { return data_.bytes() + graph_.size() * sizeof(std::uint32_t); }

std::map<std::string, double> VamanaIndex::stats() const {
    std::map<std::string, double> s;
    if (n_ == 0) return s;
    double degree = 0;
    for (std::uint32_t i = 0; i < n_; ++i) degree += links(i)[0];
    s["mean_degree"] = degree / static_cast<double>(n_);
    s["graph_bytes_per_vector"] = static_cast<double>(graph_.size() * sizeof(std::uint32_t)) / static_cast<double>(n_);
    s["build_passes_s"] = build_passes_seconds_;
    std::vector<char> seen(n_, 0);
    std::vector<std::uint32_t> stack{medoid_};
    seen[medoid_] = 1;
    std::size_t reached = 1;
    while (!stack.empty()) {
        const std::uint32_t u = stack.back();
        stack.pop_back();
        const std::uint32_t* e = links(u);
        for (std::uint32_t j = 1; j <= e[0]; ++j)
            if (!seen[e[j]]) {
                seen[e[j]] = 1;
                ++reached;
                stack.push_back(e[j]);
            }
    }
    s["reachable"] = static_cast<double>(reached) / static_cast<double>(n_);
    return s;
}

void VamanaIndex::build_graph() {
    const detail::GraphSpace sp = space();
    const std::size_t n = n_;
    graph_.assign(n * (r_ + 1), 0);
    visited_->reset(n);
    if (n == 0) return;

    // Medoid: the vector closest to the mean, the search entry point.
    std::vector<float> mean(dim(), 0.0f);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < dim(); ++j) mean[j] += data_.row(i)[j] / static_cast<float>(n);
    {
        FlatIndex flat({metric() == Metric::InnerProduct ? Metric::InnerProduct : Metric::L2, dim(), config_.threads, {}});
        flat.build(data_);
        medoid_ = static_cast<std::uint32_t>(flat.search(MatrixView<float>{mean.data(), 1, dim()}, 1, {config_.threads, {}}).labels[0]);
    }

    // Start from a random graph with R/2 out-edges per node.
    std::mt19937_64 rng(seed_);
    const std::size_t init = std::min(r_ / 2 + 1, n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t* e = links(static_cast<std::uint32_t>(i));
        std::uniform_int_distribution<std::uint32_t> pick(0, static_cast<std::uint32_t>(n - 1));
        while (e[0] < init) {
            const std::uint32_t v = pick(rng);
            if (v == i || std::find(e + 1, e + 1 + e[0], v) != e + 1 + e[0]) continue;
            e[1 + e[0]++] = v;
        }
    }

    Timer timer;
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    for (std::size_t pass = 0; pass < passes_; ++pass) {
        const float alpha = pass + 1 == passes_ ? alpha_ : 1.0f;
        std::shuffle(order.begin(), order.end(), rng);
        parallel_chunks(n, config_.threads, 64, [&](std::size_t b, std::size_t e) {
            auto visited = visited_->get();
            std::vector<std::uint32_t> scratch, chosen, pruned;
            std::vector<Candidate> found, expanded, pool;
            auto locked = [&](std::uint32_t u) -> std::span<const std::uint32_t> {
                std::lock_guard lock((*locks_)[u]);
                const std::uint32_t* l = links(u);
                scratch.assign(l + 1, l + 1 + l[0]);
                return scratch;
            };
            for (std::size_t idx = b; idx < e; ++idx) {
                const std::uint32_t p = order[idx];
                const float* q = sp.row(p);
                expanded.clear();
                const std::uint32_t entry[] = {medoid_};
                detail::beam_search(sp, q, entry, l_, *visited, locked, found, &expanded);
                // Candidates: every node the search expanded, plus the current neighbors.
                pool = expanded;
                for (const std::uint32_t v : locked(p)) pool.push_back({sp.dist(q, v), v});
                std::sort(pool.begin(), pool.end());
                pool.erase(std::unique(pool.begin(), pool.end(), [](auto& a, auto& c) { return a.id == c.id; }), pool.end());
                std::erase_if(pool, [&](const Candidate& c) { return c.id == p; });
                std::sort(pool.begin(), pool.end());
                detail::select_neighbors(sp, pool, r_, true, alpha, chosen);
                {
                    std::lock_guard lock((*locks_)[p]);
                    std::uint32_t* mine = links(p);
                    mine[0] = static_cast<std::uint32_t>(chosen.size());
                    std::copy(chosen.begin(), chosen.end(), mine + 1);
                }
                for (const std::uint32_t v : chosen) {  // reverse edges, re-pruning full lists
                    std::lock_guard lock((*locks_)[v]);
                    std::uint32_t* theirs = links(v);
                    if (std::find(theirs + 1, theirs + 1 + theirs[0], p) != theirs + 1 + theirs[0]) continue;
                    if (theirs[0] < r_) {
                        theirs[1 + theirs[0]++] = p;
                        continue;
                    }
                    pool.clear();
                    const float* vr = sp.row(v);
                    pool.push_back({sp.dist(vr, p), p});
                    for (std::uint32_t j = 1; j <= theirs[0]; ++j) pool.push_back({sp.dist(vr, theirs[j]), theirs[j]});
                    std::sort(pool.begin(), pool.end());
                    detail::select_neighbors(sp, pool, r_, true, alpha, pruned);
                    theirs[0] = static_cast<std::uint32_t>(pruned.size());
                    std::copy(pruned.begin(), pruned.end(), theirs + 1);
                }
            }
            visited_->put(std::move(visited));
        });
    }
    build_passes_seconds_ = timer.seconds();
}

void VamanaIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void VamanaIndex::build_owned(Matrix<float>&& base) {
    check_dim(base.dim(), "vamana build");
    if (base.rows() >= 0xffffffffu) throw std::invalid_argument("vamana: too many vectors");
    data_ = std::move(base);
    if (metric() == Metric::Cosine) normalize_rows(data_);
    n_ = data_.rows();
    build_graph();
}

void VamanaIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "vamana add");
    const std::size_t first = data_.rows();
    data_.append(vectors);
    if (metric() == Metric::Cosine)
        for (std::size_t i = first; i < data_.rows(); ++i) normalize(data_.row(i), dim());
    n_ = data_.rows();
    build_graph();  // static index: rebuild (incremental inserts are a Phase 6 topic)
}

SearchResult VamanaIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t ef = std::max(sp.params.get_size("ef", 64), k);
    sp.params.require_all_used("vamana search");
    check_dim(queries.dim, "vamana search");
    SearchResult result(queries.rows, k);
    result.query_distances.assign(queries.rows, 0);
    if (k == 0 || queries.rows == 0 || n_ == 0) return result;

    const detail::GraphSpace s = space();
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0};
    const std::size_t grain = std::max<std::size_t>(1, queries.rows / (resolve_threads(sp.threads) * 8));
    parallel_chunks(queries.rows, sp.threads, grain, [&](std::size_t begin, std::size_t end) {
        auto visited = visited_->get();
        std::vector<float> qn(dim());
        std::vector<Candidate> found;
        std::uint64_t local = 0;
        for (std::size_t qi = begin; qi < end; ++qi) {
            const float* q = queries.row(qi);
            if (cosine) {
                std::copy_n(q, dim(), qn.begin());
                normalize(qn.data(), dim());
                q = qn.data();
            }
            const std::uint32_t entry[] = {medoid_};
            const std::uint64_t count = detail::beam_search(s, q, entry, ef, *visited, [&](std::uint32_t u) {
                const std::uint32_t* e = links(u);
                return std::span<const std::uint32_t>(e + 1, e[0]);
            }, found);
            for (std::size_t j = 0; j < k && j < found.size(); ++j) {
                result.labels_row(qi)[j] = found[j].id;
                result.distances_row(qi)[j] = cosine ? found[j].dist / 2 - 1 : found[j].dist;
            }
            result.query_distances[qi] = static_cast<std::uint32_t>(count);
            local += count;
        }
        visited_->put(std::move(visited));
        ndis += local;
    });
    result.distance_computations = ndis.load();
    return result;
}

void VamanaIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(n_));
    out.array(data_.data(), n_ * dim());
    out.array(graph_.data(), graph_.size());
    out.pod(medoid_);
}

void VamanaIndex::load_payload(BinaryReader& in) {
    n_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    data_ = Matrix<float>(n_, dim());
    in.array(data_.data(), n_ * dim());
    graph_.resize(n_ * (r_ + 1));
    in.array(graph_.data(), graph_.size());
    medoid_ = in.pod<std::uint32_t>();
    visited_->reset(n_);
}

}  // namespace vs
