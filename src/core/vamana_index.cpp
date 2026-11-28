#include "vs/vamana_index.hpp"

#include <atomic>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "graph_common.hpp"
#include "vs/flat_index.hpp"
#include "vs/kmeans.hpp"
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
    repair_ = p.get_int("repair", 1) != 0;
    entries_param_ = std::max<std::size_t>(1, p.get_size("entries", 1));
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
    s["repair_edges"] = static_cast<double>(repaired_);
    s["entries"] = static_cast<double>(entries_.size());
    s["deleted"] = static_cast<double>(deleted_count_);
    s["consolidated"] = static_cast<double>(consolidated_);
    // Fraction of live nodes reachable from the medoid.
    std::vector<char> seen(n_, 0);
    std::vector<std::uint32_t> stack{medoid_};
    seen[medoid_] = 1;
    std::size_t reached = deleted_count_ > 0 && deleted_[medoid_] ? 0 : 1;
    while (!stack.empty()) {
        const std::uint32_t u = stack.back();
        stack.pop_back();
        const std::uint32_t* e = links(u);
        for (std::uint32_t j = 1; j <= e[0]; ++j)
            if (!seen[e[j]]) {
                seen[e[j]] = 1;
                if (!(deleted_count_ > 0 && deleted_[e[j]])) ++reached;
                stack.push_back(e[j]);
            }
    }
    s["reachable"] = static_cast<double>(reached) / static_cast<double>(n_ - deleted_count_);
    return s;
}

struct VamanaIndex::UpdateScratch {
    std::vector<std::uint32_t> edges, chosen, pruned;
    std::vector<detail::Candidate> found, expanded, pool;
};

void VamanaIndex::build_graph() {
    const std::size_t n = n_;
    graph_.assign(n * (r_ + 1), 0);
    deleted_.assign(n, 0);
    deleted_count_ = 0;
    consolidated_ = 0;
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
        // Extra entry points: the nodes nearest to k-means centroids, so a search can start in
        // the right region even when clusters are far apart.
        entries_.assign(1, medoid_);
        if (entries_param_ > 1 && n > entries_param_) {
            KMeansOptions o;
            o.k = entries_param_ - 1;
            o.iterations = 10;
            o.threads = config_.threads;
            o.seed = seed_;
            const auto km = kmeans(data_, o);
            const auto near = flat.search(km.centroids, 1, {config_.threads, {}});
            for (std::size_t c = 0; c < near.nq; ++c) {
                const auto node = static_cast<std::uint32_t>(near.labels[c]);
                if (std::find(entries_.begin(), entries_.end(), node) == entries_.end()) entries_.push_back(node);
            }
        }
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
            UpdateScratch scratch;
            for (std::size_t idx = b; idx < e; ++idx) update_node(order[idx], alpha, *visited, scratch);
            visited_->put(std::move(visited));
        });
    }
    build_passes_seconds_ = timer.seconds();
    if (repair_) repaired_ = repair_connectivity();
}

/// Pruning can cut every edge between well-separated clusters (all long edges lose to a slightly
/// closer kept neighbor), leaving islands the search can never reach from the medoid. Link each
/// unreachable part from its nearest reachable node, so every node is reachable again.
std::size_t VamanaIndex::repair_connectivity() {
    const detail::GraphSpace sp = space();
    std::size_t added = 0;
    // Replacing an edge can cut off whatever was reachable only through it, so prefer nodes with
    // a free slot, and repeat until every node is reachable (a few rounds at most).
    for (int round = 0; round < 8; ++round) {
        std::vector<char> reached(n_, 0);
        auto flood = [&](std::uint32_t start) {
            std::vector<std::uint32_t> stack{start};
            reached[start] = 1;
            while (!stack.empty()) {
                const std::uint32_t u = stack.back();
                stack.pop_back();
                const std::uint32_t* e = links(u);
                for (std::uint32_t j = 1; j <= e[0]; ++j)
                    if (!reached[e[j]]) {
                        reached[e[j]] = 1;
                        stack.push_back(e[j]);
                    }
            }
        };
        flood(medoid_);
        bool changed = false;
        for (std::uint32_t u = 0; u < n_; ++u) {
            if (reached[u] || (deleted_count_ > 0 && deleted_[u])) continue;
            // Nearest reachable node with a free slot (else the nearest reachable node at all).
            std::uint32_t best_free = n_, best_any = medoid_;
            float free_d = std::numeric_limits<float>::infinity(), any_d = free_d;
            for (std::uint32_t v = 0; v < n_; ++v) {
                if (!reached[v] || (deleted_count_ > 0 && deleted_[v])) continue;
                const float d = sp.dist(u, v);
                if (d < any_d) {
                    any_d = d;
                    best_any = v;
                }
                if (links(v)[0] < r_ && d < free_d) {
                    free_d = d;
                    best_free = v;
                }
            }
            std::uint32_t* e = links(best_free < n_ ? best_free : best_any);
            if (e[0] < r_) {
                e[1 + e[0]++] = u;
            } else {  // last resort: replace the farthest neighbor (may need another round)
                const std::uint32_t owner = best_any;
                std::uint32_t worst = 1;
                float worst_d = -1;
                for (std::uint32_t j = 1; j <= e[0]; ++j) {
                    const float d = sp.dist(owner, e[j]);
                    if (d > worst_d) {
                        worst_d = d;
                        worst = j;
                    }
                }
                e[worst] = u;
            }
            ++added;
            changed = true;
            flood(u);
        }
        if (!changed) break;
    }
    return added;
}

/// Search for p from the entry points, keep a pruned set of what the search expanded (plus p's
/// current neighbors) as p's edges, then add the reverse edges, re-pruning full lists. Deleted
/// nodes may be traversed but are never chosen as neighbors.
void VamanaIndex::update_node(std::uint32_t p, float alpha, detail::VisitedSet& visited, UpdateScratch& s) {
    const detail::GraphSpace sp = space();
    auto locked = [&](std::uint32_t u) -> std::span<const std::uint32_t> {
        std::lock_guard lock((*locks_)[u]);
        const std::uint32_t* l = links(u);
        s.edges.assign(l + 1, l + 1 + l[0]);
        return s.edges;
    };
    auto live = [&](std::uint32_t v) { return deleted_count_ == 0 || !deleted_[v]; };
    const float* q = sp.row(p);
    s.expanded.clear();
    detail::beam_search(sp, q, entries_, l_, visited, locked, s.found, &s.expanded);
    s.pool = s.expanded;
    for (const std::uint32_t v : locked(p)) s.pool.push_back({sp.dist(q, v), v});
    std::sort(s.pool.begin(), s.pool.end());
    s.pool.erase(std::unique(s.pool.begin(), s.pool.end(), [](auto& a, auto& c) { return a.id == c.id; }), s.pool.end());
    std::erase_if(s.pool, [&](const Candidate& c) { return c.id == p || !live(c.id); });
    std::sort(s.pool.begin(), s.pool.end());
    detail::select_neighbors(sp, s.pool, r_, true, alpha, s.chosen);
    {
        std::lock_guard lock((*locks_)[p]);
        std::uint32_t* mine = links(p);
        mine[0] = static_cast<std::uint32_t>(s.chosen.size());
        std::copy(s.chosen.begin(), s.chosen.end(), mine + 1);
    }
    for (const std::uint32_t v : s.chosen) {  // reverse edges, re-pruning full lists
        std::lock_guard lock((*locks_)[v]);
        std::uint32_t* theirs = links(v);
        if (std::find(theirs + 1, theirs + 1 + theirs[0], p) != theirs + 1 + theirs[0]) continue;
        if (theirs[0] < r_) {
            theirs[1 + theirs[0]++] = p;
            continue;
        }
        s.pool.clear();
        const float* vr = sp.row(v);
        s.pool.push_back({sp.dist(vr, p), p});
        for (std::uint32_t j = 1; j <= theirs[0]; ++j)
            if (live(theirs[j])) s.pool.push_back({sp.dist(vr, theirs[j]), theirs[j]});
        std::sort(s.pool.begin(), s.pool.end());
        detail::select_neighbors(sp, s.pool, r_, true, alpha, s.pruned);
        theirs[0] = static_cast<std::uint32_t>(s.pruned.size());
        std::copy(s.pruned.begin(), s.pruned.end(), theirs + 1);
    }
}

void VamanaIndex::remove(const std::vector<label_t>& labels) {
    for (const label_t l : labels) {
        if (l < 0 || static_cast<std::size_t>(l) >= n_) throw std::out_of_range("vamana remove: unknown label");
        if (!deleted_[static_cast<std::size_t>(l)]) {
            deleted_[static_cast<std::size_t>(l)] = 1;
            ++deleted_count_;
        }
    }
}

/// FreshDiskANN-style delete consolidation: every live node that points to deleted nodes gets a
/// new edge list, pruned from its live neighbors plus the live neighbors of its deleted ones.
/// Deleted nodes then lose their edges, and deleted entry points are replaced.
void VamanaIndex::consolidate() {
    if (deleted_count_ == 0) return;
    const detail::GraphSpace sp = space();
    std::vector<std::uint32_t> new_lists(n_ * (r_ + 1), 0);
    std::vector<char> changed(n_, 0);
    parallel_chunks(n_, config_.threads, 256, [&](std::size_t b, std::size_t e) {
        std::vector<Candidate> pool;
        std::vector<std::uint32_t> chosen;
        for (std::size_t p = b; p < e; ++p) {
            if (deleted_[p]) continue;
            const std::uint32_t* mine = links(static_cast<std::uint32_t>(p));
            bool touches = false;
            for (std::uint32_t j = 1; j <= mine[0] && !touches; ++j) touches = deleted_[mine[j]] != 0;
            if (!touches) continue;
            pool.clear();
            const float* pr = sp.row(static_cast<std::uint32_t>(p));
            auto offer = [&](std::uint32_t v) {
                if (v != p && !deleted_[v]) pool.push_back({sp.dist(pr, v), v});
            };
            for (std::uint32_t j = 1; j <= mine[0]; ++j) {
                if (!deleted_[mine[j]]) {
                    offer(mine[j]);
                    continue;
                }
                const std::uint32_t* theirs = links(mine[j]);
                for (std::uint32_t t = 1; t <= theirs[0]; ++t) offer(theirs[t]);
            }
            std::sort(pool.begin(), pool.end());
            pool.erase(std::unique(pool.begin(), pool.end(), [](auto& a, auto& c) { return a.id == c.id; }), pool.end());
            detail::select_neighbors(sp, pool, r_, true, alpha_, chosen);
            std::uint32_t* out = new_lists.data() + p * (r_ + 1);
            out[0] = static_cast<std::uint32_t>(chosen.size());
            std::copy(chosen.begin(), chosen.end(), out + 1);
            changed[p] = 1;
        }
    });
    for (std::size_t p = 0; p < n_; ++p)
        if (changed[p]) std::copy_n(new_lists.data() + p * (r_ + 1), r_ + 1, links(static_cast<std::uint32_t>(p)));
    for (std::size_t p = 0; p < n_; ++p)
        if (deleted_[p]) links(static_cast<std::uint32_t>(p))[0] = 0;
    // Replace deleted entry points (the medoid first) with their nearest live node.
    auto nearest_live = [&](std::uint32_t old) {
        std::uint32_t best = old;
        float best_d = std::numeric_limits<float>::infinity();
        for (std::uint32_t v = 0; v < n_; ++v)
            if (!deleted_[v]) {
                const float d = sp.dist(old, v);
                if (d < best_d) {
                    best_d = d;
                    best = v;
                }
            }
        return best;
    };
    for (auto& e : entries_)
        if (deleted_[e]) e = nearest_live(e);
    if (deleted_[medoid_]) medoid_ = entries_.front();
    entries_.erase(std::unique(entries_.begin(), entries_.end()), entries_.end());
    consolidated_ += deleted_count_;
    if (repair_) repaired_ += repair_connectivity();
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
    if (n_ == 0) return build(vectors);
    // Incremental insert (FreshVamana): each new node searches the existing graph and links in.
    const std::size_t first = n_, count = vectors.rows;
    data_.append(vectors);
    if (metric() == Metric::Cosine)
        for (std::size_t i = first; i < data_.rows(); ++i) normalize(data_.row(i), dim());
    n_ = data_.rows();
    graph_.resize(n_ * (r_ + 1), 0);
    deleted_.resize(n_, 0);
    visited_->reset(n_);
    parallel_chunks(count, config_.threads, 16, [&](std::size_t b, std::size_t e) {
        auto visited = visited_->get();
        UpdateScratch scratch;
        for (std::size_t i = b; i < e; ++i) update_node(static_cast<std::uint32_t>(first + i), alpha_, *visited, scratch);
        visited_->put(std::move(visited));
    });
}

SearchResult VamanaIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t ef = std::max(sp.params.get_size("ef", 64), k);
    const std::string mode = sp.params.get_string("filter_mode", "in");
    const std::size_t max_visits = sp.params.get_size("max_visits", 0);
    sp.params.require_all_used("vamana search");
    if (mode != "in" && mode != "post") throw std::invalid_argument("vamana: filter_mode must be in or post");
    const bool filtered = sp.filter != nullptr || deleted_count_ > 0;
    auto accept = [&](std::uint32_t id, std::size_t q) {
        return !(deleted_count_ > 0 && deleted_[id]) && !(sp.filter && !sp.filter->matches(id, q));
    };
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
            auto edges = [&](std::uint32_t u) {
                const std::uint32_t* e = links(u);
                return std::span<const std::uint32_t>(e + 1, e[0]);
            };
            std::uint64_t count;
            if (!filtered) {
                count = detail::beam_search(s, q, entries_, ef, *visited, edges, found);
            } else if (mode == "post") {
                count = detail::beam_search(s, q, entries_, ef, *visited, edges, found);
                std::erase_if(found, [&](const Candidate& c) { return !accept(c.id, qi); });
            } else {
                count = detail::filtered_beam_search(s, q, entries_, ef, *visited, edges,
                                                     [&](std::uint32_t id) { return accept(id, qi); }, found,
                                                     max_visits ? max_visits : SIZE_MAX);
            }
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
    out.array(deleted_.data(), deleted_.size());
    out.pod(medoid_);
    out.pod(static_cast<std::uint64_t>(entries_.size()));
    out.array(entries_.data(), entries_.size());
}

void VamanaIndex::load_payload(BinaryReader& in) {
    n_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    data_ = Matrix<float>(n_, dim());
    in.array(data_.data(), n_ * dim());
    graph_.resize(n_ * (r_ + 1));
    in.array(graph_.data(), graph_.size());
    deleted_.resize(n_);
    in.array(deleted_.data(), n_);
    deleted_count_ = static_cast<std::size_t>(std::count(deleted_.begin(), deleted_.end(), 1));
    medoid_ = in.pod<std::uint32_t>();
    entries_.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(entries_.data(), entries_.size());
    visited_->reset(n_);
}

}  // namespace vs
