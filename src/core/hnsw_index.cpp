#include "vs/hnsw_index.hpp"

#include <atomic>
#include <cmath>
#include <random>
#include <stdexcept>

#include "graph_common.hpp"
#include "vs/parallel.hpp"
#include "vs/topk.hpp"

namespace vs {

using detail::Candidate;

HnswIndex::HnswIndex(IndexConfig config) : Index(std::move(config)) {
    const Params& p = config_.params;
    m_ = std::max<std::size_t>(2, p.get_size("M", 16));
    m0_ = 2 * m_;
    ef_construction_ = std::max<std::size_t>(1, p.get_size("ef_construction", 200));
    heuristic_ = p.get_int("heuristic", 1) != 0;
    hierarchy_ = p.get_int("hierarchy", 1) != 0;
    seed_ = static_cast<std::uint64_t>(p.get_int("seed", 100));
    p.require_all_used("hnsw build");
    locks_ = std::make_unique<detail::LockStripes>();
    visited_ = std::make_unique<detail::VisitedPool>();
}

HnswIndex::~HnswIndex() = default;

detail::GraphSpace HnswIndex::space() const { return {data_.data(), dim(), metric() != Metric::InnerProduct}; }

std::uint32_t* HnswIndex::links(std::uint32_t node, int level) {
    if (level == 0) return level0_.data() + static_cast<std::size_t>(node) * (m0_ + 1);
    return upper_[node].data() + static_cast<std::size_t>(level - 1) * (m_ + 1);
}
const std::uint32_t* HnswIndex::links(std::uint32_t node, int level) const {
    return const_cast<HnswIndex*>(this)->links(node, level);
}

std::size_t HnswIndex::memory_bytes() const {
    std::size_t upper = 0;
    for (const auto& u : upper_) upper += u.size() * sizeof(std::uint32_t);
    return data_.bytes() + level0_.size() * sizeof(std::uint32_t) + upper + levels_.size();
}

std::map<std::string, double> HnswIndex::stats() const {
    std::map<std::string, double> s;
    s["levels"] = max_level_ + 1;
    if (n_ == 0) return s;
    double degree = 0;
    for (std::uint32_t i = 0; i < n_; ++i) degree += links(i, 0)[0];
    s["mean_degree"] = degree / static_cast<double>(n_);
    s["graph_bytes_per_vector"] = static_cast<double>(memory_bytes() - data_.bytes()) / static_cast<double>(n_);
    // Fraction of nodes reachable from the entry point along bottom-layer edges.
    std::vector<char> seen(n_, 0);
    std::vector<std::uint32_t> stack{entry_};
    seen[entry_] = 1;
    std::size_t reached = 1;
    while (!stack.empty()) {
        const std::uint32_t u = stack.back();
        stack.pop_back();
        const std::uint32_t* l = links(u, 0);
        for (std::uint32_t j = 1; j <= l[0]; ++j)
            if (!seen[l[j]]) {
                seen[l[j]] = 1;
                ++reached;
                stack.push_back(l[j]);
            }
    }
    s["reachable"] = static_cast<double>(reached) / static_cast<double>(n_);
    return s;
}

void HnswIndex::assign_levels(std::size_t begin, std::size_t end) {
    // Level ~ floor(-ln(U) / ln(M)): each level holds about 1/M of the one below.
    std::mt19937_64 rng(seed_ + begin);
    std::uniform_real_distribution<double> uni(std::numeric_limits<double>::min(), 1.0);
    const double ml = 1.0 / std::log(static_cast<double>(m_));
    for (std::size_t i = begin; i < end; ++i) {
        const int level = hierarchy_ ? std::min(31, static_cast<int>(-std::log(uni(rng)) * ml)) : 0;
        levels_[i] = static_cast<std::uint8_t>(level);
        upper_[i].assign(static_cast<std::size_t>(level) * (m_ + 1), 0);
    }
}

void HnswIndex::insert(std::uint32_t node, detail::VisitedSet& visited) {
    const detail::GraphSpace sp = space();
    const int level = levels_[node];
    const float* q = sp.row(node);

    // A node that raises the top level holds the global lock for its whole insertion,
    // so no other thread starts from an entry point that is about to change.
    std::unique_lock top_lock(global_);
    const int top = max_level_;
    std::uint32_t current = entry_;
    if (level <= top) top_lock.unlock();

    // Copy a neighbor list under its lock: other threads may be rewriting it.
    std::vector<std::uint32_t> scratch;
    auto locked_neighbors = [&](int l) {
        return [&, l](std::uint32_t u) -> std::span<const std::uint32_t> {
            std::lock_guard lock((*locks_)[u]);
            const std::uint32_t* e = links(u, l);
            scratch.assign(e + 1, e + 1 + e[0]);
            return scratch;
        };
    };

    float current_dist = sp.dist(q, current);
    for (int l = top; l > level; --l) {  // greedy descent through layers above the node's own
        bool moved = true;
        while (moved) {
            moved = false;
            for (const std::uint32_t v : locked_neighbors(l)(current)) {
                const float d = sp.dist(q, v);
                if (d < current_dist) {
                    current_dist = d;
                    current = v;
                    moved = true;
                }
            }
        }
    }

    std::vector<Candidate> found, pool;
    std::vector<std::uint32_t> chosen, pruned;
    for (int l = std::min(level, top); l >= 0; --l) {
        const std::uint32_t entry[] = {current};
        detail::beam_search(sp, q, entry, ef_construction_, visited, locked_neighbors(l), found);
        std::erase_if(found, [&](const Candidate& c) { return c.id == node; });
        detail::select_neighbors(sp, found, m_, heuristic_, 1.0f, chosen);
        {
            std::lock_guard lock((*locks_)[node]);
            std::uint32_t* mine = links(node, l);
            mine[0] = static_cast<std::uint32_t>(chosen.size());
            std::copy(chosen.begin(), chosen.end(), mine + 1);
        }
        // Add the reverse edges; a full neighbor list is re-pruned with the new node included.
        const std::size_t cap = max_degree(l);
        for (const std::uint32_t v : chosen) {
            std::lock_guard lock((*locks_)[v]);
            std::uint32_t* theirs = links(v, l);
            if (theirs[0] < cap) {
                theirs[1 + theirs[0]++] = node;
                continue;
            }
            pool.clear();
            const float* vr = sp.row(v);
            pool.push_back({sp.dist(vr, node), node});
            for (std::uint32_t j = 1; j <= theirs[0]; ++j) pool.push_back({sp.dist(vr, theirs[j]), theirs[j]});
            std::sort(pool.begin(), pool.end());
            detail::select_neighbors(sp, pool, cap, heuristic_, 1.0f, pruned);
            theirs[0] = static_cast<std::uint32_t>(pruned.size());
            std::copy(pruned.begin(), pruned.end(), theirs + 1);
        }
        if (!found.empty()) current = found.front().id;
    }
    if (level > top) {  // still holding the global lock
        entry_ = node;
        max_level_ = level;
    }
}

void HnswIndex::remove(const std::vector<label_t>& labels) {
    for (const label_t l : labels) {
        if (l < 0 || static_cast<std::size_t>(l) >= n_) throw std::out_of_range("hnsw remove: unknown label");
        if (!deleted_[static_cast<std::size_t>(l)]) {
            deleted_[static_cast<std::size_t>(l)] = 1;
            ++deleted_count_;
        }
    }
}

void HnswIndex::insert_range(std::size_t begin, std::size_t end) {
    levels_.resize(end);
    deleted_.resize(end, 0);
    upper_.resize(end);
    level0_.resize(end * (m0_ + 1), 0);
    assign_levels(begin, end);
    visited_->reset(end);
    std::size_t first = begin;
    if (max_level_ < 0 && begin < end) {  // the very first node becomes the entry point
        entry_ = static_cast<std::uint32_t>(begin);
        max_level_ = levels_[begin];
        ++first;
    }
    n_ = end;
    parallel_chunks(end - first, config_.threads, 64, [&](std::size_t b, std::size_t e) {
        auto visited = visited_->get();
        for (std::size_t i = b; i < e; ++i) insert(static_cast<std::uint32_t>(first + i), *visited);
        visited_->put(std::move(visited));
    });
}

void HnswIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void HnswIndex::build_owned(Matrix<float>&& base) {
    check_dim(base.dim(), "hnsw build");
    if (base.rows() >= 0xffffffffu) throw std::invalid_argument("hnsw: too many vectors");
    data_ = std::move(base);
    if (metric() == Metric::Cosine) normalize_rows(data_);
    n_ = 0;
    levels_.clear();
    level0_.clear();
    upper_.clear();
    deleted_.clear();
    deleted_count_ = 0;
    max_level_ = -1;
    insert_range(0, data_.rows());
}

void HnswIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "hnsw add");
    const std::size_t first = data_.rows();
    data_.append(vectors);
    if (metric() == Metric::Cosine)
        for (std::size_t i = first; i < data_.rows(); ++i) normalize(data_.row(i), dim());
    insert_range(first, data_.rows());
}

SearchResult HnswIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t ef = std::max(sp.params.get_size("ef", 64), k);
    const std::string mode = sp.params.get_string("filter_mode", "in");
    const std::size_t max_visits = sp.params.get_size("max_visits", 0);
    const std::size_t patience = sp.params.get_size("patience", 0);
    sp.params.require_all_used("hnsw search");
    if (mode != "in" && mode != "post") throw std::invalid_argument("hnsw: filter_mode must be in or post");
    const bool filtered = sp.filter != nullptr || deleted_count_ > 0;
    auto accept = [&](std::uint32_t id, std::size_t q) {
        return !(deleted_count_ > 0 && deleted_[id]) && !(sp.filter && !sp.filter->matches(id, q));
    };
    check_dim(queries.dim, "hnsw search");
    SearchResult result(queries.rows, k);
    result.query_distances.assign(queries.rows, 0);
    if (k == 0 || queries.rows == 0 || n_ == 0) return result;

    const detail::GraphSpace s = space();
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0};
    const std::size_t grain = std::max<std::size_t>(1, queries.rows / (resolve_threads(sp.threads) * 8));
    parallel_chunks(queries.rows, sp.threads, grain, [&](std::size_t begin, std::size_t end) {
        auto visited = (*visited_).get();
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
            std::uint64_t count = 0;
            float entry_dist;
            const std::uint32_t entry[] = {descend(s, q, count, entry_dist)};
            auto edges = [&](std::uint32_t u) {
                const std::uint32_t* e = links(u, 0);
                return std::span<const std::uint32_t>(e + 1, e[0]);
            };
            if (!filtered && patience > 0) {
                detail::ResumableBeamSearch search(s, q, *visited, k);
                search.seed(entry);
                search.run(ef, edges, patience);
                count += search.distances();
                found = search.best(ef);
            } else if (!filtered) {
                count += detail::beam_search(s, q, entry, ef, *visited, edges, found);
            } else if (mode == "post") {  // ordinary search, then drop what does not match
                count += detail::beam_search(s, q, entry, ef, *visited, edges, found);
                std::erase_if(found, [&](const Candidate& c) { return !accept(c.id, qi); });
            } else {  // traverse everything, return only matching (deleted nodes still route)
                count += detail::filtered_beam_search(s, q, entry, ef, *visited, edges,
                                                      [&](std::uint32_t id) { return accept(id, qi); }, found,
                                                      max_visits ? max_visits : SIZE_MAX);
            }
            float* dist = result.distances_row(qi);
            label_t* lab = result.labels_row(qi);
            for (std::size_t j = 0; j < k && j < found.size(); ++j) {
                lab[j] = found[j].id;
                dist[j] = cosine ? found[j].dist / 2 - 1 : found[j].dist;  // report -cos for cosine
            }
            result.query_distances[qi] = static_cast<std::uint32_t>(count);
            local += count;
        }
        (*visited_).put(std::move(visited));
        ndis += local;
    });
    result.distance_computations = ndis.load();
    return result;
}

std::uint32_t HnswIndex::descend(const detail::GraphSpace& s, const float* q, std::uint64_t& count, float& entry_dist) const {
    std::uint32_t current = entry_;
    float current_dist = s.dist(q, current);
    ++count;
    for (int l = max_level_; l > 0; --l) {
        bool moved = true;
        while (moved) {
            moved = false;
            const std::uint32_t* e = links(current, l);
            for (std::uint32_t j = 1; j <= e[0]; ++j) {
                const float d = s.dist(q, e[j]);
                ++count;
                if (d < current_dist) {
                    current_dist = d;
                    current = e[j];
                    moved = true;
                }
            }
        }
    }
    entry_dist = current_dist;
    return current;
}

namespace {

/// Features of a query from the first stage of its search (L2 graph space: squared distances).
QueryFeatures describe(const detail::ResumableBeamSearch& search, std::size_t k, float entry_dist,
                       std::vector<std::uint32_t>& previous_topk) {
    constexpr double kTiny = 1e-12;
    QueryFeatures f;
    const auto beam = search.beam();  // unordered; front() is the farthest
    if (beam.empty()) return f;
    const auto top = search.best(k);  // ascending
    auto radius = [&](float d) { return std::sqrt(std::max<double>(d, 0.0)) + kTiny; };
    const std::size_t kk = top.size();
    const double r1 = radius(top.front().dist), rk = radius(top.back().dist), rlast = radius(beam.front().dist);
    f.v[0] = std::log(r1);
    f.v[1] = std::log(rk / r1);
    f.v[2] = std::log(rlast / rk);
    // Maximum-likelihood LID (Levina & Bickel) over the beam's distances.
    double acc = 0;
    for (const auto& c : beam) acc += std::log(radius(c.dist) / rlast);
    const double mean = acc / static_cast<double>(std::max<std::size_t>(1, beam.size() - 1));
    f.v[3] = mean < -kTiny ? std::min(-1.0 / mean, 1000.0) : 1000.0;
    f.v[4] = std::log(static_cast<double>(search.distances()) + 1);
    f.v[5] = search.late_improvements();
    f.v[6] = std::log(radius(entry_dist) / r1);
    f.v[7] = std::log2(static_cast<double>(search.beam_width()));
    std::vector<std::uint32_t> topk;
    for (std::size_t i = 0; i < kk; ++i) topk.push_back(top[i].id);
    std::size_t kept = 0;
    for (const auto id : topk) kept += std::find(previous_topk.begin(), previous_topk.end(), id) != previous_topk.end();
    f.v[8] = previous_topk.empty() ? 1.0 : 1.0 - static_cast<double>(kept) / static_cast<double>(kk);
    previous_topk = std::move(topk);
    return f;
}

}  // namespace

AdaptiveResult HnswIndex::search_adaptive(MatrixView<float> queries, std::size_t k, const AdaptiveOptions& o,
                                          std::size_t threads) const {
    check_dim(queries.dim, "hnsw adaptive search");
    if (metric() == Metric::InnerProduct) throw std::invalid_argument("hnsw adaptive search: needs an l2 or cosine index");
    if (deleted_count_ > 0) throw std::invalid_argument("hnsw adaptive search: not supported with deletions");
    const std::size_t nq = queries.rows;
    AdaptiveResult out;
    out.result = SearchResult(nq, k);
    out.result.query_distances.assign(nq, 0);
    out.features.resize(nq);
    out.chosen_ef.assign(nq, 0);
    if (!o.trace.empty()) {
        out.trace_labels.resize(nq);
        out.trace_cost.resize(nq);
        out.trace_features.resize(nq);
    }
    if (k == 0 || nq == 0 || n_ == 0) return out;
    const detail::GraphSpace s = space();
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0};
    parallel_chunks(nq, threads, 1, [&](std::size_t begin, std::size_t end) {
        auto visited = (*visited_).get();
        std::vector<float> qn(dim());
        std::uint64_t local = 0;
        for (std::size_t qi = begin; qi < end; ++qi) {
            const float* q = queries.row(qi);
            if (cosine) {
                std::copy_n(q, dim(), qn.begin());
                normalize(qn.data(), dim());
                q = qn.data();
            }
            std::uint64_t upper = 0;
            float entry_dist;
            const std::uint32_t entry[] = {descend(s, q, upper, entry_dist)};
            auto edges = [&](std::uint32_t u) {
                const std::uint32_t* e = links(u, 0);
                return std::span<const std::uint32_t>(e + 1, e[0]);
            };
            detail::ResumableBeamSearch search(s, q, *visited, k);
            search.seed(entry);
            search.run(o.ef0, edges, o.patience);
            std::vector<std::uint32_t> previous;
            out.features[qi] = describe(search, k, entry_dist, previous);
            std::size_t ef = o.ef0;
            const std::size_t ef_max = std::max(o.ef0, o.ef_max);
            if (o.choose_ef && o.steps.empty()) {  // one-shot
                ef = std::clamp(o.choose_ef(out.features[qi]), o.ef0, ef_max);
                if (ef > o.ef0) search.run(ef, edges, o.patience);
            } else if (o.choose_ef) {  // progressive: re-decide at every checkpoint
                QueryFeatures feat = out.features[qi];
                for (const std::size_t step : o.steps) {
                    if (step <= ef) continue;
                    if (step > ef_max || o.choose_ef(feat) <= ef) break;
                    ef = step;
                    search.run(ef, edges, o.patience);
                    feat = describe(search, k, entry_dist, previous);
                }
            }
            for (const std::size_t step : o.trace) {  // training: keep widening, record each step
                if (step > ef) {
                    ef = step;
                    search.run(ef, edges, o.patience);
                }
                out.trace_features[qi].push_back(describe(search, k, entry_dist, previous));
                std::vector<label_t> labels;
                for (const auto& c : search.best(k)) labels.push_back(c.id);
                out.trace_labels[qi].push_back(std::move(labels));
                out.trace_cost[qi].push_back(upper + search.distances());
            }
            out.chosen_ef[qi] = ef;
            const auto found = search.best(k);
            float* dist = out.result.distances_row(qi);
            label_t* lab = out.result.labels_row(qi);
            for (std::size_t j = 0; j < found.size(); ++j) {
                lab[j] = found[j].id;
                dist[j] = cosine ? found[j].dist / 2 - 1 : found[j].dist;
            }
            const std::uint64_t count = upper + search.distances();
            out.result.query_distances[qi] = static_cast<std::uint32_t>(count);
            local += count;
        }
        (*visited_).put(std::move(visited));
        ndis += local;
    });
    out.result.distance_computations = ndis.load();
    return out;
}

void HnswIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(n_));
    out.array(data_.data(), n_ * dim());
    out.array(levels_.data(), n_);
    out.array(level0_.data(), level0_.size());
    for (std::size_t i = 0; i < n_; ++i) out.array(upper_[i].data(), upper_[i].size());
    out.pod(entry_);
    out.pod(static_cast<std::int32_t>(max_level_));
}

void HnswIndex::load_payload(BinaryReader& in) {
    n_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    data_ = Matrix<float>(n_, dim());
    in.array(data_.data(), n_ * dim());
    levels_.resize(n_);
    in.array(levels_.data(), n_);
    level0_.resize(n_ * (m0_ + 1));
    in.array(level0_.data(), level0_.size());
    upper_.resize(n_);
    for (std::size_t i = 0; i < n_; ++i) {
        upper_[i].resize(static_cast<std::size_t>(levels_[i]) * (m_ + 1));
        in.array(upper_[i].data(), upper_[i].size());
    }
    entry_ = in.pod<std::uint32_t>();
    max_level_ = in.pod<std::int32_t>();
    deleted_.assign(n_, 0);
    deleted_count_ = 0;
    visited_->reset(n_);
}

}  // namespace vs
