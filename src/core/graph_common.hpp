#pragma once
// Internal building blocks shared by the graph indexes (HNSW, Vamana).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <vector>

#include "vs/common.hpp"
#include "vs/kernels.hpp"

namespace vs::detail {

/// Vectors plus the graph's distance. Cosine data is normalized and searched with L2.
struct GraphSpace {
    const float* data = nullptr;
    std::size_t d = 0;
    bool l2 = true;

    const float* row(std::uint32_t i) const { return data + static_cast<std::size_t>(i) * d; }
    float dist(const float* q, std::uint32_t i) const {
        return l2 ? kernels::distance<kBestKernel, true>(q, row(i), d) : kernels::distance<kBestKernel, false>(q, row(i), d);
    }
    float dist(std::uint32_t a, std::uint32_t b) const { return dist(row(a), b); }
    void prefetch(std::uint32_t i) const {
        const char* p = reinterpret_cast<const char*>(row(i));
        const std::size_t bytes = d * sizeof(float);
        for (std::size_t off = 0; off < bytes && off < 512; off += 128) __builtin_prefetch(p + off);
    }
};

/// "Have I seen this node during this search?" in O(1) without clearing: a node is
/// visited when its mark equals the current generation.
class VisitedSet {
public:
    explicit VisitedSet(std::size_t n) : marks_(n, 0) {}
    void next() {
        if (++generation_ == 0) {
            std::fill(marks_.begin(), marks_.end(), 0);
            generation_ = 1;
        }
    }
    bool test_and_set(std::uint32_t i) {
        if (marks_[i] == generation_) return true;
        marks_[i] = generation_;
        return false;
    }
    std::size_t size() const { return marks_.size(); }

private:
    std::vector<std::uint32_t> marks_;
    std::uint32_t generation_ = 0;
};

/// Reuses n-sized visited sets across threads and calls (allocating one per query is costly).
class VisitedPool {
public:
    explicit VisitedPool(std::size_t n = 0) : n_(n) {}
    void reset(std::size_t n) {
        std::lock_guard lock(mutex_);
        n_ = n;
        free_.clear();
    }
    std::unique_ptr<VisitedSet> get() {
        std::lock_guard lock(mutex_);
        while (!free_.empty()) {
            auto v = std::move(free_.back());
            free_.pop_back();
            if (v->size() == n_) return v;
        }
        return std::make_unique<VisitedSet>(n_);
    }
    void put(std::unique_ptr<VisitedSet> v) {
        std::lock_guard lock(mutex_);
        free_.push_back(std::move(v));
    }

private:
    std::size_t n_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<VisitedSet>> free_;
};

/// Striped locks guarding neighbor lists while the graph is built in parallel.
class LockStripes {
public:
    std::mutex& operator[](std::uint32_t node) { return locks_[node & (kStripes - 1)]; }

private:
    static constexpr std::size_t kStripes = 1 << 16;
    std::unique_ptr<std::mutex[]> locks_ = std::make_unique<std::mutex[]>(kStripes);
};

struct Candidate {
    float dist;
    std::uint32_t id;
    bool operator<(const Candidate& o) const { return dist < o.dist || (dist == o.dist && id < o.id); }
    bool operator>(const Candidate& o) const { return o < *this; }
};

/// Best-first beam search over one graph layer.
///   neighbors(id) -> std::span<const uint32_t> of the node's out-edges
///   result: up to `ef` nearest nodes found, ascending
///   expanded (optional): every node whose edges were followed, with its distance
/// Returns the number of distance computations.
template <typename Neighbors>
std::uint64_t beam_search(const GraphSpace& space, const float* q, std::span<const std::uint32_t> entries, std::size_t ef,
                          VisitedSet& visited, Neighbors&& neighbors, std::vector<Candidate>& result,
                          std::vector<Candidate>* expanded = nullptr) {
    visited.next();
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> frontier;  // nearest first
    std::vector<Candidate> best;  // max-heap of the ef best so far
    best.reserve(ef + 1);
    std::uint64_t ndis = 0;
    auto offer = [&](float d, std::uint32_t id) {
        if (best.size() < ef || d < best.front().dist) {
            frontier.push({d, id});
            best.push_back({d, id});
            std::push_heap(best.begin(), best.end());
            if (best.size() > ef) {
                std::pop_heap(best.begin(), best.end());
                best.pop_back();
            }
        }
    };
    for (const std::uint32_t e : entries) {
        if (visited.test_and_set(e)) continue;
        ++ndis;
        offer(space.dist(q, e), e);
    }
    while (!frontier.empty()) {
        const Candidate c = frontier.top();
        if (best.size() >= ef && c.dist > best.front().dist) break;
        frontier.pop();
        if (expanded) expanded->push_back(c);
        const std::span<const std::uint32_t> edges = neighbors(c.id);
        // Issue the memory loads for all unvisited neighbors before computing any distance.
        for (const std::uint32_t v : edges) space.prefetch(v);
        for (const std::uint32_t v : edges) {
            if (visited.test_and_set(v)) continue;
            ++ndis;
            offer(space.dist(q, v), v);
        }
    }
    std::sort_heap(best.begin(), best.end());
    result = std::move(best);
    return ndis;
}

/// Best-first search whose beam can be widened after it stops. Every evaluated node is kept, so
/// widening from ef to ef' resumes the search instead of restarting it: nodes that fell outside
/// the old beam re-enter the new one without being recomputed. Optionally stops early when the
/// top k has not improved for `patience` consecutive expansions.
class ResumableBeamSearch {
public:
    ResumableBeamSearch(const GraphSpace& space, const float* q, VisitedSet& visited, std::size_t k)
        : space_(space), q_(q), visited_(visited), k_(std::max<std::size_t>(1, k)) {
        visited_.next();
    }

    void seed(std::span<const std::uint32_t> entries) {
        for (const std::uint32_t e : entries) {
            if (visited_.test_and_set(e)) continue;
            ++ndis_;
            evaluate(space_.dist(q_, e), e);
        }
    }

    /// Search with beam width `ef` (never narrower than before) until the beam converges, or
    /// until `patience` expansions in a row leave the top k unchanged (0 = no early stop).
    template <typename Neighbors>
    void run(std::size_t ef, Neighbors&& neighbors, std::size_t patience = 0) {
        widen(std::max(ef, k_));
        std::size_t quiet = 0;
        while (!frontier_.empty()) {
            const Candidate c = frontier_.front();
            if (beam_.size() >= ef_ && c.dist > beam_.front().dist) break;
            std::pop_heap(frontier_.begin(), frontier_.end(), std::greater<>());
            frontier_.pop_back();
            ++expansions_;
            const std::size_t before = improvements_;
            const std::span<const std::uint32_t> edges = neighbors(c.id);
            for (const std::uint32_t v : edges) space_.prefetch(v);
            for (const std::uint32_t v : edges) {
                if (visited_.test_and_set(v)) continue;
                ++ndis_;
                evaluate(space_.dist(q_, v), v);
            }
            quiet = improvements_ == before ? quiet + 1 : 0;
            if (patience > 0 && quiet >= patience) break;
        }
    }

    /// The n nearest nodes evaluated so far, ascending.
    std::vector<Candidate> best(std::size_t n) const {
        std::vector<Candidate> out(std::min(n, beam_.size()));
        std::partial_sort_copy(beam_.begin(), beam_.end(), out.begin(), out.end());
        return out;
    }
    /// The current beam, unordered except that front() is its farthest node.
    std::span<const Candidate> beam() const { return beam_; }
    std::uint64_t distances() const { return ndis_; }
    std::size_t expansions() const { return expansions_; }
    std::size_t beam_width() const { return ef_; }
    /// Share of the top-k improvements so far that happened in the second half of the expansions:
    /// high when the search is still finding better neighbors.
    double late_improvements() const {
        if (improved_at_.empty()) return 0;
        const std::size_t half = expansions_ / 2;
        const auto late = std::count_if(improved_at_.begin(), improved_at_.end(), [&](std::uint32_t t) { return t > half; });
        return static_cast<double>(late) / static_cast<double>(improved_at_.size());
    }

private:
    void evaluate(float d, std::uint32_t id) {
        // Track the top k for the patience rule.
        if (topk_.size() < k_ || d < topk_.front()) {
            topk_.push_back(d);
            std::push_heap(topk_.begin(), topk_.end());
            if (topk_.size() > k_) {
                std::pop_heap(topk_.begin(), topk_.end());
                topk_.pop_back();
            }
            ++improvements_;
            improved_at_.push_back(static_cast<std::uint32_t>(expansions_));
        }
        if (ef_ == 0 || beam_.size() < ef_ || d < beam_.front().dist) {
            push_frontier({d, id});
            beam_.push_back({d, id});
            std::push_heap(beam_.begin(), beam_.end());
            if (ef_ > 0 && beam_.size() > ef_) {
                outside_.push_back({beam_.front(), true});  // evicted, but already queued
                std::pop_heap(beam_.begin(), beam_.end());
                beam_.pop_back();
            }
        } else {
            outside_.push_back({{d, id}, false});  // evaluated, never queued
        }
    }

    void widen(std::size_t ef) {
        if (ef <= ef_) return;
        ef_ = ef;
        while (beam_.size() > ef_) {  // seeding may have filled the beam past a first, narrow ef
            outside_.push_back({beam_.front(), true});
            std::pop_heap(beam_.begin(), beam_.end());
            beam_.pop_back();
        }
        // Pull the best nodes from outside the old beam back in (a linear-time selection, not a
        // sort); queue those that were never queued.
        const std::size_t take = std::min(ef_ - beam_.size(), outside_.size());
        if (take == 0) return;
        auto by_dist = [](const Outside& a, const Outside& b) { return a.c < b.c; };
        if (take < outside_.size())
            std::nth_element(outside_.begin(), outside_.begin() + static_cast<std::ptrdiff_t>(take), outside_.end(), by_dist);
        for (std::size_t i = 0; i < take; ++i) {
            beam_.push_back(outside_[i].c);
            std::push_heap(beam_.begin(), beam_.end());
            if (!outside_[i].queued) push_frontier(outside_[i].c);
        }
        outside_.erase(outside_.begin(), outside_.begin() + static_cast<std::ptrdiff_t>(take));
    }

    void push_frontier(const Candidate& c) {
        frontier_.push_back(c);
        std::push_heap(frontier_.begin(), frontier_.end(), std::greater<>());
    }

    struct Outside {
        Candidate c;
        bool queued;
    };
    const GraphSpace& space_;
    const float* q_;
    VisitedSet& visited_;
    std::size_t k_, ef_ = 0;
    std::vector<Candidate> frontier_;  // min-heap: next node to expand
    std::vector<Candidate> beam_;      // max-heap: the ef best evaluated nodes
    std::vector<Outside> outside_;     // evaluated nodes outside the beam
    std::vector<float> topk_;          // max-heap of the k best distances
    std::vector<std::uint32_t> improved_at_;  // expansion count at each top-k improvement
    std::uint64_t ndis_ = 0;
    std::size_t expansions_ = 0, improvements_ = 0;
};

/// Beam search that explores through every node but only returns nodes accepted by
/// `accept(id)` (filtered search, deleted nodes). The frontier holds all nodes; the result set
/// holds only accepted ones, and the search stops once the best unexplored node is farther than
/// the ef-th accepted result. With a very selective predicate the result set fills slowly and
/// the search visits a large part of the graph, which is the known cost of in-filter search.
template <typename Neighbors, typename Accept>
std::uint64_t filtered_beam_search(const GraphSpace& space, const float* q, std::span<const std::uint32_t> entries,
                                   std::size_t ef, VisitedSet& visited, Neighbors&& neighbors, Accept&& accept,
                                   std::vector<Candidate>& result, std::size_t max_visits = SIZE_MAX) {
    visited.next();
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> frontier;
    std::vector<Candidate> best;  // max-heap of accepted results
    best.reserve(ef + 1);
    std::uint64_t ndis = 0;
    // Bound the frontier too, or a selective filter lets it grow without limit.
    std::vector<Candidate> window;  // max-heap of the best ef explored-or-pending nodes overall
    auto consider = [&](float d, std::uint32_t id) {
        if (window.size() >= ef && d >= window.front().dist && best.size() >= ef && d >= best.front().dist) return;
        frontier.push({d, id});
        window.push_back({d, id});
        std::push_heap(window.begin(), window.end());
        if (window.size() > ef) {
            std::pop_heap(window.begin(), window.end());
            window.pop_back();
        }
        if (accept(id) && (best.size() < ef || d < best.front().dist)) {
            best.push_back({d, id});
            std::push_heap(best.begin(), best.end());
            if (best.size() > ef) {
                std::pop_heap(best.begin(), best.end());
                best.pop_back();
            }
        }
    };
    for (const std::uint32_t e : entries) {
        if (visited.test_and_set(e)) continue;
        ++ndis;
        consider(space.dist(q, e), e);
    }
    while (!frontier.empty() && ndis < max_visits) {
        const Candidate c = frontier.top();
        frontier.pop();
        // Stop when nothing pending can improve either the accepted results or the navigation window.
        if (best.size() >= ef && c.dist > best.front().dist && window.size() >= ef && c.dist > window.front().dist) break;
        const std::span<const std::uint32_t> edges = neighbors(c.id);
        for (const std::uint32_t v : edges) space.prefetch(v);
        for (const std::uint32_t v : edges) {
            if (visited.test_and_set(v)) continue;
            ++ndis;
            consider(space.dist(q, v), v);
        }
    }
    std::sort_heap(best.begin(), best.end());
    result = std::move(best);
    return ndis;
}

/// Neighbor selection. `candidates` must be sorted ascending by distance to the node.
///   heuristic=false: keep the closest `max_degree` (plain k-NN edges).
///   heuristic=true : drop a candidate if some neighbor kept so far is strictly closer to it
///                    than the node is, scaled by alpha (HNSW: alpha=1; Vamana RobustPrune:
///                    alpha>1 keeps some longer edges for faster navigation).
///                    The comparison must be strict: with exact duplicates, a kept twin of the
///                    node is exactly as far from every candidate as the node itself, and a
///                    non-strict test would prune all of them, leaving the twins as an island.
inline void select_neighbors(const GraphSpace& space, std::span<const Candidate> candidates, std::size_t max_degree,
                             bool heuristic, float alpha, std::vector<std::uint32_t>& out) {
    out.clear();
    // Distances are squared for L2, so alpha applies squared; for inner product alpha is not meaningful.
    const float scale = space.l2 ? alpha * alpha : 1.0f;
    for (const Candidate& c : candidates) {
        if (out.size() >= max_degree) break;
        if (heuristic) {
            bool keep = true;
            for (const std::uint32_t s : out) {
                if (scale * space.dist(c.id, s) < c.dist) {
                    keep = false;
                    break;
                }
            }
            if (!keep) continue;
        }
        out.push_back(c.id);
    }
}

}  // namespace vs::detail
