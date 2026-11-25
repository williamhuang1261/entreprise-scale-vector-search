#pragma once

// Top-k collectors. All share one interface:
//   push(distance, label)        offer a candidate
//   write_sorted(dist, labels)   emit k results ascending (pad with +inf / -1) and reset
// Ties on distance are broken by the smaller label.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vs/common.hpp"

namespace vs {

struct Neighbor {
    float distance;
    label_t label;
};

inline bool neighbor_less(const Neighbor& a, const Neighbor& b) {
    return a.distance < b.distance || (a.distance == b.distance && a.label < b.label);
}

namespace detail {
inline void write_padded(const Neighbor* sorted, std::size_t count, std::size_t k, float* distances, label_t* labels) {
    for (std::size_t i = 0; i < k; ++i) {
        if (i < count) {
            distances[i] = sorted[i].distance;
            labels[i] = sorted[i].label;
        } else {
            distances[i] = std::numeric_limits<float>::infinity();
            labels[i] = -1;
        }
    }
}
}  // namespace detail

/// Bounded max-heap: O(log k) per accepted candidate, O(1) rejection.
class TopK {
public:
    using Entry = Neighbor;

    explicit TopK(std::size_t k) : k_(k) { heap_.reserve(k); }

    /// The distance a candidate must beat to enter, +inf while not full.
    float threshold() const {
        return heap_.size() < k_ ? std::numeric_limits<float>::infinity() : heap_.front().distance;
    }

    void push(float distance, label_t label) {
        if (k_ == 0) return;
        const Entry e{distance, label};
        if (heap_.size() < k_) {
            heap_.push_back(e);
            std::push_heap(heap_.begin(), heap_.end(), neighbor_less);
        } else if (neighbor_less(e, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), neighbor_less);
            heap_.back() = e;
            std::push_heap(heap_.begin(), heap_.end(), neighbor_less);
        }
    }

    std::size_t size() const { return heap_.size(); }

    void write_sorted(float* distances, label_t* labels) {
        std::sort_heap(heap_.begin(), heap_.end(), neighbor_less);
        detail::write_padded(heap_.data(), heap_.size(), k_, distances, labels);
        heap_.clear();
    }

private:
    std::size_t k_;
    std::vector<Entry> heap_;
};

/// Unsorted buffer with a rejection threshold. Candidates below the threshold are
/// appended (one compare + one store); when the buffer fills, a selection keeps the
/// best k and tightens the threshold. Cheaper than a heap when many candidates pass.
class TopKBuffer {
public:
    explicit TopKBuffer(std::size_t k, std::size_t capacity = 0)
        : k_(k), capacity_(std::max(capacity == 0 ? 4 * k : capacity, k + 16)) {
        buffer_.reserve(capacity_);
    }

    float threshold() const { return threshold_; }

    void push(float distance, label_t label) {
        if (distance < threshold_) {
            buffer_.push_back({distance, label});
            if (buffer_.size() >= capacity_) compact();
        }
    }

    void write_sorted(float* distances, label_t* labels) {
        if (k_ > 0 && buffer_.size() > k_) compact();
        std::sort(buffer_.begin(), buffer_.end(), neighbor_less);
        detail::write_padded(buffer_.data(), buffer_.size(), k_, distances, labels);
        buffer_.clear();
        threshold_ = k_ == 0 ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }

private:
    void compact() {
        if (k_ == 0) {
            buffer_.clear();
            threshold_ = -std::numeric_limits<float>::infinity();
            return;
        }
        std::nth_element(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(k_ - 1), buffer_.end(),
                         neighbor_less);
        buffer_.resize(k_);
        // Everything before position k-1 is <= it, so it is the current k-th best.
        threshold_ = buffer_[k_ - 1].distance;
        // Equal distances with larger labels would lose the tie anyway, so a strict
        // "<" filter keeps results identical to TopK when labels arrive in order.
    }

    std::size_t k_;
    std::size_t capacity_;
    float threshold_ = std::numeric_limits<float>::infinity();
    std::vector<Neighbor> buffer_;
};

/// Keeps every candidate, then selects k at the end: O(n) memory, no per-candidate branch.
class TopKSelect {
public:
    explicit TopKSelect(std::size_t k) : k_(k) {}

    void push(float distance, label_t label) { all_.push_back({distance, label}); }

    void write_sorted(float* distances, label_t* labels) {
        const std::size_t keep = std::min(k_, all_.size());
        if (keep > 0) {
            std::nth_element(all_.begin(), all_.begin() + static_cast<std::ptrdiff_t>(keep - 1), all_.end(),
                             neighbor_less);
            std::sort(all_.begin(), all_.begin() + static_cast<std::ptrdiff_t>(keep), neighbor_less);
        }
        detail::write_padded(all_.data(), keep, k_, distances, labels);
        all_.clear();  // keeps capacity for the next query
    }

private:
    std::size_t k_;
    std::vector<Neighbor> all_;
};

enum class TopKMode { Heap, Buffer, Select };

inline TopKMode parse_topk_mode(std::string_view name) {
    if (name == "heap") return TopKMode::Heap;
    if (name == "buffer") return TopKMode::Buffer;
    if (name == "select") return TopKMode::Select;
    throw std::invalid_argument("unknown topk '" + std::string(name) + "' (expected heap, buffer or select)");
}

}  // namespace vs
