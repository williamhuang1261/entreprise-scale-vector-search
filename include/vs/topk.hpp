#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include "vs/common.hpp"

namespace vs {

/// Keeps the k entries with the smallest distance seen so far (a bounded max-heap).
/// Ties on distance are broken by the smaller label so results are deterministic.
class TopK {
public:
    struct Entry {
        float distance;
        label_t label;
    };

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
            std::push_heap(heap_.begin(), heap_.end(), less);
        } else if (less(e, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), less);
            heap_.back() = e;
            std::push_heap(heap_.begin(), heap_.end(), less);
        }
    }

    std::size_t size() const { return heap_.size(); }

    /// Write results in ascending distance order. Missing slots get label -1 and +inf.
    /// The heap is consumed.
    void write_sorted(float* distances, label_t* labels) {
        std::sort_heap(heap_.begin(), heap_.end(), less);
        for (std::size_t i = 0; i < k_; ++i) {
            if (i < heap_.size()) {
                distances[i] = heap_[i].distance;
                labels[i] = heap_[i].label;
            } else {
                distances[i] = std::numeric_limits<float>::infinity();
                labels[i] = -1;
            }
        }
        heap_.clear();
    }

private:
    static bool less(const Entry& a, const Entry& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.label < b.label);
    }

    std::size_t k_;
    std::vector<Entry> heap_;
};

}  // namespace vs
