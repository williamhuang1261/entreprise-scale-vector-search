#pragma once

#include <cstddef>

namespace vs {

struct BandwidthResult {
    std::size_t threads = 0;
    double best_gbps = 0;  ///< fastest repeat, in GB/s (1e9 bytes)
    double mean_gbps = 0;
};

/// Streaming read bandwidth: `threads` threads sum disjoint slices of a `bytes`-sized
/// float array with NEON. This is the ceiling for any scan that streams its data
/// from DRAM, which is what brute-force search does once the data outgrows the caches.
BandwidthResult measure_read_bandwidth(std::size_t bytes, std::size_t threads, std::size_t repeats);

}  // namespace vs
