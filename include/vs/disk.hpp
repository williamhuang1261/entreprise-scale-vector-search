#pragma once

// Block-level file access for SSD-resident indexes, plus memory-hierarchy microbenchmarks.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vs {

/// A read-only file accessed with positioned reads. With `bypass_cache`, reads skip the
/// operating system's file cache (F_NOCACHE on macOS, O_DIRECT-like), so every read reaches
/// the SSD even when the file is small enough to be cached: this is how SSD behaviour is
/// measured without needing a dataset larger than RAM.
class BlockFile {
public:
    struct Request {
        std::uint64_t offset;
        std::size_t bytes;
        void* dst;
    };

    BlockFile() = default;
    explicit BlockFile(const std::string& path);
    ~BlockFile();
    BlockFile(const BlockFile&) = delete;
    BlockFile& operator=(const BlockFile&) = delete;

    void open(const std::string& path);
    void close();
    bool is_open() const { return fd_ >= 0; }
    const std::string& path() const { return path_; }
    std::uint64_t size() const { return size_; }

    /// Toggle cache bypass for all subsequent reads through this file.
    void set_bypass_cache(bool bypass);
    bool bypass_cache() const { return bypass_; }

    void read(std::uint64_t offset, std::size_t bytes, void* dst) const;
    /// Issue several reads; `parallel` runs them concurrently (Grand Central Dispatch on macOS,
    /// threads elsewhere) so their latencies overlap, like an SSD queue depth > 1.
    void read_batch(const Request* requests, std::size_t count, bool parallel) const;
    /// Like a parallel read_batch, but served by persistent I/O threads that spin while
    /// idle: no thread wake-up latency per batch, at the cost of busy CPU cores.
    void read_batch_pool(const Request* requests, std::size_t count) const;

    /// Map the whole file read-only (for the mmap access mode). Returns nullptr on failure.
    const std::uint8_t* map();
    std::uint64_t reads() const { return reads_.load(); }
    std::uint64_t bytes_read() const { return bytes_.load(); }

private:
    int fd_ = -1;
    std::string path_;
    std::uint64_t size_ = 0;
    bool bypass_ = false;
    void* mapping_ = nullptr;
    mutable std::atomic<std::uint64_t> reads_{0}, bytes_{0};
};

/// Write a file, bypassing the file cache so later reads come from the SSD (used for disk indexes).
void write_file(const std::string& path, const std::vector<std::uint8_t>& data);

/// Page-fault counters of this process (minor, major).
std::pair<std::uint64_t, std::uint64_t> page_faults();

struct LatencyPoint {
    std::size_t working_set_bytes;
    double ns_per_access;
};
/// Dependent random loads over buffers of increasing size: the latency of each cache level and DRAM.
std::vector<LatencyPoint> memory_latency(std::size_t min_bytes, std::size_t max_bytes, std::size_t accesses);

struct IoPoint {
    std::size_t queue_depth;
    double iops, mb_per_s, mean_us, p50_us, p99_us;
};
/// Random aligned reads of `block` bytes from `path` with the file cache bypassed, at several queue depths.
std::vector<IoPoint> ssd_random_reads(const std::string& path, std::size_t block, const std::vector<std::size_t>& depths,
                                      double seconds_per_depth);

}  // namespace vs
