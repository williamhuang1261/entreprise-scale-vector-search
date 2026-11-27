#include "vs/disk.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

#include "vs/metrics.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"

namespace vs {

BlockFile::BlockFile(const std::string& path) { open(path); }
BlockFile::~BlockFile() { close(); }

void BlockFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open '" + path + "': " + std::strerror(errno));
    struct stat st {};
    ::fstat(fd_, &st);
    size_ = static_cast<std::uint64_t>(st.st_size);
    path_ = path;
    set_bypass_cache(bypass_);
}

void BlockFile::close() {
    if (mapping_) {
        ::munmap(mapping_, size_);
        mapping_ = nullptr;
    }
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

void BlockFile::set_bypass_cache(bool bypass) {
    bypass_ = bypass;
    if (fd_ < 0) return;
#if defined(__APPLE__)
    ::fcntl(fd_, F_NOCACHE, bypass ? 1 : 0);
#elif defined(POSIX_FADV_DONTNEED)
    if (bypass) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

void BlockFile::read(std::uint64_t offset, std::size_t bytes, void* dst) const {
    auto* p = static_cast<char*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd_, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            throw std::runtime_error("read failed on '" + path_ + "' at " + std::to_string(offset));
        }
        done += static_cast<std::size_t>(n);
    }
    reads_.fetch_add(1, std::memory_order_relaxed);
    bytes_.fetch_add(bytes, std::memory_order_relaxed);
}

namespace {
struct BatchContext {
    const BlockFile* file;
    const BlockFile::Request* requests;
};
#if defined(__APPLE__)
void batch_worker(void* ctx, std::size_t i) {
    auto* c = static_cast<BatchContext*>(ctx);
    c->file->read(c->requests[i].offset, c->requests[i].bytes, c->requests[i].dst);
}
#endif
}  // namespace

void BlockFile::read_batch(const Request* requests, std::size_t count, bool parallel) const {
    if (!parallel || count <= 1) {
        for (std::size_t i = 0; i < count; ++i) read(requests[i].offset, requests[i].bytes, requests[i].dst);
        return;
    }
#if defined(__APPLE__)
    BatchContext ctx{this, requests};
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, batch_worker);
#else
    std::vector<std::thread> threads;
    for (std::size_t i = 1; i < count; ++i)
        threads.emplace_back([&, i] { read(requests[i].offset, requests[i].bytes, requests[i].dst); });
    read(requests[0].offset, requests[0].bytes, requests[0].dst);
    for (auto& t : threads) t.join();
#endif
}

namespace {

/// Persistent I/O workers that spin while idle, so a batch of reads starts on several threads
/// immediately instead of waiting for sleeping threads to wake up.
///
/// The pool owns a fixed array of job slots (no pointers into callers' stacks). Requests are
/// claimed through one 64-bit atomic per slot that packs (generation, next index): a claim only
/// succeeds for the generation the worker observed, and while a caller fills a slot the index is
/// set to an impossible value, so no stale or half-published job can ever be served.
class SpinIoPool {
public:
    static SpinIoPool& instance() {
        static SpinIoPool* pool = new SpinIoPool();  // never destroyed: workers run until exit
        return *pool;
    }

    void run(const BlockFile& file, const BlockFile::Request* requests, std::size_t count) {
        Slot& slot = acquire_slot();
        const std::uint64_t gen = (slot.claim.load(std::memory_order_relaxed) >> 32) + 1;
        slot.claim.store(gen << 32 | kClosed, std::memory_order_release);  // no claims while filling
        slot.file.store(&file, std::memory_order_relaxed);
        slot.requests.store(requests, std::memory_order_relaxed);
        slot.count.store(static_cast<std::uint32_t>(count), std::memory_order_relaxed);
        slot.done.store(0, std::memory_order_relaxed);
        slot.claim.store(gen << 32, std::memory_order_release);  // open: index 0 of generation gen
        while (serve(slot)) {
        }
        while (slot.done.load(std::memory_order_acquire) < count) {
        }
        slot.busy.store(false, std::memory_order_release);
    }

private:
    static constexpr std::uint64_t kClosed = 0xffffffffull;
    static constexpr std::size_t kSlots = 64, kWorkers = 12;

    struct alignas(128) Slot {
        std::atomic<bool> busy{false};
        std::atomic<std::uint64_t> claim{0};  // (generation << 32) | next index
        std::atomic<const BlockFile*> file{nullptr};
        std::atomic<const BlockFile::Request*> requests{nullptr};
        std::atomic<std::uint32_t> count{0}, done{0};
    };

    SpinIoPool() {
        for (std::size_t i = 0; i < kWorkers; ++i) std::thread([this] { loop(); }).detach();
    }

    Slot& acquire_slot() {
        while (true)
            for (auto& slot : slots_) {
                bool expected = false;
                if (slot.busy.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return slot;
            }
    }

    /// Claim and perform one request of this slot's current job. False when there is none left.
    static bool serve(Slot& slot) {
        std::uint64_t c = slot.claim.load(std::memory_order_acquire);
        while (true) {
            const std::uint64_t index = c & 0xffffffffull;
            if (index == kClosed || index >= slot.count.load(std::memory_order_relaxed)) return false;
            if (slot.claim.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel)) break;
        }
        // The claim succeeded for this generation, and the caller cannot reuse the slot until
        // this request is marked done, so the job's fields are stable here.
        const auto* req = slot.requests.load(std::memory_order_relaxed) + (c & 0xffffffffull);
        slot.file.load(std::memory_order_relaxed)->read(req->offset, req->bytes, req->dst);
        slot.done.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }

    void loop() {
        std::size_t idle = 0;
        while (true) {
            bool found = false;
            for (auto& slot : slots_)
                while (serve(slot)) found = true;
            if (found) idle = 0;
            else if (++idle > 20000) std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    std::array<Slot, kSlots> slots_;
};

}  // namespace

void BlockFile::read_batch_pool(const Request* requests, std::size_t count) const {
    if (count <= 1) return read_batch(requests, count, false);
    SpinIoPool::instance().run(*this, requests, count);
}

const std::uint8_t* BlockFile::map() {
    if (mapping_) return static_cast<const std::uint8_t*>(mapping_);
    void* m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) return nullptr;
    mapping_ = m;
    return static_cast<const std::uint8_t*>(m);
}

void write_file(const std::string& path, const std::vector<std::uint8_t>& data) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("cannot create '" + path + "': " + std::strerror(errno));
#if defined(__APPLE__)
    // Do not leave the written pages in the file cache: later reads must come from the SSD.
    ::fcntl(fd, F_NOCACHE, 1);
#endif
    std::size_t done = 0;
    while (done < data.size()) {
        const ssize_t n = ::write(fd, data.data() + done, data.size() - done);
        if (n <= 0) {
            ::close(fd);
            throw std::runtime_error("write failed on '" + path + "'");
        }
        done += static_cast<std::size_t>(n);
    }
    ::fsync(fd);
    ::close(fd);
}

std::pair<std::uint64_t, std::uint64_t> page_faults() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return {static_cast<std::uint64_t>(u.ru_minflt), static_cast<std::uint64_t>(u.ru_majflt)};
}

std::vector<LatencyPoint> memory_latency(std::size_t min_bytes, std::size_t max_bytes, std::size_t accesses) {
    std::vector<LatencyPoint> out;
    std::mt19937_64 rng(1);
    for (std::size_t bytes = min_bytes; bytes <= max_bytes; bytes *= 2) {
        // One pointer per 128-byte cache line, linked in a random cycle: every load depends on
        // the previous one, so the time per step is the latency of wherever the line lives.
        const std::size_t stride = 128 / sizeof(std::size_t), lines = std::max<std::size_t>(2, bytes / 128);
        std::vector<std::size_t> buf(lines * stride, 0), order(lines);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin() + 1, order.end(), rng);
        for (std::size_t i = 0; i < lines; ++i) buf[order[i] * stride] = order[(i + 1) % lines] * stride;
        std::size_t p = 0;
        for (std::size_t i = 0; i < lines; ++i) p = buf[p];  // warm up
        Timer t;
        for (std::size_t i = 0; i < accesses; ++i) p = buf[p];
        const double ns = t.seconds() * 1e9 / static_cast<double>(accesses);
        if (p == static_cast<std::size_t>(-1)) out.clear();  // keep the chain observable
        out.push_back({bytes, ns});
    }
    return out;
}

std::vector<IoPoint> ssd_random_reads(const std::string& path, std::size_t block, const std::vector<std::size_t>& depths,
                                      double seconds_per_depth) {
    BlockFile file(path);
    file.set_bypass_cache(true);
    const std::uint64_t blocks = file.size() / block;
    if (blocks < 16) throw std::invalid_argument("iobench: file too small");
    std::vector<IoPoint> out;
    for (const std::size_t qd : depths) {
        // qd threads each issue one synchronous read at a time: queue depth = qd.
        std::vector<std::vector<double>> lat(qd);
        std::atomic<bool> stop{false};
        std::vector<std::thread> workers;
        Timer total;
        for (std::size_t t = 0; t < qd; ++t) {
            workers.emplace_back([&, t] {
                std::mt19937_64 rng(t + 7);
                std::uniform_int_distribution<std::uint64_t> pick(0, blocks - 1);
                std::vector<std::uint8_t> buf(block);
                while (!stop.load(std::memory_order_relaxed)) {
                    Timer one;
                    file.read(pick(rng) * block, block, buf.data());
                    lat[t].push_back(one.seconds());
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds_per_depth));
        stop = true;
        for (auto& w : workers) w.join();
        const double secs = total.seconds();
        std::vector<double> all;
        for (auto& l : lat) all.insert(all.end(), l.begin(), l.end());
        const auto stats = latency_stats(all);
        const double iops = static_cast<double>(all.size()) / secs;
        out.push_back({qd, iops, iops * static_cast<double>(block) / 1e6, stats.mean_ms * 1e3, stats.p50_ms * 1e3,
                       stats.p99_ms * 1e3});
    }
    return out;
}

}  // namespace vs
