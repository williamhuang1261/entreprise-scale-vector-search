#pragma once

#include <chrono>
#include <cstddef>
#include <string>

namespace vs {

class Timer {
public:
    Timer() : start_(Clock::now()) {}
    void reset() { start_ = Clock::now(); }
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};

struct SystemInfo {
    std::string cpu;
    std::size_t logical_cpus = 0;
    std::size_t performance_cores = 0;  ///< 0 when unknown (non-Apple platforms)
    std::size_t efficiency_cores = 0;
    std::size_t memory_bytes = 0;
    std::string os;
    std::string git_commit;
};

SystemInfo system_info();

/// Peak resident set size of this process, in bytes.
std::size_t peak_rss_bytes();
/// Current resident set size of this process, in bytes (0 if unavailable).
std::size_t current_rss_bytes();

/// "1.5 GiB" style formatting.
std::string format_bytes(double bytes);
/// ISO-8601 local timestamp, e.g. 2026-11-24T14:03:00.
std::string timestamp_now();

}  // namespace vs
