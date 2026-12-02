#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace vs {

namespace detail {
/// Opaque QoS class of the calling thread (0 on non-Apple platforms).
unsigned capture_qos();
/// Apply a class returned by capture_qos() to the calling thread.
void apply_qos(unsigned qos);
}  // namespace detail

/// 0 means "use every hardware thread".
inline std::size_t resolve_threads(std::size_t requested) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    (void)requested;
    return 1;  // WebAssembly without threads: everything runs on the calling thread
#else
    if (requested != 0) return requested;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : hw;
#endif
}

/// Split [0, n) into chunks of `grain` indices handed out dynamically (so fast
/// performance cores take more work than efficiency cores) and run f(begin, end)
/// on up to `threads` threads. The first exception thrown by a worker is rethrown
/// on the calling thread.
template <typename F>
void parallel_chunks(std::size_t n, std::size_t threads, std::size_t grain, F&& f) {
    if (n == 0) return;
    grain = std::max<std::size_t>(grain, 1);
    threads = std::min(resolve_threads(threads), (n + grain - 1) / grain);
    if (threads <= 1) {
        for (std::size_t begin = 0; begin < n; begin += grain) f(begin, std::min(n, begin + grain));
        return;
    }

    // macOS threads do not inherit QoS from their creator, so pass it on explicitly.
    const unsigned qos = detail::capture_qos();
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&] {
        try {
            while (true) {
                const std::size_t begin = next.fetch_add(grain, std::memory_order_relaxed);
                if (begin >= n) break;
                f(begin, std::min(n, begin + grain));
            }
        } catch (...) {
            std::lock_guard lock(error_mutex);
            if (!error) error = std::current_exception();
            next.store(n, std::memory_order_relaxed);  // stop other workers early
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (std::size_t t = 0; t + 1 < threads; ++t) {
        pool.emplace_back([&] {
            detail::apply_qos(qos);
            worker();
        });
    }
    worker();
    for (auto& th : pool) th.join();
    if (error) std::rethrow_exception(error);
}

/// Run f(i) for i in [0, n) on `threads` threads, `grain` indices per chunk.
template <typename F>
void parallel_for(std::size_t n, std::size_t threads, F&& f, std::size_t grain = 1) {
    parallel_chunks(n, threads, grain, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) f(i);
    });
}

/// macOS quality-of-service class for the calling thread, also applied to parallel_for workers.
/// "interactive" prefers performance cores, "background" pins work to efficiency cores.
/// No-op on other platforms. Throws on an unknown name.
void set_thread_qos(std::string_view qos);

}  // namespace vs
