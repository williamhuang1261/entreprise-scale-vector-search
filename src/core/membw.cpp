#include "vs/membw.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <vector>

#include "vs/kernels.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"

namespace vs {
namespace {

float sum_slice(const float* p, std::size_t n) {
#if VS_HAVE_NEON
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = vaddq_f32(a0, vld1q_f32(p + i));
        a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
        a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
        a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; ++i) s += p[i];
    return s;
#else
    float s = 0;
    for (std::size_t i = 0; i < n; ++i) s += p[i];
    return s;
#endif
}

}  // namespace

BandwidthResult measure_read_bandwidth(std::size_t bytes, std::size_t threads, std::size_t repeats) {
    if (bytes < (1u << 20)) throw std::invalid_argument("membw: use at least 1 MiB");
    const std::size_t n = bytes / sizeof(float);
    const std::size_t grain = (1u << 20);  // 4 MiB chunks, handed out dynamically
    std::vector<float> data(n);
    parallel_chunks(n, 0, grain, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) data[i] = static_cast<float>(i & 7);
    });

    BandwidthResult r;
    r.threads = resolve_threads(threads);
    std::atomic<float> sink{0};
    double total = 0;
    for (std::size_t rep = 0; rep < std::max<std::size_t>(repeats, 1) + 1; ++rep) {
        Timer t;
        parallel_chunks(n, threads, grain, [&](std::size_t b, std::size_t e) {
            const float s = sum_slice(data.data() + b, e - b);
            float cur = sink.load(std::memory_order_relaxed);
            while (!sink.compare_exchange_weak(cur, cur + s, std::memory_order_relaxed)) {
            }
        });
        const double gbps = static_cast<double>(n * sizeof(float)) / t.seconds() / 1e9;
        if (rep == 0) continue;  // warm-up
        r.best_gbps = std::max(r.best_gbps, gbps);
        total += gbps;
    }
    r.mean_gbps = total / static_cast<double>(std::max<std::size_t>(repeats, 1));
    if (sink.load() == -1.0f) r.best_gbps += 0;  // keep the sums observable
    return r;
}

}  // namespace vs
