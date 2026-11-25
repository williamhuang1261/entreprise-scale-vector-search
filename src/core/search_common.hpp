#pragma once
// Internal helpers shared by index implementations (not part of the public API).

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "vs/common.hpp"
#include "vs/kernels.hpp"
#include "vs/topk.hpp"

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#define VS_HAVE_ACCELERATE 1
#else
#define VS_HAVE_ACCELERATE 0
#endif

namespace vs::detail {

// ---- compile-time dispatch ---------------------------------------------------------

template <typename F>
void with_kernel(Kernel kernel, F&& f) {
    switch (kernel) {
        case Kernel::Scalar: return f(std::integral_constant<Kernel, Kernel::Scalar>{});
        case Kernel::Autovec: return f(std::integral_constant<Kernel, Kernel::Autovec>{});
        case Kernel::Neon:
#if VS_HAVE_NEON
            return f(std::integral_constant<Kernel, Kernel::Neon>{});
#else
            throw std::invalid_argument("kernel=neon is not available on this CPU");
#endif
    }
}

template <typename F>
void with_bool(bool value, F&& f) {
    if (value) f(std::true_type{});
    else f(std::false_type{});
}

template <typename F>
void with_topk(TopKMode mode, F&& f) {
    switch (mode) {
        case TopKMode::Heap: return f(std::type_identity<TopK>{});
        case TopKMode::Buffer: return f(std::type_identity<TopKBuffer>{});
        case TopKMode::Select: return f(std::type_identity<TopKSelect>{});
    }
}

/// Push distances of base rows [begin, end) to a collector, labelled by row index.
template <Kernel K, bool L2, typename T, typename C>
void scan(const float* q, const T* base, std::size_t d, std::size_t begin, std::size_t end, C& collector) {
    const T* x = base + begin * d;
    for (std::size_t i = begin; i < end; ++i, x += d)
        collector.push(kernels::distance<K, L2>(q, x, d), static_cast<label_t>(i));
}

/// Same, but labelled through an id table (inverted lists store original labels).
template <Kernel K, bool L2, typename T, typename C>
void scan_ids(const float* q, const T* base, std::size_t d, std::size_t begin, std::size_t end, const label_t* ids,
              C& collector) {
    const T* x = base + begin * d;
    for (std::size_t i = begin; i < end; ++i, x += d) collector.push(kernels::distance<K, L2>(q, x, d), ids[i]);
}

// ---- BLAS ---------------------------------------------------------------------------------

inline bool have_gemm() { return VS_HAVE_ACCELERATE; }

/// Let Accelerate use its own threads (multi) or not (single, when we parallelize ourselves).
inline void set_blas_threading(bool multi) {
#if VS_HAVE_ACCELERATE
    static std::atomic<int> current{-1};
    const int want = multi ? 1 : 0;
    if (current.exchange(want) == want) return;
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(multi ? BLAS_THREADING_MULTI_THREADED : BLAS_THREADING_SINGLE_THREADED);
    }
#else
    (void)multi;
#endif
}

/// C (m x n) = A (m x d) * B (n x d)^T, all row-major float32.
inline void gemm_nt(std::size_t m, std::size_t n, std::size_t d, const float* a, const float* b, float* c) {
#if VS_HAVE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(m), static_cast<int>(n), static_cast<int>(d),
                1.0f, a, static_cast<int>(d), b, static_cast<int>(d), 0.0f, c, static_cast<int>(n));
#else
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) c[i * n + j] = kernels::dot_autovec(a + i * d, b + j * d, d);
#endif
}

/// Rows [begin, end) of `base` as float32: a pointer into it for float storage,
/// otherwise converted into `scratch`.
template <typename T>
const float* as_float_rows(const T* base, std::size_t d, std::size_t begin, std::size_t end, std::vector<float>& scratch) {
    if constexpr (std::is_same_v<T, float>) {
        (void)scratch;
        return base + begin * d;
    } else {
        scratch.resize((end - begin) * d);
        const T* src = base + begin * d;
        for (std::size_t i = 0; i < scratch.size(); ++i) scratch[i] = load_float(src[i]);
        return scratch.data();
    }
}

}  // namespace vs::detail
