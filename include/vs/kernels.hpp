#pragma once

// Distance kernels, from the strict scalar reference to hand-written NEON.
// All kernels take the query in float32 and a stored vector in float32 or fp16.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__aarch64__)
#include <arm_neon.h>
#define VS_HAVE_NEON 1
#else
#define VS_HAVE_NEON 0
#endif

namespace vs {

// ---- half precision storage ----------------------------------------------------

#if VS_HAVE_NEON
using half_t = __fp16;  // native IEEE binary16 on AArch64
inline float half_to_float(half_t h) { return static_cast<float>(h); }
inline half_t float_to_half(float f) { return static_cast<half_t>(f); }
#else
/// Portable IEEE binary16 storage for platforms without a native type.
struct half_t {
    std::uint16_t bits;
};
float half_to_float(half_t h);
half_t float_to_half(float f);
#endif

inline float load_float(float v) { return v; }
inline float load_float(half_t v) { return half_to_float(v); }

/// How a flat index stores vectors.
enum class Storage { F32, F16 };
Storage parse_storage(std::string_view name);
std::string_view to_string(Storage storage);

/// Which distance implementation to use.
enum class Kernel {
    Scalar,   ///< strict left-to-right sum; what the compiler must emit without fast-math
    Autovec,  ///< same loop, but the compiler may reassociate the sum and vectorize it
    Neon,     ///< hand-written NEON intrinsics, 4 independent accumulators
};
Kernel parse_kernel(std::string_view name);
std::string_view to_string(Kernel kernel);
bool kernel_available(Kernel kernel);
Kernel best_kernel();
/// The fastest kernel, as a compile-time constant for templates.
inline constexpr Kernel kBestKernel = VS_HAVE_NEON ? Kernel::Neon : Kernel::Autovec;

namespace kernels {

template <typename T>
inline float l2_scalar(const float* q, const T* x, std::size_t d) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < d; ++i) {
        const float diff = q[i] - load_float(x[i]);
        sum += diff * diff;
    }
    return sum;
}

template <typename T>
inline float dot_scalar(const float* q, const T* x, std::size_t d) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < d; ++i) sum += q[i] * load_float(x[i]);
    return sum;
}

template <typename T>
inline float l2_autovec(const float* q, const T* x, std::size_t d) {
#if defined(__clang__)
#pragma clang fp reassociate(on)
#endif
    float sum = 0.0f;
    for (std::size_t i = 0; i < d; ++i) {
        const float diff = q[i] - load_float(x[i]);
        sum += diff * diff;
    }
    return sum;
}

template <typename T>
inline float dot_autovec(const float* q, const T* x, std::size_t d) {
#if defined(__clang__)
#pragma clang fp reassociate(on)
#endif
    float sum = 0.0f;
    for (std::size_t i = 0; i < d; ++i) sum += q[i] * load_float(x[i]);
    return sum;
}

#if VS_HAVE_NEON

/// Load 4 stored values as float32x4.
inline float32x4_t load4(const float* p) { return vld1q_f32(p); }
inline float32x4_t load4(const half_t* p) { return vcvt_f32_f16(vld1_f16(p)); }

/// Load 16 stored values as four float32x4 (fp16 uses two 8-wide loads + widening).
inline void load16(const float* p, float32x4_t& a, float32x4_t& b, float32x4_t& c, float32x4_t& e) {
    a = vld1q_f32(p);
    b = vld1q_f32(p + 4);
    c = vld1q_f32(p + 8);
    e = vld1q_f32(p + 12);
}
inline void load16(const half_t* p, float32x4_t& a, float32x4_t& b, float32x4_t& c, float32x4_t& e) {
    const float16x8_t lo = vld1q_f16(p);
    const float16x8_t hi = vld1q_f16(p + 8);
    a = vcvt_f32_f16(vget_low_f16(lo));
    b = vcvt_high_f32_f16(lo);
    c = vcvt_f32_f16(vget_low_f16(hi));
    e = vcvt_high_f32_f16(hi);
}

template <typename T>
inline float l2_neon(const float* q, const T* x, std::size_t d) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0), acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
    std::size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t x0, x1, x2, x3;
        load16(x + i, x0, x1, x2, x3);
        const float32x4_t d0 = vsubq_f32(vld1q_f32(q + i), x0);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(q + i + 4), x1);
        const float32x4_t d2 = vsubq_f32(vld1q_f32(q + i + 8), x2);
        const float32x4_t d3 = vsubq_f32(vld1q_f32(q + i + 12), x3);
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }
    for (; i + 4 <= d; i += 4) {
        const float32x4_t diff = vsubq_f32(vld1q_f32(q + i), load4(x + i));
        acc0 = vfmaq_f32(acc0, diff, diff);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < d; ++i) {
        const float diff = q[i] - load_float(x[i]);
        sum += diff * diff;
    }
    return sum;
}

template <typename T>
inline float dot_neon(const float* q, const T* x, std::size_t d) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0), acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
    std::size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t x0, x1, x2, x3;
        load16(x + i, x0, x1, x2, x3);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), x0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4), x1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(q + i + 8), x2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(q + i + 12), x3);
    }
    for (; i + 4 <= d; i += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), load4(x + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < d; ++i) sum += q[i] * load_float(x[i]);
    return sum;
}

#endif  // VS_HAVE_NEON

/// Distance where smaller is better: squared L2, or negated dot product.
template <Kernel K, bool L2, typename T>
inline float distance(const float* q, const T* x, std::size_t d) {
    if constexpr (K == Kernel::Scalar) {
        return L2 ? l2_scalar(q, x, d) : -dot_scalar(q, x, d);
    } else if constexpr (K == Kernel::Autovec) {
        return L2 ? l2_autovec(q, x, d) : -dot_autovec(q, x, d);
    } else {
#if VS_HAVE_NEON
        return L2 ? l2_neon(q, x, d) : -dot_neon(q, x, d);
#else
        return L2 ? l2_autovec(q, x, d) : -dot_autovec(q, x, d);  // unreachable: rejected at dispatch
#endif
    }
}

}  // namespace kernels
}  // namespace vs
