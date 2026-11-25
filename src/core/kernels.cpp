#include "vs/kernels.hpp"

#include <stdexcept>
#include <string>

namespace vs {

#if !VS_HAVE_NEON
float half_to_float(half_t h) {
    const std::uint32_t sign = (h.bits & 0x8000u) << 16;
    std::uint32_t exp = (h.bits >> 10) & 0x1f;
    std::uint32_t mant = h.bits & 0x3ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal: normalize
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

half_t float_to_half(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp >= 0x1f) return {static_cast<std::uint16_t>(sign | 0x7c00u)};  // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return {sign};
        mant |= 0x800000u;
        const int shift = 14 - exp;
        std::uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++half_mant;  // round half up
        return {static_cast<std::uint16_t>(sign | half_mant)};
    }
    std::uint32_t h = sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) ++h;  // round half up (carries into the exponent correctly)
    return {static_cast<std::uint16_t>(h)};
}
#endif

Storage parse_storage(std::string_view name) {
    if (name == "f32" || name == "fp32" || name == "float32") return Storage::F32;
    if (name == "f16" || name == "fp16" || name == "float16") return Storage::F16;
    throw std::invalid_argument("unknown storage '" + std::string(name) + "' (expected fp32 or fp16)");
}

std::string_view to_string(Storage storage) { return storage == Storage::F32 ? "fp32" : "fp16"; }

Kernel parse_kernel(std::string_view name) {
    if (name == "scalar") return Kernel::Scalar;
    if (name == "autovec") return Kernel::Autovec;
    if (name == "neon") return Kernel::Neon;
    throw std::invalid_argument("unknown kernel '" + std::string(name) + "' (expected scalar, autovec or neon)");
}

std::string_view to_string(Kernel kernel) {
    switch (kernel) {
        case Kernel::Scalar: return "scalar";
        case Kernel::Autovec: return "autovec";
        case Kernel::Neon: return "neon";
    }
    return "unknown";
}

bool kernel_available(Kernel kernel) { return kernel != Kernel::Neon || VS_HAVE_NEON; }

Kernel best_kernel() { return VS_HAVE_NEON ? Kernel::Neon : Kernel::Autovec; }

}  // namespace vs
