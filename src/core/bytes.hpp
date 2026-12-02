#pragma once

// Little helpers for building and parsing byte records (write-ahead log, cluster protocol).
// Values are copied in native byte order: records are read back on the same kind of machine.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace vs::detail {

template <typename T>
void put(std::vector<std::uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

inline void put_bytes(std::vector<std::uint8_t>& out, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    out.insert(out.end(), p, p + bytes);
}

/// Sequential reader over a byte buffer; throws on overrun (a malformed record).
struct ByteReader {
    const std::vector<std::uint8_t>& buf;
    std::size_t pos = 0;

    template <typename T>
    T get() {
        T v;
        bytes(&v, sizeof(T));
        return v;
    }
    void bytes(void* out, std::size_t n) {
        if (n > buf.size() - pos) throw std::runtime_error("malformed message");
        std::memcpy(out, buf.data() + pos, n);
        pos += n;
    }
    std::size_t remaining() const { return buf.size() - pos; }
};

}  // namespace vs::detail
