#include "vs/wal.hpp"

#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

#include "vs/index.hpp"

namespace vs {
namespace {

constexpr std::uint32_t kMagic = 0x4C415756;  // "VWAL" little-endian
enum : std::uint32_t { kInsert = 1, kDelete = 2 };

template <typename T>
void put(std::vector<std::uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

}  // namespace

std::uint32_t crc32(const void* data, std::size_t bytes, std::uint32_t crc) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

SyncMode parse_sync_mode(const std::string& name) {
    if (name == "none") return SyncMode::None;
    if (name == "fsync") return SyncMode::Fsync;
    if (name == "fullfsync") return SyncMode::FullFsync;
    throw std::invalid_argument("unknown sync mode '" + name + "' (expected none, fsync or fullfsync)");
}

WalWriter::WalWriter(const std::string& path, SyncMode mode, std::size_t group)
    : mode_(mode), group_(std::max<std::size_t>(1, group)) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd_ < 0) throw std::runtime_error("cannot open WAL '" + path + "': " + std::strerror(errno));
}

WalWriter::~WalWriter() {
    if (fd_ >= 0) {
        if (pending_ > 0) sync();
        ::close(fd_);
    }
}

void WalWriter::append(std::uint32_t op, const std::vector<std::uint8_t>& payload) {
    // [magic][op][payload length][payload][crc32 of op, length and payload], written in one call.
    std::vector<std::uint8_t> rec;
    rec.reserve(payload.size() + 20);
    put(rec, kMagic);
    put(rec, op);
    put(rec, static_cast<std::uint64_t>(payload.size()));
    rec.insert(rec.end(), payload.begin(), payload.end());
    const std::uint32_t crc = crc32(rec.data() + 4, rec.size() - 4);
    put(rec, crc);
    std::size_t done = 0;
    while (done < rec.size()) {
        const ssize_t n = ::write(fd_, rec.data() + done, rec.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("WAL write failed");
        done += static_cast<std::size_t>(n);
    }
    bytes_ += rec.size();
    ++records_;
    if (++pending_ >= group_) sync();
}

void WalWriter::sync() {
    pending_ = 0;
    if (mode_ == SyncMode::None) return;
#if defined(__APPLE__)
    if (mode_ == SyncMode::FullFsync && ::fcntl(fd_, F_FULLFSYNC) == 0) return;
#endif
    if (::fsync(fd_) != 0) throw std::runtime_error("WAL fsync failed");
}

void WalWriter::append_insert(MatrixView<float> vectors) {
    std::vector<std::uint8_t> payload;
    put(payload, static_cast<std::uint64_t>(vectors.rows));
    put(payload, static_cast<std::uint64_t>(vectors.dim));
    const auto* p = reinterpret_cast<const std::uint8_t*>(vectors.data);
    payload.insert(payload.end(), p, p + vectors.rows * vectors.dim * sizeof(float));
    append(kInsert, payload);
}

void WalWriter::append_delete(const std::vector<label_t>& labels) {
    std::vector<std::uint8_t> payload;
    put(payload, static_cast<std::uint64_t>(labels.size()));
    const auto* p = reinterpret_cast<const std::uint8_t*>(labels.data());
    payload.insert(payload.end(), p, p + labels.size() * sizeof(label_t));
    append(kDelete, payload);
}

WalReplayResult replay_wal(const std::string& path, Index& index) {
    WalReplayResult r;
    std::ifstream in(path, std::ios::binary);
    if (!in) return r;  // no log: nothing to replay
    std::vector<std::uint8_t> payload;
    while (true) {
        std::uint32_t magic = 0, op = 0, crc = 0;
        std::uint64_t len = 0;
        if (!in.read(reinterpret_cast<char*>(&magic), 4)) {
            r.torn_tail = in.gcount() > 0;  // a few bytes of a record header: torn, not a clean end
            break;
        }
        if (magic != kMagic || !in.read(reinterpret_cast<char*>(&op), 4) || !in.read(reinterpret_cast<char*>(&len), 8) ||
            len > (1ull << 34)) {
            r.torn_tail = true;
            break;
        }
        payload.resize(static_cast<std::size_t>(len));
        if (!in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(len)) ||
            !in.read(reinterpret_cast<char*>(&crc), 4)) {
            r.torn_tail = true;
            break;
        }
        std::vector<std::uint8_t> check;
        put(check, op);
        put(check, len);
        if (crc32(payload.data(), payload.size(), crc32(check.data(), check.size())) != crc) {
            r.torn_tail = true;
            break;
        }
        // A record whose checksum is right but whose sizes disagree with its length was written
        // wrongly: treat it like corruption rather than read past it.
        bool consistent = false;
        std::uint64_t rows = 0, dim = 0, count = 0;
        if (op == kInsert && len >= 16) {
            std::memcpy(&rows, payload.data(), 8);
            std::memcpy(&dim, payload.data() + 8, 8);
            consistent = dim > 0 && rows <= (len - 16) / sizeof(float) / dim && 16 + rows * dim * sizeof(float) == len;
        } else if (op == kDelete && len >= 8) {
            std::memcpy(&count, payload.data(), 8);
            consistent = count <= (len - 8) / sizeof(label_t) && 8 + count * sizeof(label_t) == len;
        }
        if (!consistent) {
            r.torn_tail = true;
            break;
        }
        if (op == kInsert) {
            index.add({reinterpret_cast<const float*>(payload.data() + 16), static_cast<std::size_t>(rows), static_cast<std::size_t>(dim)});
            r.inserted += static_cast<std::size_t>(rows);
        } else {
            std::vector<label_t> labels(static_cast<std::size_t>(count));
            std::memcpy(labels.data(), payload.data() + 8, labels.size() * sizeof(label_t));
            index.remove(labels);
            r.deleted += labels.size();
        }
        ++r.records;
        r.valid_bytes = static_cast<std::uint64_t>(in.tellg());
    }
    return r;
}

}  // namespace vs
