#pragma once

// Write-ahead log for index updates: every insert and delete is appended (with a checksum)
// before it is applied, so the index can be rebuilt after a crash by replaying the log on top
// of the last saved snapshot.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vs/common.hpp"

namespace vs {

class Index;

/// How durable each append is.
///   none:       write() only; survives a process crash, not a power loss
///   fsync:      fsync() after each group; on macOS this does NOT flush the drive's own cache
///   fullfsync:  F_FULLFSYNC (macOS) asks the drive to flush its cache: survives power loss
enum class SyncMode { None, Fsync, FullFsync };
SyncMode parse_sync_mode(const std::string& name);

class WalWriter {
public:
    /// Opens (appends to) `path`. Syncs after every `group` records (group commit).
    WalWriter(const std::string& path, SyncMode mode, std::size_t group = 1);
    ~WalWriter();
    WalWriter(const WalWriter&) = delete;
    WalWriter& operator=(const WalWriter&) = delete;

    void append_insert(MatrixView<float> vectors);
    void append_delete(const std::vector<label_t>& labels);
    void sync();  ///< force the pending group to stable storage per the sync mode
    std::uint64_t bytes() const { return bytes_; }
    std::uint64_t records() const { return records_; }

private:
    void append(std::uint32_t op, const std::vector<std::uint8_t>& payload);
    int fd_ = -1;
    SyncMode mode_;
    std::size_t group_, pending_ = 0;
    std::uint64_t bytes_ = 0, records_ = 0;
};

struct WalReplayResult {
    std::size_t records = 0, inserted = 0, deleted = 0;
    std::uint64_t valid_bytes = 0;  ///< length of the intact prefix
    bool torn_tail = false;         ///< the log ended in an incomplete or corrupt record (ignored)
};

/// Apply every intact record of the log to `index`, in order; stop at the first torn or corrupt
/// record (what a crash in the middle of an append leaves behind).
WalReplayResult replay_wal(const std::string& path, Index& index);

/// CRC-32 (IEEE, as in zlib), used to detect torn or corrupted records.
std::uint32_t crc32(const void* data, std::size_t bytes, std::uint32_t crc = 0);

}  // namespace vs
