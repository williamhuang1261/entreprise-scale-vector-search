#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "vs/common.hpp"

namespace vs {

/// Reads vectors sequentially, in chunks, from a file or an HTTP(S) URL without loading the
/// whole set: the base set of a 100M-vector benchmark never has to fit in memory or on disk.
///
/// Sources: local .fbin / .u8bin / .fvecs / .bvecs files, or http(s) URLs of .fbin / .u8bin
/// files (fetched with curl using byte ranges; an interrupted transfer resumes where it stopped).
class VectorStream {
public:
    /// Open `source` and read at most `max_rows` rows (kAllRows-like: SIZE_MAX = all).
    VectorStream(std::string source, std::size_t max_rows);
    ~VectorStream();
    VectorStream(const VectorStream&) = delete;
    VectorStream& operator=(const VectorStream&) = delete;

    std::size_t rows() const { return rows_; }      ///< rows this stream will deliver
    std::size_t dim() const { return dim_; }
    std::size_t delivered() const { return next_; }
    std::uint64_t bytes_read() const { return bytes_; }

    /// Fill `out` with up to `max_rows` rows as float. Returns the number of rows read (0 at end).
    std::size_t read(Matrix<float>& out, std::size_t max_rows);

    static bool is_url(const std::string& source);

private:
    void open_at(std::uint64_t offset);
    void read_exact(void* dst, std::size_t bytes);

    std::string source_;
    bool url_ = false, vecs_ = false;
    std::size_t elem_ = 4, dim_ = 0, rows_ = 0, next_ = 0;
    bool u8_ = false;
    std::uint64_t data_offset_ = 0, offset_ = 0, end_ = 0, bytes_ = 0;
    std::FILE* file_ = nullptr;
    bool pipe_ = false;
    int reopen_budget_ = 20;
};

}  // namespace vs
