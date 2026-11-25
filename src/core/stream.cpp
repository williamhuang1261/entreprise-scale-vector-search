#include "vs/stream.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace vs {
namespace {

std::string extension_of(const std::string& source) {
    const auto q = source.find('?');
    const std::string path = source.substr(0, q);
    const auto dot = path.rfind('.');
    return dot == std::string::npos ? "" : path.substr(dot);
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) out += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

}  // namespace

bool VectorStream::is_url(const std::string& source) {
    return source.rfind("http://", 0) == 0 || source.rfind("https://", 0) == 0;
}

VectorStream::VectorStream(std::string source, std::size_t max_rows) : source_(std::move(source)) {
    url_ = is_url(source_);
    const auto ext = extension_of(source_);
    if (ext == ".fbin" || ext == ".u8bin") {
        u8_ = ext == ".u8bin";
    } else if (!url_ && (ext == ".fvecs" || ext == ".bvecs")) {
        vecs_ = true;
        u8_ = ext == ".bvecs";
    } else {
        throw std::invalid_argument("stream: unsupported source '" + source_ + "' (expected .fbin/.u8bin, or local .fvecs/.bvecs)");
    }
    elem_ = u8_ ? 1 : 4;

    if (vecs_) {
        open_at(0);
        std::int32_t d = 0;
        read_exact(&d, sizeof(d));
        dim_ = static_cast<std::size_t>(d);
        const auto file_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(source_));
        const std::uint64_t row_bytes = 4 + dim_ * elem_;
        rows_ = std::min<std::uint64_t>(file_bytes / row_bytes, max_rows);
        std::fclose(file_);
        file_ = nullptr;
        data_offset_ = 0;
        end_ = rows_ * row_bytes;
    } else {
        // Header: uint32 rows, uint32 dim.
        end_ = 8;
        open_at(0);
        std::uint32_t header[2];
        read_exact(header, sizeof(header));
        if (pipe_) pclose(file_);
        else std::fclose(file_);
        file_ = nullptr;
        dim_ = header[1];
        rows_ = std::min<std::size_t>(header[0], max_rows);
        data_offset_ = 8;
        end_ = data_offset_ + static_cast<std::uint64_t>(rows_) * dim_ * elem_;
    }
    if (dim_ == 0) throw std::runtime_error("stream: '" + source_ + "' has dimension 0");
    open_at(data_offset_);
}

VectorStream::~VectorStream() {
    if (file_) {
        if (pipe_) pclose(file_);
        else std::fclose(file_);
    }
}

void VectorStream::open_at(std::uint64_t offset) {
    if (file_) {
        if (pipe_) pclose(file_);
        else std::fclose(file_);
        file_ = nullptr;
    }
    offset_ = offset;
    if (url_) {
        if (offset >= end_) return;
        const std::string cmd = "curl -sfL --retry 5 --retry-delay 2 -r " + std::to_string(offset) + "-" +
                                std::to_string(end_ - 1) + " " + shell_quote(source_);
        file_ = popen(cmd.c_str(), "r");
        pipe_ = true;
    } else {
        file_ = std::fopen(source_.c_str(), "rb");
        pipe_ = false;
        if (file_ && std::fseek(file_, static_cast<long>(offset), SEEK_SET) != 0) {
            std::fclose(file_);
            file_ = nullptr;
        }
    }
    if (!file_) throw std::runtime_error("stream: cannot open '" + source_ + "'");
}

void VectorStream::read_exact(void* dst, std::size_t bytes) {
    auto* p = static_cast<char*>(dst);
    std::size_t got = 0;
    while (got < bytes) {
        const std::size_t n = file_ ? std::fread(p + got, 1, bytes - got, file_) : 0;
        got += n;
        offset_ += n;
        bytes_ += n;
        if (got == bytes) break;
        // Short read: a dropped connection. Resume from the current byte offset.
        if (!url_ || --reopen_budget_ < 0)
            throw std::runtime_error("stream: '" + source_ + "' ended early at byte " + std::to_string(offset_));
        std::fprintf(stderr, "[stream] transfer interrupted at byte %llu, resuming\n", static_cast<unsigned long long>(offset_));
        std::this_thread::sleep_for(std::chrono::seconds(2));
        open_at(offset_);
    }
}

std::size_t VectorStream::read(Matrix<float>& out, std::size_t max_rows) {
    const std::size_t rows = std::min(max_rows, rows_ - next_);
    if (out.rows() != rows || out.dim() != dim_) out = Matrix<float>(rows, dim_);
    if (rows == 0) return 0;
    if (vecs_) {
        std::vector<std::uint8_t> row(4 + dim_ * elem_);
        for (std::size_t r = 0; r < rows; ++r) {
            read_exact(row.data(), row.size());
            if (u8_)
                for (std::size_t j = 0; j < dim_; ++j) out.row(r)[j] = row[4 + j];
            else
                std::memcpy(out.row(r), row.data() + 4, dim_ * 4);
        }
    } else if (u8_) {
        std::vector<std::uint8_t> raw(rows * dim_);
        read_exact(raw.data(), raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) out.data()[i] = raw[i];
    } else {
        read_exact(out.data(), rows * dim_ * 4);
    }
    next_ += rows;
    return rows;
}

}  // namespace vs
