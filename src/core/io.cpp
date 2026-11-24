#include "vs/io.hpp"

#include <stdexcept>
#include <string>

namespace vs {
namespace fs = std::filesystem;
namespace {

std::ifstream open_in(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open '" + path.string() + "' for reading");
    return in;
}

std::ofstream open_out(const fs::path& path) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open '" + path.string() + "' for writing");
    return out;
}

template <typename T>
Matrix<T> read_vecs(const fs::path& path, std::size_t max_rows) {
    auto in = open_in(path);
    std::int32_t dim = 0;
    if (!in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) return {};  // empty file
    if (dim <= 0) throw std::runtime_error("'" + path.string() + "': invalid dimension " + std::to_string(dim));

    const std::size_t row_bytes = sizeof(std::int32_t) + static_cast<std::size_t>(dim) * sizeof(T);
    const auto file_bytes = static_cast<std::size_t>(fs::file_size(path));
    if (file_bytes % row_bytes != 0)
        throw std::runtime_error("'" + path.string() + "': size is not a multiple of the row size");
    const std::size_t rows = std::min(file_bytes / row_bytes, max_rows);

    Matrix<T> m(rows, static_cast<std::size_t>(dim));
    in.seekg(0);
    for (std::size_t i = 0; i < rows; ++i) {
        std::int32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (d != dim) throw std::runtime_error("'" + path.string() + "': inconsistent dimension at row " + std::to_string(i));
        in.read(reinterpret_cast<char*>(m.row(i)), static_cast<std::streamsize>(dim * sizeof(T)));
        if (!in) throw std::runtime_error("'" + path.string() + "': truncated at row " + std::to_string(i));
    }
    return m;
}

template <typename T>
void write_vecs(const fs::path& path, MatrixView<T> m) {
    auto out = open_out(path);
    const auto dim = static_cast<std::int32_t>(m.dim);
    for (std::size_t i = 0; i < m.rows; ++i) {
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(m.row(i)), static_cast<std::streamsize>(m.dim * sizeof(T)));
    }
    if (!out) throw std::runtime_error("failed writing '" + path.string() + "'");
}

std::string extension(const fs::path& path) { return path.extension().string(); }

}  // namespace

Matrix<float> read_fvecs(const fs::path& path, std::size_t max_rows) { return read_vecs<float>(path, max_rows); }
Matrix<std::int32_t> read_ivecs(const fs::path& path, std::size_t max_rows) {
    return read_vecs<std::int32_t>(path, max_rows);
}
Matrix<std::uint8_t> read_bvecs(const fs::path& path, std::size_t max_rows) {
    return read_vecs<std::uint8_t>(path, max_rows);
}
void write_fvecs(const fs::path& path, MatrixView<float> m) { write_vecs(path, m); }
void write_ivecs(const fs::path& path, MatrixView<std::int32_t> m) { write_vecs(path, m); }
void write_bvecs(const fs::path& path, MatrixView<std::uint8_t> m) { write_vecs(path, m); }

template <typename T>
Matrix<T> read_bin(const fs::path& path, std::size_t max_rows) {
    auto in = open_in(path);
    std::uint32_t header[2] = {0, 0};
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header)))
        throw std::runtime_error("'" + path.string() + "': missing header");
    const std::size_t total_rows = header[0], dim = header[1];
    const auto expected = sizeof(header) + total_rows * dim * sizeof(T);
    if (static_cast<std::size_t>(fs::file_size(path)) < expected)
        throw std::runtime_error("'" + path.string() + "': file shorter than its header claims");
    const std::size_t rows = std::min(total_rows, max_rows);
    Matrix<T> m(rows, dim);
    in.read(reinterpret_cast<char*>(m.data()), static_cast<std::streamsize>(m.bytes()));
    if (!in) throw std::runtime_error("'" + path.string() + "': read failed");
    return m;
}

template <typename T>
void write_bin(const fs::path& path, MatrixView<T> m) {
    if (m.rows > UINT32_MAX || m.dim > UINT32_MAX) throw std::invalid_argument("write_bin: matrix too large");
    auto out = open_out(path);
    const std::uint32_t header[2] = {static_cast<std::uint32_t>(m.rows), static_cast<std::uint32_t>(m.dim)};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(m.data), static_cast<std::streamsize>(m.rows * m.dim * sizeof(T)));
    if (!out) throw std::runtime_error("failed writing '" + path.string() + "'");
}

template Matrix<float> read_bin<float>(const fs::path&, std::size_t);
template Matrix<std::int32_t> read_bin<std::int32_t>(const fs::path&, std::size_t);
template Matrix<std::uint8_t> read_bin<std::uint8_t>(const fs::path&, std::size_t);
template void write_bin<float>(const fs::path&, MatrixView<float>);
template void write_bin<std::int32_t>(const fs::path&, MatrixView<std::int32_t>);
template void write_bin<std::uint8_t>(const fs::path&, MatrixView<std::uint8_t>);

Matrix<float> load_vectors(const fs::path& path, std::size_t max_rows) {
    const auto ext = extension(path);
    if (ext == ".fvecs") return read_fvecs(path, max_rows);
    if (ext == ".bvecs") return to_float(read_bvecs(path, max_rows));
    if (ext == ".fbin") return read_bin<float>(path, max_rows);
    if (ext == ".u8bin") return to_float(read_bin<std::uint8_t>(path, max_rows));
    throw std::invalid_argument("unsupported vector file '" + path.string() + "' (expected .fvecs, .bvecs, .fbin, .u8bin)");
}

std::size_t count_rows(const fs::path& path) {
    const auto ext = extension(path);
    auto in = open_in(path);
    const auto file_bytes = static_cast<std::size_t>(fs::file_size(path));
    if (ext == ".fbin" || ext == ".ibin" || ext == ".u8bin") {
        std::uint32_t rows = 0;
        if (!in.read(reinterpret_cast<char*>(&rows), sizeof(rows))) throw std::runtime_error("'" + path.string() + "': missing header");
        return rows;
    }
    std::size_t elem = 0;
    if (ext == ".fvecs" || ext == ".ivecs") elem = 4;
    else if (ext == ".bvecs") elem = 1;
    else throw std::invalid_argument("unsupported file '" + path.string() + "'");
    std::int32_t dim = 0;
    if (!in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) return 0;
    if (dim <= 0) throw std::runtime_error("'" + path.string() + "': invalid dimension");
    return file_bytes / (sizeof(std::int32_t) + static_cast<std::size_t>(dim) * elem);
}

Matrix<std::int32_t> load_neighbors(const fs::path& path, std::size_t max_rows) {
    const auto ext = extension(path);
    if (ext == ".ivecs") return read_ivecs(path, max_rows);
    if (ext == ".ibin") return read_bin<std::int32_t>(path, max_rows);
    throw std::invalid_argument("unsupported neighbor file '" + path.string() + "' (expected .ivecs, .ibin)");
}

void save_vectors(const fs::path& path, MatrixView<float> m) {
    const auto ext = extension(path);
    if (ext == ".fvecs") return write_fvecs(path, m);
    if (ext == ".fbin") return write_bin<float>(path, m);
    throw std::invalid_argument("unsupported vector output '" + path.string() + "' (expected .fvecs, .fbin)");
}

void save_neighbors(const fs::path& path, MatrixView<std::int32_t> m) {
    const auto ext = extension(path);
    if (ext == ".ivecs") return write_ivecs(path, m);
    if (ext == ".ibin") return write_bin<std::int32_t>(path, m);
    throw std::invalid_argument("unsupported neighbor output '" + path.string() + "' (expected .ivecs, .ibin)");
}

BinaryWriter::BinaryWriter(const fs::path& path) : path_(path), out_(open_out(path)) {}

void BinaryWriter::raw(const void* data, std::size_t bytes) {
    out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out_) throw std::runtime_error("failed writing '" + path_.string() + "'");
}

void BinaryWriter::string(const std::string& s) {
    pod<std::uint64_t>(s.size());
    raw(s.data(), s.size());
}

void BinaryWriter::close() {
    out_.close();
    if (!out_) throw std::runtime_error("failed closing '" + path_.string() + "'");
}

BinaryReader::BinaryReader(const fs::path& path) : path_(path), in_(open_in(path)) {}

void BinaryReader::raw(void* data, std::size_t bytes) {
    in_.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    if (!in_) throw std::runtime_error("'" + path_.string() + "': unexpected end of file");
}

std::string BinaryReader::string() {
    const auto size = pod<std::uint64_t>();
    if (size > (1u << 20)) throw std::runtime_error("'" + path_.string() + "': corrupt string length");
    std::string s(size, '\0');
    raw(s.data(), size);
    return s;
}

}  // namespace vs
