#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "vs/common.hpp"

namespace vs {

constexpr std::size_t kAllRows = std::numeric_limits<std::size_t>::max();

// ---- TEXMEX formats (.fvecs / .ivecs / .bvecs) -----------------------------
// Each row is stored as: int32 dim, then dim values (float32 / int32 / uint8).

Matrix<float> read_fvecs(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
Matrix<std::int32_t> read_ivecs(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
Matrix<std::uint8_t> read_bvecs(const std::filesystem::path& path, std::size_t max_rows = kAllRows);

void write_fvecs(const std::filesystem::path& path, MatrixView<float> m);
void write_ivecs(const std::filesystem::path& path, MatrixView<std::int32_t> m);
void write_bvecs(const std::filesystem::path& path, MatrixView<std::uint8_t> m);

// ---- big-ann-benchmarks formats (.fbin / .ibin / .u8bin) -------------------
// Header: uint32 rows, uint32 dim; then rows*dim values, contiguous.
// Contiguous layout makes these the native format of this project (mmap-friendly).

template <typename T>
Matrix<T> read_bin(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
template <typename T>
void write_bin(const std::filesystem::path& path, MatrixView<T> m);

extern template Matrix<float> read_bin<float>(const std::filesystem::path&, std::size_t);
extern template Matrix<std::int32_t> read_bin<std::int32_t>(const std::filesystem::path&, std::size_t);
extern template Matrix<std::uint8_t> read_bin<std::uint8_t>(const std::filesystem::path&, std::size_t);
extern template void write_bin<float>(const std::filesystem::path&, MatrixView<float>);
extern template void write_bin<std::int32_t>(const std::filesystem::path&, MatrixView<std::int32_t>);
extern template void write_bin<std::uint8_t>(const std::filesystem::path&, MatrixView<std::uint8_t>);

// ---- extension-dispatching helpers -----------------------------------------

/// Load vectors as float from .fvecs, .bvecs, .fbin or .u8bin.
Matrix<float> load_vectors(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
/// Number of rows in a vector or neighbor file, read from its header only.
std::size_t count_rows(const std::filesystem::path& path);
/// Load integer neighbor lists from .ivecs or .ibin.
Matrix<std::int32_t> load_neighbors(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
/// Save vectors; format chosen by extension (.fvecs or .fbin).
void save_vectors(const std::filesystem::path& path, MatrixView<float> m);
/// Save neighbor lists; format chosen by extension (.ivecs or .ibin).
void save_neighbors(const std::filesystem::path& path, MatrixView<std::int32_t> m);

// ---- binary streams for index files ----------------------------------------

class BinaryWriter {
public:
    explicit BinaryWriter(const std::filesystem::path& path);

    template <typename T>
    void pod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        raw(&value, sizeof(T));
    }
    template <typename T>
    void array(const T* data, std::size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        raw(data, count * sizeof(T));
    }
    void string(const std::string& s);
    void raw(const void* data, std::size_t bytes);
    void close();

private:
    std::filesystem::path path_;
    std::ofstream out_;
};

class BinaryReader {
public:
    explicit BinaryReader(const std::filesystem::path& path);

    template <typename T>
    T pod() {
        static_assert(std::is_trivially_copyable_v<T>);
        T value;
        raw(&value, sizeof(T));
        return value;
    }
    template <typename T>
    void array(T* data, std::size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        raw(data, count * sizeof(T));
    }
    std::string string();
    void raw(void* data, std::size_t bytes);

private:
    std::filesystem::path path_;
    std::ifstream in_;
};

}  // namespace vs
