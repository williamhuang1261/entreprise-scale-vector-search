#pragma once

#include <filesystem>
#include <random>
#include <string>

#include "vs/common.hpp"

namespace vs::test {

/// A fresh, empty directory removed when the object goes out of scope.
class TempDir {
public:
    TempDir() {
        std::random_device rd;
        path_ = std::filesystem::temp_directory_path() / ("vs_test_" + std::to_string(rd()) + std::to_string(rd()));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

inline Matrix<float> random_matrix(std::size_t rows, std::size_t dim, unsigned seed = 1) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    Matrix<float> m(rows, dim);
    for (std::size_t i = 0; i < rows * dim; ++i) m.data()[i] = normal(rng);
    return m;
}

}  // namespace vs::test
