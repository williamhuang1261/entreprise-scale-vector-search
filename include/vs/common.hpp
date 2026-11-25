#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vs {

/// Identifier of a stored vector. Labels are assigned sequentially on insertion.
using label_t = std::int64_t;

/// Non-owning, read-only view over a row-major matrix.
template <typename T>
struct MatrixView {
    const T* data = nullptr;
    std::size_t rows = 0;
    std::size_t dim = 0;

    const T* row(std::size_t i) const { return data + i * dim; }
    std::span<const T> row_span(std::size_t i) const { return {row(i), dim}; }

    MatrixView slice(std::size_t begin, std::size_t end) const {
        if (begin > end || end > rows) throw std::out_of_range("MatrixView::slice out of range");
        return {data + begin * dim, end - begin, dim};
    }
};

/// Owning, row-major matrix. Used for vectors (float, uint8) and labels (int32).
template <typename T>
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t dim) : rows_(rows), dim_(dim), data_(rows * dim) {}
    Matrix(std::size_t rows, std::size_t dim, std::vector<T> data)
        : rows_(rows), dim_(dim), data_(std::move(data)) {
        if (data_.size() != rows_ * dim_) throw std::invalid_argument("Matrix: data size != rows * dim");
    }

    Matrix(const Matrix&) = default;
    Matrix& operator=(const Matrix&) = default;
    /// A moved-from matrix is empty (0 x 0), never "n rows with no data".
    Matrix(Matrix&& other) noexcept
        : rows_(std::exchange(other.rows_, 0)), dim_(std::exchange(other.dim_, 0)), data_(std::move(other.data_)) {
        other.data_.clear();
    }
    Matrix& operator=(Matrix&& other) noexcept {
        if (this != &other) {
            rows_ = std::exchange(other.rows_, 0);
            dim_ = std::exchange(other.dim_, 0);
            data_ = std::move(other.data_);
            other.data_.clear();
        }
        return *this;
    }

    std::size_t rows() const { return rows_; }
    std::size_t dim() const { return dim_; }
    bool empty() const { return rows_ == 0; }
    std::size_t bytes() const { return data_.size() * sizeof(T); }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    T* row(std::size_t i) { return data_.data() + i * dim_; }
    const T* row(std::size_t i) const { return data_.data() + i * dim_; }
    std::span<T> row_span(std::size_t i) { return {row(i), dim_}; }
    std::span<const T> row_span(std::size_t i) const { return {row(i), dim_}; }

    MatrixView<T> view() const { return {data_.data(), rows_, dim_}; }
    operator MatrixView<T>() const { return view(); }  // NOLINT(google-explicit-constructor)

    /// Keep only the first `rows` rows.
    void truncate(std::size_t rows) {
        if (rows >= rows_) return;
        rows_ = rows;
        data_.resize(rows_ * dim_);
        data_.shrink_to_fit();
    }

    /// Append rows of another matrix with the same dimension.
    void append(MatrixView<T> other) {
        if (empty() && dim_ == 0) dim_ = other.dim;
        if (other.dim != dim_) throw std::invalid_argument("Matrix::append: dimension mismatch");
        data_.insert(data_.end(), other.data, other.data + other.rows * other.dim);
        rows_ += other.rows;
    }

private:
    std::size_t rows_ = 0;
    std::size_t dim_ = 0;
    std::vector<T> data_;
};

/// Convert a matrix of another element type (e.g. uint8 from .bvecs) to float.
template <typename T>
Matrix<float> to_float(const Matrix<T>& m) {
    std::vector<float> out(m.rows() * m.dim());
    const T* src = m.data();
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(src[i]);
    return {m.rows(), m.dim(), std::move(out)};
}

}  // namespace vs
