#pragma once

#include "data.hpp"
#include "matrix_view.hpp"
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

template <typename T>
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols)
        : data_(std::make_shared<Data<T>>(checked_size(rows, cols))),
          view_(data_->data(), rows, cols) {}

    std::size_t size() const noexcept { return view_.size(); }
    std::size_t nrows() const noexcept { return view_.nrows(); }
    std::size_t ncols() const noexcept { return view_.ncols(); }
    Data<T>& data() noexcept { return *data_; }
    const Data<T>& data() const noexcept { return *data_; }
    MatrixView<T>& view() noexcept { return view_; }
    const MatrixView<T>& view() const noexcept { return view_; }

private:
    static std::size_t checked_size(std::size_t rows, std::size_t cols) {
        if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols)
            throw std::length_error("Matrix dimensions overflow");
        return rows * cols;
    }
    std::shared_ptr<Data<T>> data_;
    MatrixView<T> view_;
};

template <typename T>
void matmul_into(const Matrix<T>& a, const Matrix<T>& b, Matrix<T>& result);

template <typename T>
Matrix<T> operator*(const Matrix<T>& a, const Matrix<T>& b) {
    if (a.ncols() != b.nrows()) throw std::invalid_argument("Incompatible matrix dimensions");
    Matrix<T> result(a.nrows(), b.ncols());
    matmul_into(a, b, result);
    return result;
}
