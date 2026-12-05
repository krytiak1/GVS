#pragma once
#include "data.hpp"
#include "matrix_view.hpp"
#include <memory>
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <utility>

enum class MatmulStrategy { Naive, Shared };

template <class T>
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), storage_(std::make_shared<Data<T>>(rows * cols)) {}
    Matrix(std::size_t rows, std::size_t cols, const std::vector<T>& host)
        : Matrix(rows, cols) {
        if (host.size() != rows * cols) throw std::invalid_argument("Host data size does not match matrix dimensions");
        if (!host.empty()) cuda_check(cudaMemcpy(storage_->get(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    std::size_t nrows() const noexcept { return rows_; }
    std::size_t ncols() const noexcept { return cols_; }
    MatrixView<T> view() { return {storage_ ? storage_->get() : nullptr, rows_, cols_}; }
    MatrixView<const T> view() const { return {storage_ ? storage_->get() : nullptr, rows_, cols_}; }
    std::vector<T> to_host() const {
        std::vector<T> result(rows_ * cols_);
        if (!result.empty()) cuda_check(cudaMemcpy(result.data(), storage_->get(), result.size() * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        return result;
    }
private:
    std::size_t rows_{};
    std::size_t cols_{};
    std::shared_ptr<Data<T>> storage_;
};

void matmul_into(const Matrix<float>& a, const Matrix<float>& b, Matrix<float>& c, MatmulStrategy strategy);
Matrix<float> operator*(const Matrix<float>& a, const Matrix<float>& b);
