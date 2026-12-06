#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <stdexcept>
#include <vector>

template<class T>
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), values_(checked_size(rows, cols)) {}

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return values_.size(); }
    T* data() noexcept { return values_.data(); }
    const T* data() const noexcept { return values_.data(); }

    T& operator()(std::size_t r, std::size_t c) {
        if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix index");
        return values_[r * cols_ + c];
    }
    const T& operator()(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix index");
        return values_[r * cols_ + c];
    }

private:
    static std::size_t checked_size(std::size_t rows, std::size_t cols) {
        if (cols != 0 && rows > static_cast<std::size_t>(-1) / cols)
            throw std::length_error("Matrix size overflow");
        return rows * cols;
    }
    std::size_t rows_{0}, cols_{0};
    std::vector<T> values_;
};

enum class MatmulStrategy { SharedMemory, WMMA };

Matrix<float> operator*(const Matrix<__half>& a, const Matrix<__half>& b);

void matmul_device(const __half* a, const __half* b, float* c,
                   int m, int n, int k, MatmulStrategy strategy);
