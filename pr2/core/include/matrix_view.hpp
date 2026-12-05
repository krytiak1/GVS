#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

template <typename T>
class MatrixView {
public:
    __host__ __device__ MatrixView() = default;
    __host__ __device__ MatrixView(T* data, std::size_t rows, std::size_t cols) noexcept
        : data_(data), nrows_(rows), ncols_(cols) {}

    __host__ __device__ std::size_t size() const noexcept { return nrows_ * ncols_; }
    __host__ __device__ std::size_t nrows() const noexcept { return nrows_; }
    __host__ __device__ std::size_t ncols() const noexcept { return ncols_; }
    __host__ __device__ T& operator[](std::size_t index) noexcept { return data_[index]; }
    __host__ __device__ const T& operator[](std::size_t index) const noexcept { return data_[index]; }

    // Row-major: data of each row is stored consecutively.
    __host__ __device__ T& operator()(std::size_t row, std::size_t col) noexcept {
        return data_[row * ncols_ + col];
    }
    __host__ __device__ const T& operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * ncols_ + col];
    }

private:
    T* data_{nullptr};
    std::size_t nrows_{0};
    std::size_t ncols_{0};
};

static_assert(std::is_trivially_copyable_v<MatrixView<float>>,
              "MatrixView<float> must be trivially copyable");
