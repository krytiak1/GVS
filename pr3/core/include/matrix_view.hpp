#pragma once
#include <cstddef>

#if defined(__CUDACC__)
#define PR3_HD __host__ __device__
#else
#define PR3_HD
#endif

template <class T>
struct MatrixView {
    T* data{};
    std::size_t rows{};
    std::size_t cols{};

    PR3_HD T& operator()(std::size_t row, std::size_t col) const {
        return data[row * cols + col];
    }
    PR3_HD std::size_t nrows() const { return rows; }
    PR3_HD std::size_t ncols() const { return cols; }
};
