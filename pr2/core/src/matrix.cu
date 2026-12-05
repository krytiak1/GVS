#include "matrix.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

template <typename T>
__global__ void kernel_matmul_naive(MatrixView<T> a, MatrixView<T> b, MatrixView<T> c) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < c.nrows() && col < c.ncols()) {
        T sum = T{0};
        for (std::size_t p = 0; p < a.ncols(); ++p) sum += a(row, p) * b(p, col);
        c(row, col) = sum;
    }
}

template <typename T>
void matmul_into(const Matrix<T>& a, const Matrix<T>& b, Matrix<T>& result) {
    if (a.ncols() != b.nrows()) throw std::invalid_argument("Incompatible matrix dimensions");
    if (result.nrows() != a.nrows() || result.ncols() != b.ncols())
        throw std::invalid_argument("Incorrect result matrix dimensions");
    if (result.size() == 0) return;
    if (result.data().data() == a.data().data() || result.data().data() == b.data().data())
        throw std::invalid_argument("Result matrix must not alias an input");

    constexpr unsigned int side = 16;
    const dim3 block(side, side);
    const dim3 grid(
        static_cast<unsigned int>((b.ncols() + side - 1) / side),
        static_cast<unsigned int>((a.nrows() + side - 1) / side));
    kernel_matmul_naive<T><<<grid, block>>>(a.view(), b.view(), result.view());
    cuda_check(cudaGetLastError(), "kernel_matmul_naive launch");
}

template void matmul_into<float>(const Matrix<float>&, const Matrix<float>&, Matrix<float>&);
