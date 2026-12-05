#include "matrix.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace {
constexpr unsigned BLOCK_SIZE = 16;

__global__ void kernel_matmul_naive(MatrixView<const float> a, MatrixView<const float> b, MatrixView<float> c) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < c.nrows() && col < c.ncols()) {
        float sum = 0.0f;
        for (std::size_t k = 0; k < a.ncols(); ++k) sum += a(row, k) * b(k, col);
        c(row, col) = sum;
    }
}

__global__ void kernel_matmul_shmem(MatrixView<const float> a, MatrixView<const float> b, MatrixView<float> c) {
    __shared__ float tile_a[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float tile_b[BLOCK_SIZE][BLOCK_SIZE];

    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * BLOCK_SIZE + ty;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * BLOCK_SIZE + tx;
    float sum = 0.0f;
    const std::size_t tiles = (a.ncols() + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (std::size_t t = 0; t < tiles; ++t) {
        const std::size_t a_col = t * BLOCK_SIZE + tx;
        const std::size_t b_row = t * BLOCK_SIZE + ty;
        tile_a[ty][tx] = (row < a.nrows() && a_col < a.ncols()) ? a(row, a_col) : 0.0f;
        tile_b[ty][tx] = (b_row < b.nrows() && col < b.ncols()) ? b(b_row, col) : 0.0f;
        __syncthreads();
        for (unsigned k = 0; k < BLOCK_SIZE; ++k) sum += tile_a[ty][k] * tile_b[k][tx];
        __syncthreads();
    }
    if (row < c.nrows() && col < c.ncols()) c(row, col) = sum;
}
}

void matmul_into(const Matrix<float>& a, const Matrix<float>& b, Matrix<float>& c, MatmulStrategy strategy) {
    if (a.ncols() != b.nrows()) throw std::invalid_argument("Matrix size mismatch: A.cols must equal B.rows");
    if (c.nrows() != a.nrows() || c.ncols() != b.ncols()) throw std::invalid_argument("Output matrix has incorrect dimensions");
    if (a.nrows() == 0 || b.ncols() == 0) return;
    if (a.ncols() == 0) {
        cuda_check(cudaMemset(c.view().data, 0, c.nrows() * c.ncols() * sizeof(float)), "cudaMemset zero result");
        return;
    }

    const dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
    const dim3 blocks(static_cast<unsigned>((b.ncols() + BLOCK_SIZE - 1) / BLOCK_SIZE),
                      static_cast<unsigned>((a.nrows() + BLOCK_SIZE - 1) / BLOCK_SIZE));
    if (strategy == MatmulStrategy::Naive) kernel_matmul_naive<<<blocks, threads>>>(a.view(), b.view(), c.view());
    else kernel_matmul_shmem<<<blocks, threads>>>(a.view(), b.view(), c.view());
    cuda_check(cudaGetLastError(), "CUDA kernel launch");
}

Matrix<float> operator*(const Matrix<float>& a, const Matrix<float>& b) {
    if (a.ncols() != b.nrows()) throw std::invalid_argument("Matrix size mismatch: A.cols must equal B.rows");
    Matrix<float> result(a.nrows(), b.ncols());
    matmul_into(a, b, result, MatmulStrategy::Shared);
    return result;
}
