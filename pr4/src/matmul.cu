#include "matrix.hpp"
#include <cuda_runtime.h>
#include <mma.h>
#include <sstream>
#include <string>

namespace {
void cuda_check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

constexpr int TILE = 16;
constexpr int WARPS_X = 2;
constexpr int WARPS_Y = 2;
constexpr int THREADS = 128;

__global__ void kernel_matmul_shmem(const __half* A, const __half* B, float* C,
                                    int M, int N, int K) {
    __shared__ __half tileA[TILE][TILE];
    __shared__ __half tileB[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int base = 0; base < K; base += TILE) {
        const int aCol = base + threadIdx.x;
        const int bRow = base + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < M && aCol < K) ? A[row * K + aCol] : __float2half(0.0f);
        tileB[threadIdx.y][threadIdx.x] =
            (bRow < K && col < N) ? B[bRow * N + col] : __float2half(0.0f);

        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t)
            sum += __half2float(tileA[threadIdx.y][t]) *
                   __half2float(tileB[t][threadIdx.x]);
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = sum;
}

__global__ void kernel_matmul_wmma(const __half* A, const __half* B, float* C,
                                   int M, int N, int K) {
    using namespace nvcuda;
    const int warp = threadIdx.x / 32;
    const int warpX = warp % WARPS_X;
    const int warpY = warp / WARPS_X;
    const int row = (blockIdx.y * WARPS_Y + warpY) * 16;
    const int col = (blockIdx.x * WARPS_X + warpX) * 16;

    // Each warp independently owns one 16x16 output tile.
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aFrag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bFrag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cFrag;
    wmma::fill_fragment(cFrag, 0.0f);

    for (int kk = 0; kk < K; kk += 16) {
        wmma::load_matrix_sync(aFrag, A + row * K + kk, K);
        wmma::load_matrix_sync(bFrag, B + kk * N + col, N);
        wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
    }
    wmma::store_matrix_sync(C + row * N + col, cFrag, N, wmma::mem_row_major);
}
} // namespace

void matmul_device(const __half* a, const __half* b, float* c,
                   int m, int n, int k, MatmulStrategy strategy) {
    if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("Negative matrix dimension");
    if (m == 0 || n == 0) return;
    if (k == 0) {
        cuda_check(cudaMemset(c, 0, static_cast<std::size_t>(m) * n * sizeof(float)),
                   "cudaMemset");
        return;
    }
    if (strategy == MatmulStrategy::WMMA && ((m | n | k) & 15) != 0)
        throw std::invalid_argument("WMMA requires M, N and K to be multiples of 16");

    if (strategy == MatmulStrategy::WMMA) {
        dim3 block(THREADS);
        dim3 grid((n + WARPS_X * 16 - 1) / (WARPS_X * 16),
                  (m + WARPS_Y * 16 - 1) / (WARPS_Y * 16));
        kernel_matmul_wmma<<<grid, block>>>(a, b, c, m, n, k);
    } else {
        dim3 block(TILE, TILE);
        dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
        kernel_matmul_shmem<<<grid, block>>>(a, b, c, m, n, k);
    }
    cuda_check(cudaGetLastError(), "CUDA kernel launch");
    cuda_check(cudaDeviceSynchronize(), "CUDA kernel execution");
}

Matrix<float> operator*(const Matrix<__half>& a, const Matrix<__half>& b) {
    if (a.cols() != b.rows())
        throw std::invalid_argument("Incompatible matrix dimensions");
    Matrix<float> result(a.rows(), b.cols());
    if (a.rows() == 0 || b.cols() == 0) return result;
    if (a.cols() == 0) return result;

    __half *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    const std::size_t bytesA = a.size() * sizeof(__half);
    const std::size_t bytesB = b.size() * sizeof(__half);
    const std::size_t bytesC = result.size() * sizeof(float);
    try {
        cuda_check(cudaMalloc(&dA, bytesA), "cudaMalloc A");
        cuda_check(cudaMalloc(&dB, bytesB), "cudaMalloc B");
        cuda_check(cudaMalloc(&dC, bytesC), "cudaMalloc C");
        cuda_check(cudaMemcpy(dA, a.data(), bytesA, cudaMemcpyHostToDevice), "copy A");
        cuda_check(cudaMemcpy(dB, b.data(), bytesB, cudaMemcpyHostToDevice), "copy B");
        matmul_device(dA, dB, dC, static_cast<int>(a.rows()),
                      static_cast<int>(b.cols()), static_cast<int>(a.cols()),
                      MatmulStrategy::WMMA);
        cuda_check(cudaMemcpy(result.data(), dC, bytesC, cudaMemcpyDeviceToHost), "copy C");
    } catch (...) {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        throw;
    }
    if (dA) cuda_check(cudaFree(dA), "cudaFree A");
    if (dB) cuda_check(cudaFree(dB), "cudaFree B");
    if (dC) cuda_check(cudaFree(dC), "cudaFree C");
    return result;
}
