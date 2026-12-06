#include "matrix.hpp"
#include <cuda_runtime.h>
#include <iostream>

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        std::cerr << "CUDA device is not available\n";
        return 1;
    }
    std::cout << "GPU: " << prop.name << "\n";
    constexpr int N = 16;
    Matrix<__half> a(N, N), b(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            a(i, j) = __float2half(i == j ? 2.0f : 1.0f);
            b(i, j) = __float2half(i == j ? 3.0f : 0.5f);
        }
    Matrix<float> c = a * b;
    std::cout << "C[0,0] = " << c(0, 0) << "\n";
    std::cout << "WMMA matrix multiplication completed.\n";
    return 0;
}
