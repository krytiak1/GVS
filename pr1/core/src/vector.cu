
#include "vector.hpp"

#include <algorithm>
#include <stdexcept>

// CUDA-ядро сложения
template <typename T>
__global__ void kernel_vecadd(
    VectorView<T> a,
    VectorView<T> b,
    VectorView<T> result
) {
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (
        std::size_t i = index;
        i < result.size();
        i += stride
    ) {
        result[i] = a[i] + b[i];
    }
}

// Сложение в заранее выделенный вектор
template <typename T>
void add_into(
    const Vector<T>& a,
    const Vector<T>& b,
    Vector<T>& result
) {
    if (
        a.size() != b.size() ||
        a.size() != result.size()
    ) {
        throw std::invalid_argument("Vector size mismatch");
    }

    if (a.size() == 0) {
        return;
    }

    constexpr unsigned int threads = 128;

    std::size_t requiredBlocks =
        (a.size() + threads - 1) / threads;

    unsigned int blocks = static_cast<unsigned int>(
        std::min<std::size_t>(requiredBlocks, 65535)
    );

    kernel_vecadd<T><<<blocks, threads>>>(
        a.view(),
        b.view(),
        result.view()
    );

    checkCuda(cudaGetLastError());
}

// Перегрузка оператора +
template <typename T>
Vector<T> operator+(
    const Vector<T>& a,
    const Vector<T>& b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector size mismatch");
    }

    Vector<T> result(a.size());

    add_into(a, b, result);

    return result;
}

// Явная инстанциация для float
template void add_into<float>(
    const Vector<float>&,
    const Vector<float>&,
    Vector<float>&
);

template Vector<float> operator+<float>(
    const Vector<float>&,
    const Vector<float>&
);
